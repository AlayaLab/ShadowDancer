"""
Frozen V-JEPA 2.1 teacher with motion-weighted spatial pool.

Replaces plain spatial mean pool with a per-patch weighted pool where weights
are proportional to each patch's temporal delta magnitude. Background patches
(low |delta|) get near-zero weight, arm-motion patches (high |delta|) dominate.

Rationale: plain mean pool on robot data gives cross-seq τ cos ≈ 0.78, because
the global feature mean is dominated by static-background / "robot-manipulation
scene" commonalities. Weighting by per-patch motion magnitude explicitly asks
for "direction of motion" instead of "direction of global semantic change".

Supports two weighting schemes (CLI-selectable):
    * "norm":    w_p = |delta_p| / Σ_q |delta_q|    (simple, no temperature)
    * "softmax": w_p = softmax(|delta_p| / T)       (sharpens top-k patches)
    * "topk":    w_p = 1/k for top-k by |delta_p|, else 0
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.cuda.amp import autocast

try:
    from app.vjepa_2_1.models.vision_transformer import vit_giant_xformers_rope
    import src.datasets.utils.video.transforms as video_transforms
    import src.datasets.utils.video.volume_transforms as volume_transforms
except ImportError as exc:
    raise ImportError(
        "Requires V-JEPA 2 repo on PYTHONPATH (same as vjepa21_aligner.py)."
    ) from exc

IMAGENET_DEFAULT_MEAN = (0.485, 0.456, 0.406)
IMAGENET_DEFAULT_STD = (0.229, 0.224, 0.225)


def _build_pt_video_transform(img_size: int):
    short_side = int(256.0 / 224 * img_size)
    return video_transforms.Compose([
        video_transforms.Resize(short_side, interpolation="bilinear"),
        video_transforms.CenterCrop(size=(img_size, img_size)),
        volume_transforms.ClipToTensor(),
        video_transforms.Normalize(IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD),
    ])


def _load_pretrained_vjepa21_weights(model, ckpt_path: str):
    ckpt = torch.load(ckpt_path, weights_only=True, map_location="cpu")
    enc = ckpt["target_encoder"]
    enc = {k.replace("module.", "").replace("backbone.", ""): v for k, v in enc.items()}
    msg = model.load_state_dict(enc, strict=False)
    print(f"[VJEPA21WeightedAligner] loaded {ckpt_path} with msg: {msg}")


@torch.no_grad()
def _tau_from_clip_weighted(
    model_pt: nn.Module,
    pt_transform,
    clip_thwc_uint8: torch.Tensor,
    device: torch.device,
    pool_mode: str = "norm",
    softmax_temperature: float = 0.1,
    topk_fraction: float = 0.2,
):
    """Compute τ with motion-weighted spatial pool.

    Steps:
      1. Forward V-JEPA 2.1 → per-time-token per-patch features (t_tokens, grid, D)
      2. Per-patch temporal delta  → (grid, D)
      3. Per-patch weight ∝ |delta_p|  (3 schemes: norm / softmax / topk)
      4. Weighted sum over patches    → (D,)
      5. L2-normalize
    """
    T = clip_thwc_uint8.shape[0]
    assert T >= 2 and T % 2 == 0

    clip_tchw = (clip_thwc_uint8.permute(0, 3, 1, 2).float() / 255.0)
    x = pt_transform(clip_tchw).unsqueeze(0).to(device)

    with autocast(False):
        feats = model_pt(x)                              # (1, P, D)
        _, P, D = feats.shape
        H = x.shape[-1]
        grid = (H // 16) * (H // 16)
        assert P % grid == 0
        t_tokens = P // grid
        feats_tsd = feats[0].view(t_tokens, grid, D)     # (t_tokens, grid, D)

        # Per-patch temporal deltas — keep spatial, no pool yet
        vecs = feats_tsd[1:] - feats_tsd[:-1]            # (t_tokens-1, grid, D)
        patch_delta = vecs.mean(dim=0)                   # (grid, D) — telescoped
        # equivalently: (feats_tsd[-1] - feats_tsd[0]) / (t_tokens-1)

        # Weighted spatial pool by per-patch motion magnitude
        w_mag = patch_delta.norm(dim=-1)                 # (grid,)

        if pool_mode == "norm":
            w = w_mag / (w_mag.sum() + 1e-8)             # (grid,)
        elif pool_mode == "softmax":
            w = F.softmax(w_mag / softmax_temperature, dim=0)
        elif pool_mode == "topk":
            k = max(1, int(round(topk_fraction * grid)))
            vals, idx = torch.topk(w_mag, k)
            w = torch.zeros_like(w_mag)
            w[idx] = 1.0 / k
        else:
            raise ValueError(f"unknown pool_mode={pool_mode!r}")

        pooled_delta = (w.unsqueeze(-1) * patch_delta).sum(dim=0)   # (D,)
        tau = F.normalize(pooled_delta, dim=-1)
    return tau.cpu().float()


class VJEPA21WeightedAligner(nn.Module):
    """V-JEPA 2.1 teacher with motion-weighted pool. Mirrors VJEPAAligner API."""

    def __init__(
        self,
        vjepa_weights_path: str,
        img_size: int = 384,
        device: torch.device | None = None,
        pool_mode: str = "norm",
        softmax_temperature: float = 0.1,
        topk_fraction: float = 0.2,
    ):
        super().__init__()
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.pool_mode = pool_mode
        self.softmax_temperature = softmax_temperature
        self.topk_fraction = topk_fraction
        self.backbone = vit_giant_xformers_rope(
            img_size=(img_size, img_size),
            num_frames=64,
            tubelet_size=2,
            use_sdpa=True,
            use_SiLU=False,
            wide_SiLU=True,
            uniform_power=False,
            img_temporal_dim_size=1,
            interpolate_rope=True,
            return_all_tokens=True,
            n_output_distillation=4,
        ).to(self.device).eval()
        for p in self.backbone.parameters():
            p.requires_grad = False
        _load_pretrained_vjepa21_weights(self.backbone, vjepa_weights_path)
        self.pt_transform = _build_pt_video_transform(img_size)
        print(f"[VJEPA21WeightedAligner] pool_mode={pool_mode}"
              f" softmax_T={softmax_temperature} topk_frac={topk_fraction}")

    @torch.no_grad()
    def compute_tau_batch(self, vids_bthwc: torch.Tensor) -> torch.Tensor:
        B, T, _, _, _ = vids_bthwc.shape
        assert T >= 2 and T % 2 == 0
        taus = []
        for i in range(B):
            clip = vids_bthwc[i]
            if clip.dtype != torch.uint8:
                clip = (clip.clamp(0, 1) * 255).to(torch.uint8).cpu()
            else:
                clip = clip.cpu()
            tau_i = _tau_from_clip_weighted(
                self.backbone, self.pt_transform, clip, self.device,
                pool_mode=self.pool_mode,
                softmax_temperature=self.softmax_temperature,
                topk_fraction=self.topk_fraction,
            )
            taus.append(tau_i)
        return torch.stack(taus, dim=0)
