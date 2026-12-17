"""
Frozen V-JEPA 2.1 teacher for τ-alignment regression.

Parallel to vjepa_aligner.py but uses V-JEPA 2.1's encoder, which:
- Lives under ``app.vjepa_2_1.models.vision_transformer`` (not ``src.models``)
- Uses ``state_dict["target_encoder"]`` as the weights key
- Requires new init kwargs: img_temporal_dim_size=1, interpolate_rope=True,
  n_output_distillation=4, return_all_tokens=True (matches hub.backbones setup)

Only the τ computation path is identical to vjepa_aligner.py — we still do
spatial mean → temporal delta → L2-normalize.

Requires the V-JEPA 2 repo on PYTHONPATH (same clone as V-JEPA 2 original).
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
        "VJEPA21Aligner requires the V-JEPA 2 repository on PYTHONPATH.\n"
        "  1. git clone https://github.com/facebookresearch/vjepa2.git\n"
        "  2. export PYTHONPATH=/path/to/vjepa2:$PYTHONPATH"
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
    """V-JEPA 2.1 ckpt structure: {'target_encoder': {...}, 'predictor': {...}, ...}"""
    ckpt = torch.load(ckpt_path, weights_only=True, map_location="cpu")
    if "target_encoder" not in ckpt:
        raise KeyError(
            f"Expected 'target_encoder' key in ckpt, got top-level keys: {list(ckpt.keys())[:10]}"
        )
    enc = ckpt["target_encoder"]
    # strip 'module.' / 'backbone.' prefixes (DDP-trained ckpt leftover)
    enc = {k.replace("module.", "").replace("backbone.", ""): v for k, v in enc.items()}
    msg = model.load_state_dict(enc, strict=False)
    print(f"[VJEPA21Aligner] loaded {ckpt_path} with msg: {msg}")


@torch.no_grad()
def _tau_from_clip(
    model_pt: nn.Module,
    pt_transform,
    clip_thwc_uint8: torch.Tensor,
    device: torch.device,
):
    """Compute τ from one video clip via spatial mean → temporal delta → L2-norm.

    Identical to V-JEPA 2 aligner's formula, but V-JEPA 2.1's `forward` returns
    patch tokens only (no CLS, no registers by default) so the reshape math
    still works: P = t_tokens × grid.
    """
    T = clip_thwc_uint8.shape[0]
    assert T >= 2 and T % 2 == 0, f"need T>=2 and even, got {T}"

    clip_tchw = (clip_thwc_uint8.permute(0, 3, 1, 2).float() / 255.0)
    x = pt_transform(clip_tchw).unsqueeze(0).to(device)

    with autocast(False):
        feats = model_pt(x)                          # (1, P, D)
        # V-JEPA 2.1 may return hierarchical features concatenated along D-axis
        # when return_hierarchical / training is on. In eval and with no
        # out_layers_distillation, forward returns the final norm'd x directly.
        # Guard: expect 3-D output (B, P, D).
        if feats.ndim != 3:
            raise RuntimeError(f"unexpected feats shape {feats.shape}")
        _, P, D = feats.shape

        H = x.shape[-1]
        grid = (H // 16) * (H // 16)
        assert P % grid == 0, f"P={P} not divisible by grid={grid} — maybe registers/CLS present"
        t_tokens = P // grid
        feats_tsd = feats[0].view(t_tokens, grid, D)

        s_t = feats_tsd.mean(dim=1)                   # (t_tokens, D) — spatial mean
        vecs = s_t[1:] - s_t[:-1]                     # (t_tokens-1, D) — temporal deltas
        vec = vecs.mean(dim=0)                        # (D,)
        tau = F.normalize(vec, dim=-1)
    return tau.cpu().float()


class VJEPA21Aligner(nn.Module):
    """Frozen V-JEPA 2.1 ViT-g teacher, 384 resolution.

    Mirrors VJEPAAligner interface (compute_tau_batch) so diagnose_vjepa_tau.py
    and model_align.py can toggle between teachers via teacher_type.
    """

    def __init__(
        self,
        vjepa_weights_path: str,
        img_size: int = 384,
        device: torch.device | None = None,
    ):
        super().__init__()
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        # Kwargs from vjepa2/src/hub/backbones.py::_make_vjepa2_1_model (ViT-g preset)
        self.backbone = vit_giant_xformers_rope(
            img_size=(img_size, img_size),
            num_frames=64,
            tubelet_size=2,
            use_sdpa=True,
            use_SiLU=False,
            wide_SiLU=True,
            uniform_power=False,
            img_temporal_dim_size=1,       # enables img/video modality embedding
            interpolate_rope=True,
            return_all_tokens=True,        # hub default for ViT-g 2.1
            n_output_distillation=4,       # hub default for ViT-g 2.1
        ).to(self.device).eval()
        for p in self.backbone.parameters():
            p.requires_grad = False
        _load_pretrained_vjepa21_weights(self.backbone, vjepa_weights_path)
        self.pt_transform = _build_pt_video_transform(img_size)

    @torch.no_grad()
    def compute_tau_batch(self, vids_bthwc: torch.Tensor) -> torch.Tensor:
        B, T, _, _, _ = vids_bthwc.shape
        assert T >= 2 and T % 2 == 0, f"need T>=2 and even, got {T}"
        taus = []
        for i in range(B):
            clip = vids_bthwc[i]
            if clip.dtype != torch.uint8:
                clip = (clip.clamp(0, 1) * 255).to(torch.uint8).cpu()
            else:
                clip = clip.cpu()
            tau_i = _tau_from_clip(self.backbone, self.pt_transform, clip, self.device)
            taus.append(tau_i)
        return torch.stack(taus, dim=0)
