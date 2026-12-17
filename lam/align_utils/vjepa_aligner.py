"""
Frozen V-JEPA 2 teacher for τ-alignment regression.

Requires an external clone of the V-JEPA 2 repository:

    git clone https://github.com/facebookresearch/vjepa2.git

Then add its ``src/`` directory to your Python path, e.g.:

    export PYTHONPATH=/path/to/vjepa2:$PYTHONPATH

Only needed for LAM *training* — inference with FrozenLAMEncoder does not
use this module.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.cuda.amp import autocast

try:
    from src.models.vision_transformer import vit_giant_xformers_rope
    import src.datasets.utils.video.transforms as video_transforms
    import src.datasets.utils.video.volume_transforms as volume_transforms
except ImportError as exc:
    raise ImportError(
        "VJEPAAligner requires the V-JEPA 2 repository on your PYTHONPATH.\n"
        "  1. git clone https://github.com/facebookresearch/vjepa2.git\n"
        "  2. export PYTHONPATH=/path/to/vjepa2:$PYTHONPATH\n"
        "Only needed for LAM training; inference does not require it."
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


def _load_pretrained_vjepa_pt_weights(model, ckpt_path: str):
    import os as _os
    if _os.environ.get("LAM_SMOKE", "0") == "1":
        print(f"[VJEPAAligner SMOKE] skipping load of {ckpt_path} (random init)")
        return
    ckpt = torch.load(ckpt_path, weights_only=True, map_location="cpu")["encoder"]
    ckpt = {k.replace("module.", "").replace("backbone.", ""): v for k, v in ckpt.items()}
    msg = model.load_state_dict(ckpt, strict=False)
    print(f"[VJEPAAligner] loaded {ckpt_path} with msg: {msg}")


@torch.no_grad()
def _tau_from_clip(
    model_pt: nn.Module,
    pt_transform,
    clip_thwc_uint8: torch.Tensor,
    device: torch.device,
):
    """Compute τ vector from a video clip using deltas + L2-normalization."""
    T = clip_thwc_uint8.shape[0]
    assert T >= 2 and T % 2 == 0, f"need T>=2 and even, got {T}"

    clip_tchw = (clip_thwc_uint8.permute(0, 3, 1, 2).float() / 255.0)
    x = pt_transform(clip_tchw).unsqueeze(0).to(device)

    with autocast(False):
        feats = model_pt(x)
        _, P, D = feats.shape

        H = x.shape[-1]
        grid = (H // 16) * (H // 16)
        assert P % grid == 0
        t_tokens = P // grid
        feats_tsd = feats[0].view(t_tokens, grid, D)

        # Spatial mean → per-frame summary
        s_t = feats_tsd.mean(dim=1)

        # Temporal deltas → action-encoding vector
        vecs = s_t[1:] - s_t[:-1]
        vec = vecs.mean(dim=0)

        # L2-normalize
        tau = F.normalize(vec, dim=-1)
    return tau.cpu().float()


class VJEPAAligner(nn.Module):
    """Frozen V-JEPA 2 ViT-g teacher.

    DDP-safe: backbone loads on CPU; Lightning's parent `.to(device)` moves
    it to the rank-correct GPU. The `device` ctor arg is for standalone use
    only (diagnose scripts) — under Lightning we read the live device from
    the backbone parameters at every call.
    """
    def __init__(
        self,
        vjepa_weights_path: str,
        img_size: int = 384,
        device=None,
    ):
        super().__init__()
        self.backbone = vit_giant_xformers_rope(
            img_size=(img_size, img_size), num_frames=64).eval()
        for p in self.backbone.parameters():
            p.requires_grad = False
        _load_pretrained_vjepa_pt_weights(self.backbone, vjepa_weights_path)
        # Frozen teacher → permanently cast weights to bf16 (autocast can miss
        # hidden ops in V-JEPA's xformers attention; explicit dtype cast is the
        # only way to guarantee bf16 throughout the forward).
        self.backbone = self.backbone.to(torch.bfloat16)
        self.pt_transform = _build_pt_video_transform(img_size)
        self.img_size = int(img_size)
        if device is not None:                # standalone-only
            self.backbone = self.backbone.to(device)

    @property
    def device(self) -> torch.device:
        return next(self.backbone.parameters()).device

    @torch.no_grad()
    def compute_tau_batch(self, vids_bthwc: torch.Tensor) -> torch.Tensor:
        """All-GPU pipeline. With LAM_PROFILE_FINE=1, prints sub-phase timing
        (sync after every line) only on rank 0. Sync overhead is non-trivial,
        only enable when debugging."""
        import os, time
        FINE = os.environ.get("LAM_PROFILE_FINE", "0") == "1"
        try:
            rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
        except Exception:
            rank = 0
        timings = []
        def ck(label: str):
            if FINE and rank == 0:
                torch.cuda.synchronize()
                timings.append((label, time.time()))
        if FINE and rank == 0:
            ck("vjepa_start")

        B, T, _, _, _ = vids_bthwc.shape
        assert T >= 2 and T % 2 == 0, f"need T>=2 and even, got {T}"
        dev = self.device
        img_size = self.img_size

        x = vids_bthwc.to(dev, non_blocking=True)
        if x.dtype == torch.uint8:
            x = x.float() / 255.0
        elif x.dtype != torch.float32:
            x = x.float()
        x = x.permute(0, 4, 1, 2, 3).contiguous()
        ck("to_gpu+cast+permute")
        H, W = x.shape[-2], x.shape[-1]

        short_side = int(round(256.0 / 224.0 * img_size))
        if min(H, W) != short_side:
            scale = short_side / min(H, W)
            new_h, new_w = int(round(H * scale)), int(round(W * scale))
            x = x.permute(0, 2, 1, 3, 4).reshape(B * T, 3, H, W)
            x = F.interpolate(x, size=(new_h, new_w), mode="bilinear", align_corners=False)
            x = x.reshape(B, T, 3, new_h, new_w).permute(0, 2, 1, 3, 4).contiguous()
            H, W = new_h, new_w
        ck("resize")
        if H != img_size or W != img_size:
            top = max(0, (H - img_size) // 2)
            left = max(0, (W - img_size) // 2)
            x = x[..., top:top + img_size, left:left + img_size]
        ck("center_crop")

        if not hasattr(self, "_norm_mean") or self._norm_mean.device != dev:
            self._norm_mean = torch.tensor(IMAGENET_DEFAULT_MEAN, device=dev).view(1, 3, 1, 1, 1)
            self._norm_std  = torch.tensor(IMAGENET_DEFAULT_STD,  device=dev).view(1, 3, 1, 1, 1)
        x = (x - self._norm_mean) / self._norm_std
        ck("normalize")
        x = x.to(torch.bfloat16)
        ck("bf16_cast")

        feats = self.backbone(x)
        ck("backbone_forward")

        feats = feats.float()
        _, P, D = feats.shape
        grid = (img_size // 16) ** 2
        assert P % grid == 0, f"P={P} not divisible by grid={grid}"
        t_tokens = P // grid
        feats_btsd = feats.view(B, t_tokens, grid, D)
        s_t = feats_btsd.mean(dim=2)
        vecs = s_t[:, 1:] - s_t[:, :-1]
        vec = vecs.mean(dim=1)
        tau = F.normalize(vec, dim=-1)
        ck("post_proc")

        if FINE and rank == 0 and timings:
            t0 = timings[0][1]
            parts = []
            prev_t = t0
            for label, t in timings[1:]:
                parts.append(f"{label}={(t - prev_t) * 1000:5.0f}")
                prev_t = t
            total_ms = (timings[-1][1] - t0) * 1000
            print(f"[vjepa B={B}] " + "  ".join(parts) + f"  ::TOTAL={total_ms:5.0f}ms", flush=True)
        return tau
