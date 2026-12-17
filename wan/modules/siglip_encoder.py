"""SigLIP per-frame CLS encoder for semantic ref-video conditioning.

Data flow (per forward call):
    ref_video [B, F_vid, 3, H, W]  (any resolution, float [0,1])
        → resize each frame to (384, 384), normalize
        → SigLIP encoder [B*F_vid, 1152]   (CLS token only, frozen so400m)
        → SiglipFrameProjector: LN → Linear(1152→1536) → GELU → Linear(1536→1536)
        → [B*F_vid, 1536]
        → reshape [B, F_vid, 1, 1536]
        → per-latent grouping [B, F_lat=21, 4, 1536]

The CLS token is what SigLIP directly optimises for image-text alignment —
it carries the richest semantic summary of each frame ("what is this action").
Patch tokens (spatial detail) are discarded; spatial fidelity is handled by
the Phase-2 source-latent channel concat instead.

The grouped tensor is passed as `context_siglip` into WanI2VCrossAttention.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


# ── Projector ──────────────────────────────────────────────────────────────────

class SiglipFrameProjector(nn.Module):
    """Project per-frame SigLIP CLS features into the DiT's model dimension.

    Input:  [N, in_dim]    (one CLS vector per frame, N = B * F_vid)
    Output: [N, 1, out_dim]  (single token per frame, ready for grouping)
    """

    def __init__(self, in_dim: int = 1152, out_dim: int = 1536) -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, out_dim),
            nn.GELU(),
            nn.Linear(out_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [N, in_dim]  CLS token per frame
        Returns:
            [N, 1, out_dim]  single projected token per frame
        """
        return self.proj(x).unsqueeze(1)    # [N, 1, out_dim]


# ── Per-latent grouping ────────────────────────────────────────────────────────

def build_latent_siglip_index(F_vid: int = 81, F_lat: int = None) -> torch.Tensor:
    """Frame-index lookup table mapping each latent frame to its source frames.

    Wan VAE: 81 RGB frames → 21 latents (4× temporal compression).
    Latent 0 = I2V anchor (frame 0); latents 1-20 map to frames 1-4, 5-8, …

    F_lat defaults to the Wan-VAE-correct latent count 1 + (F_vid-1)//4 so the
    index is valid for ANY F_vid (e.g. 69→18, 81→21), not just 81. Passing an
    explicit F_lat overrides. Returns: LongTensor [F_lat, stride].
    """
    if F_lat is None:
        F_lat = 1 + (F_vid - 1) // 4
    stride = (F_vid - 1) // (F_lat - 1)
    idx = []
    for t in range(F_lat):
        if t == 0:
            idx.append([0] * stride)        # anchor: repeat frame 0
        else:
            start = (t - 1) * stride + 1
            idx.append(list(range(start, start + stride)))
    return torch.tensor(idx, dtype=torch.long)   # [F_lat, stride=4]


def group_by_latent(
    siglip_emb: torch.Tensor,
    index: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Rearrange [B, F_vid, T, D] → [B, F_lat, stride*T, D].

    With CLS-only projection T=1, so output is [B, 21, 4, D]:
    each latent frame attends to 4 consecutive CLS tokens.

    Args:
        siglip_emb: [B, F_vid=81, T=1, model_dim]
        index:      [F_lat=21, stride=4] LongTensor (precomputed once)
    Returns:
        [B, F_lat=21, stride*T=4, model_dim]
    """
    if index is None:
        index = build_latent_siglip_index(F_vid=siglip_emb.shape[1])
        index = index.to(siglip_emb.device)

    B, F_vid, T, D = siglip_emb.shape
    F_lat, stride = index.shape

    flat_idx = index.reshape(-1)                         # [F_lat*stride]
    gathered = siglip_emb[:, flat_idx]                   # [B, F_lat*stride, T, D]
    gathered = gathered.view(B, F_lat, stride, T, D)
    return gathered.flatten(2, 3)                        # [B, F_lat, stride*T, D]


# ── Frozen SigLIP wrapper ──────────────────────────────────────────────────────

SIGLIP_MEAN = [0.5, 0.5, 0.5]
SIGLIP_STD  = [0.5, 0.5, 0.5]


class FrozenSiglipEncoder(nn.Module):
    """Frozen SiglipVisionModel returning the CLS token per frame.

    The CLS token is the primary output of SigLIP — it is directly optimised
    by the sigmoid image-text contrastive loss and carries the most compact
    semantic summary of the image.  Patch tokens (spatial detail) are
    discarded; spatial fidelity is provided by Phase-2 source channel concat.
    """

    def __init__(self, model_id: str = "google/siglip-so400m-patch14-384") -> None:
        super().__init__()
        from transformers import SiglipVisionModel, SiglipImageProcessor
        self.model = SiglipVisionModel.from_pretrained(model_id)
        self.processor = SiglipImageProcessor.from_pretrained(model_id)
        self.model.eval().requires_grad_(False)

        mean = torch.tensor(SIGLIP_MEAN).view(1, 3, 1, 1)
        std  = torch.tensor(SIGLIP_STD).view(1, 3, 1, 1)
        self.register_buffer("mean", mean)
        self.register_buffer("std",  std)
        self.image_size = self.processor.size.get("height", 384)

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [N, 3, H, W]  float in [0, 1]  (any resolution)
        Returns:
            cls_features: [N, hidden_size=1152]  — CLS token only
        """
        if x.shape[-2:] != (self.image_size, self.image_size):
            x = F.interpolate(
                x, size=(self.image_size, self.image_size),
                mode="bilinear", align_corners=False
            )
        x = (x - self.mean.to(x)) / self.std.to(x)
        outputs = self.model(pixel_values=x)
        # last_hidden_state: [N, 1 + num_patches, hidden]
        # Position 0 is the CLS token — the text-aligned semantic summary.
        return outputs.last_hidden_state[:, 0]    # [N, hidden_size]
