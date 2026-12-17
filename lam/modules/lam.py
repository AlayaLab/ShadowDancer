from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from lam.modules.blocks import patchify, unpatchify, SpatioTemporalTransformer, SpatioTransformer
from torch import Tensor
from torch.cuda.amp import autocast

class LatentActionModel(nn.Module):
    """Triple-head latent action VAE.

    Three prompt slots are appended to each frame's patch sequence — one for
    camera-only motion (cam), one for scene-dynamics-only (dyn), one for the
    joint case where both signals are present (full). All three slots
    participate in the encoder's self-attention so they can share
    representation, while each has its own readout head (fc_cam / fc_dyn /
    fc_full). Per-sample binary masks (mask_cam, mask_dyn) ∈ {0,1}² pick
    exactly one head per sample at the output:
        (1, 0) → z = fc_cam(h_cam)     camera only
        (0, 1) → z = fc_dyn(h_dyn)     dynamics only
        (1, 1) → z = fc_full(h_full)   joint cam+dyn (independent capacity,
                                       not algebraic combination)
    The decoder consumes z (still latent_dim wide, downstream consumers
    unchanged).
    """

    NUM_HEADS = 3  # [cam, dyn, full]

    def __init__(
            self,
            in_dim: int,
            model_dim: int,
            latent_dim: int,
            patch_size: int,
            enc_blocks: int,
            dec_blocks: int,
            num_heads: int,
            dropout: float = 0.0,
            causal_temporal: bool = False,
            trained_resolution: tuple = (256, 256),
            single_head: bool = False,   # ABLATION (iii): route ALL samples through fc_full
    ) -> None:
        super(LatentActionModel, self).__init__()
        self.single_head = bool(single_head)
        if self.single_head:
            print("[ABLATION] LatentActionModel: single_head=True (all samples -> fc_full)", flush=True)
        self.model_dim = model_dim
        self.latent_dim = latent_dim
        self.patch_size = patch_size
        # Resolution the LAM was TRAINED at. encode() inputs MUST be resized to this
        # (the encoder is res-specific: patchify token count scales with H/W, and the
        # model only ever saw this grid). Decoupled from the DiT training resolution.
        self.trained_resolution = tuple(trained_resolution)
        patch_token_dim = in_dim * patch_size ** 2

        # Three prompt slots: index 0 → cam, 1 → dyn, 2 → full (joint).
        self.action_prompt = nn.Parameter(torch.empty(1, 1, self.NUM_HEADS, patch_token_dim))
        nn.init.uniform_(self.action_prompt, a=-1, b=1)
        self.encoder = SpatioTemporalTransformer(
            in_dim=patch_token_dim,
            model_dim=model_dim,
            out_dim=model_dim,
            num_blocks=enc_blocks,
            num_heads=num_heads,
            dropout=dropout,
            causal_temporal=causal_temporal
        )
        self.fc_cam  = nn.Linear(model_dim, latent_dim * 2)
        self.fc_dyn  = nn.Linear(model_dim, latent_dim * 2)
        self.fc_full = nn.Linear(model_dim, latent_dim * 2)
        self.patch_up = nn.Linear(patch_token_dim, model_dim)
        self.action_up = nn.Linear(latent_dim, model_dim)
        self.decoder = SpatioTransformer(
            in_dim=model_dim,
            model_dim=model_dim,
            out_dim=patch_token_dim,
            num_blocks=dec_blocks,
            num_heads=num_heads,
            dropout=dropout
        )

        self.mu_record = None

    def _head_moments(self, fc: nn.Linear, h: Tensor) -> Tuple[Tensor, Tensor]:
        """Run one head's fc on the (B*(T-1), model_dim) hidden, return (mu, logvar) in fp32."""
        moments = fc(h)
        moments = torch.nan_to_num(moments, nan=0.0, posinf=0.0, neginf=0.0)
        mu, logvar = torch.chunk(moments, 2, dim=1)
        mu = mu.float()
        logvar = logvar.float()
        logvar = torch.nan_to_num(logvar, nan=0.0, posinf=0.0, neginf=0.0).clamp(-10.0, 10.0)
        return mu, logvar

    def encode(self, videos: Tensor,
               mask_cam: Tensor = None, mask_dyn: Tensor = None) -> Dict:
        """Encode videos to a 32-d masked-sum latent.

        Args:
            videos:   (B, T, H, W, 3) float clip
            mask_cam: (B,) float in {0,1} — camera head active flag
            mask_dyn: (B,) float in {0,1} — dynamics head active flag

        When masks are omitted (ToreWan inference / visualizers / external
        consumers that haven't been updated), both heads activate — the full
        camera+dynamics action is returned, which is what downstream
        conditioning wants. Pass explicit masks for training-time gating.

        Returns dict with:
            z_rep      : (B, T-1, 1, latent_dim)  — decoder input (masked sum)
            z_mu       : (B*(T-1), latent_dim)    — combined μ (for KL)
            z_var      : (B*(T-1), latent_dim)    — combined logvar (for KL)
            z_mu_cam, z_mu_dyn, z_var_cam, z_var_dyn — per-head diagnostics
        """
        B, T, _H, _W, _C = videos.shape
        # Resolution decoupling — SHARED by every model (1B/5B/inference all reach the LAM
        # through this one encode()). The LAM is resolution-specific: patchify token count
        # scales with H/W and the encoder only ever saw `trained_resolution`. Any caller may
        # pass a higher-res clip (DiT trains at 512/720p); resize it here so the LAM stays
        # in-distribution. No-op when already at trained_resolution.
        _lh, _lw = self.trained_resolution
        if (_H, _W) != (_lh, _lw):
            _v = videos.permute(0, 1, 4, 2, 3).reshape(B * T, _C, _H, _W)        # (B*T, 3, H, W)
            _v = nn.functional.interpolate(_v.float(), size=(_lh, _lw),
                                           mode="bilinear", align_corners=False)
            videos = _v.reshape(B, T, _C, _lh, _lw).permute(0, 1, 3, 4, 2).contiguous().to(videos.dtype)
        if mask_cam is None:
            mask_cam = torch.ones(B, device=videos.device)
        if mask_dyn is None:
            mask_dyn = torch.ones(B, device=videos.device)
        patches = patchify(videos, self.patch_size)
        action_pad = self.action_prompt.expand(B, T, -1, -1)        # (B, T, 3, D)
        padded_patches = torch.cat([action_pad, patches], dim=2)

        z = self.encoder(padded_patches)                            # (B, T, 3+N, E)
        # Slot 0 → cam, 1 → dyn, 2 → full. Take prompt slots for frames 1..T-1.
        h_cam  = z[:, 1:, 0].reshape(B * (T - 1), self.model_dim)
        h_dyn  = z[:, 1:, 1].reshape(B * (T - 1), self.model_dim)
        h_full = z[:, 1:, 2].reshape(B * (T - 1), self.model_dim)

        mu_cam,  lv_cam  = self._head_moments(self.fc_cam,  h_cam)
        mu_dyn,  lv_dyn  = self._head_moments(self.fc_dyn,  h_dyn)
        mu_full, lv_full = self._head_moments(self.fc_full, h_full)

        # Mask is per-sample; broadcast to per-frame (B*(T-1), 1).
        device = mu_cam.device
        m_cam = mask_cam.to(device=device, dtype=torch.float32).view(B, 1).expand(B, T - 1).reshape(-1, 1)
        m_dyn = mask_dyn.to(device=device, dtype=torch.float32).view(B, 1).expand(B, T - 1).reshape(-1, 1)

        # Discrete select: each sample's (m_cam, m_dyn) ∈ {0,1}² picks exactly
        # one head's (μ, logvar). Coefficients are mutually exclusive 0/1 per
        # sample so the active head's moments pass through unchanged:
        #   (1, 0) → cam   (0, 1) → dyn   (1, 1) → full   (0, 0) → 0 / 0
        #
        # No algebraic constraint between heads — fc_full learns the joint
        # case independently. Decoupling comes from data masking (cam-pure
        # samples train fc_cam only; dyn-pure samples train fc_dyn only;
        # mixed samples train fc_full only).
        c_cam  = m_cam * (1.0 - m_dyn)
        c_dyn  = m_dyn * (1.0 - m_cam)
        c_full = m_cam * m_dyn
        if self.single_head:
            # ABLATION (iii): single shared head — ignore routing, everything → fc_full.
            c_cam = torch.zeros_like(c_cam); c_dyn = torch.zeros_like(c_dyn)
            c_full = torch.ones_like(c_full)

        mu_combined = c_cam * mu_cam + c_dyn * mu_dyn + c_full * mu_full
        logvar_combined = c_cam * lv_cam + c_dyn * lv_dyn + c_full * lv_full
        # Guard the (0,0) "trivial" class so exp(logvar)=1 instead of degenerate.
        # When all coefficients are 0 the logvar above is 0 (=> var=1), which is
        # already well-conditioned. The clamp below is a belt-and-suspenders for
        # rare numerical blowups in lv_*.
        logvar_combined = logvar_combined.clamp(-10.0, 10.0)

        if not self.training:
            z_rep = mu_combined
        else:
            with autocast(False):
                # Single reparametrization on the combined distribution is
                # equivalent (in distribution) to per-head reparametrization
                # then masked sum, but uses one fewer randn.
                std = torch.exp(0.5 * logvar_combined)
                eps = torch.randn_like(std)
                z_rep_f32 = mu_combined + eps * std
            z_rep = z_rep_f32.to(torch.bfloat16 if mu_combined.dtype == torch.bfloat16 else mu_combined.dtype)

        z_rep = z_rep.reshape(B, T - 1, 1, self.latent_dim)

        if not self.training:
            if self.mu_record is None:
                self.mu_record = mu_combined
            else:
                self.mu_record = torch.cat([self.mu_record, mu_combined], dim=0)

        return {
            "patches": patches,
            "z_rep": z_rep,
            "z_mu": mu_combined,
            "z_var": logvar_combined,
            # Per-head diagnostics (no callers consume these yet, but cheap to expose).
            "z_mu_cam":  mu_cam,  "z_var_cam":  lv_cam,
            "z_mu_dyn":  mu_dyn,  "z_var_dyn":  lv_dyn,
            "z_mu_full": mu_full, "z_var_full": lv_full,
            "mask_cam": m_cam, "mask_dyn": m_dyn,
        }

    def forward(self, batch: Dict) -> Dict:
        """Encoder sees `source_videos` (extracts z); decoder reconstructs
        `target_videos[:, 1:]` from `target_videos[:, :-1]` visual context + z.

        Reads per-sample `mask_cam` and `mask_dyn` from `batch` (shape (B,) each).
        If absent (legacy callers / inference scripts that haven't been updated),
        defaults to (0, 1) — pure dynamics head — to mirror the old single-head
        behavior on body-motion data.
        """
        source = batch["source_videos"]
        target = batch["target_videos"]
        # Dataset returns uint8 (cheap to transfer). Convert to float [0,1] on device.
        if source.dtype == torch.uint8:
            source = source.float() / 255.0
        if target.dtype == torch.uint8:
            target = target.float() / 255.0
        H, W = target.shape[2:4]
        B = source.shape[0]
        device = source.device

        mask_cam = batch.get("mask_cam")
        mask_dyn = batch.get("mask_dyn")
        if mask_cam is None:
            mask_cam = torch.zeros(B, device=device)
        if mask_dyn is None:
            mask_dyn = torch.ones(B, device=device)

        outputs = self.encode(source, mask_cam, mask_dyn)          # patches here are of source (unused below)
        target_patches = patchify(target, self.patch_size)         # (B, T, N_spatial, patch_token_dim)
        video_patches = self.patch_up(target_patches[:, :-1])
        action_patches = self.action_up(outputs["z_rep"])
        video_action_patches = video_patches + action_patches

        del outputs["patches"]

        video_recon = self.decoder(video_action_patches)
        video_recon = torch.sigmoid(video_recon)
        outputs["recon"] = unpatchify(video_recon, self.patch_size, H, W)
        return outputs
