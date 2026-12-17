"""Bidirectional action-conditioned diffusion model.

Heavy-copy from model/diffusion.py::CausalDiffusion.
Differences:
- generator is ActionWanDiffusionWrapper (I2V + action injection), bidirectional.
- text_encoder stays (Wan T5).
- generator_loss accepts `clip_fea`, `y`, `actions` and passes to generator.
- no per-frame-block logic (bidirectional uses uniform timestep).
"""
import os
from typing import Tuple, Optional
import torch

from model.base import BaseModel
from utils.wan_wrapper import (
    ActionWanDiffusionWrapper,
    WanTextEncoder,
    WanVAEWrapper,
)
from lam.model import LAM as TorebaLAM
from wan.modules.clip import CLIPModel
from wan.modules.siglip_encoder import (
    FrozenSiglipEncoder, SiglipFrameProjector,
    build_latent_siglip_index, group_by_latent,
)


class BidirectionalActionDiffusion(BaseModel):
    def __init__(self, args, device):
        super().__init__(args, device)
        if args.gradient_checkpointing:
            self.generator.model.enable_gradient_checkpointing()

        # Hyperparameters (same as CausalDiffusion)
        self.num_train_timestep = args.num_train_timestep
        self.min_step = int(0.02 * self.num_train_timestep)
        self.max_step = int(0.98 * self.num_train_timestep)
        self.guidance_scale = args.guidance_scale
        self.timestep_shift = getattr(args, "timestep_shift", 1.0)
        self.teacher_forcing = False  # no teacher forcing for bidirectional training
        self.noise_augmentation_max_timestep = 0

    def _initialize_models(self, args, device):
        """Override BaseModel: bidirectional + action + I2V generator.

        AR-long opt-in: set `use_ar_long: true` at config root to swap the
        bidirectional DiT for the causal+sink+sliding+relative-RoPE variant.
        AR-only kwargs (num_frame_per_block) live alongside the shared ones
        in `model_kwargs` and are silently dropped when use_ar_long is off.
        Default `use_ar_long=False` ⇒ existing behaviour is bit-identical.
        """
        # AR-specific kwargs that the bidirectional wrapper doesn't accept.
        _AR_ONLY_KWARGS = {"num_frame_per_block"}
        model_kwargs = dict(getattr(args, "model_kwargs", {}))
        use_ar_long = bool(getattr(args, "use_ar_long", False))
        if use_ar_long:
            self.generator = ActionARLongWanDiffusionWrapper(**model_kwargs)
        else:
            bidir_kwargs = {k: v for k, v in model_kwargs.items()
                            if k not in _AR_ONLY_KWARGS}
            self.generator = ActionWanDiffusionWrapper(**bidir_kwargs)

        # Training strategy — freeze DiT body by default, selectively unfreeze.
        train_mode = getattr(args, "train_mode", "action_plus")
        last_blocks_unfrozen = int(getattr(args, "last_blocks_unfrozen", 5))
        m = self.generator.model
        if train_mode == "action_only":
            m.requires_grad_(False)
            m.action_embedder.requires_grad_(True)
            m.action_gamma.requires_grad_(True)
        elif train_mode == "action_plus":
            # L2: action path + CLIP image adapter + last N DiT blocks
            m.requires_grad_(False)
            m.action_embedder.requires_grad_(True)
            m.action_gamma.requires_grad_(True)
            if hasattr(m, "img_emb"):
                m.img_emb.requires_grad_(True)
            for blk in m.blocks[-last_blocks_unfrozen:]:
                for p in blk.parameters():
                    p.requires_grad_(True)
        elif train_mode == "full":
            m.requires_grad_(True)
        else:
            raise ValueError(f"unknown train_mode={train_mode}")
        n_train = sum(p.numel() for p in m.parameters() if p.requires_grad)
        n_total = sum(p.numel() for p in m.parameters())
        print(f"[{train_mode}] trainable params: {n_train:,} / {n_total:,} "
              f"({100.0 * n_train / n_total:.3f}%)")

        # Text encoder (Wan T5) — frozen
        self.text_encoder = WanTextEncoder()
        self.text_encoder.requires_grad_(False)

        # VAE — frozen
        self.vae = WanVAEWrapper()
        self.vae.requires_grad_(False)

        # LAM — our Toreba-finetuned, frozen
        lam_kwargs = getattr(args, "lam_kwargs", {})
        self.lam = TorebaLAM(**lam_kwargs)
        _skip = bool(os.environ.get("TOREWAN_SKIP_LOAD") or os.environ.get("LAM_SMOKE"))
        if args.lam_ckpt and not _skip:
            print(f"[load] LAM ckpt: {args.lam_ckpt}", flush=True)
            sd = torch.load(args.lam_ckpt, map_location="cpu", weights_only=False)
            if "state_dict" in sd:
                sd = sd["state_dict"]
            missing, unexpected = self.lam.load_state_dict(sd, strict=False)
            print(f"[load] LAM loaded — missing={len(missing)} unexpected={len(unexpected)}", flush=True)
        else:
            print("[load] LAM: no ckpt specified, random init", flush=True)
        self.lam.eval().requires_grad_(False)

        # CLIP image encoder — from SkyReels-V2 weights, frozen
        clip_ckpt = getattr(args, "clip_checkpoint", None)
        clip_tok  = getattr(args, "clip_tokenizer", None)
        if clip_ckpt and clip_tok:
            self.clip = CLIPModel(dtype=torch.float32, device="cpu",
                                  checkpoint_path=clip_ckpt,
                                  tokenizer_path=clip_tok)
            self.clip.model.eval().requires_grad_(False)
        else:
            self.clip = None

        # Phase 2: source channel concat conditioning
        self.use_source_cond = bool(getattr(args, "use_source_cond", False))
        self.source_cond_drop_distinct_p = float(getattr(args, "source_cond_drop_distinct_p", 0.50))
        self.source_cond_drop_same_p    = float(getattr(args, "source_cond_drop_same_p",    0.95))
        if self.use_source_cond:
            print(f"[source_cond] enabled  "
                  f"drop_distinct={self.source_cond_drop_distinct_p}  "
                  f"drop_same={self.source_cond_drop_same_p}", flush=True)

        # SigLIP semantic ref-video encoder (Phase 1)
        self.use_siglip = bool(getattr(args, "use_siglip", False))
        if self.use_siglip:
            model_id = getattr(args, "siglip_model_id",
                               "google/siglip-so400m-patch14-384")
            self.siglip_enc = FrozenSiglipEncoder(model_id)
            self.siglip_enc.eval().requires_grad_(False)
            # Projector (trainable): CLS [1152] → [1536], one token per frame
            self.siglip_proj = SiglipFrameProjector(
                in_dim=self.siglip_enc.model.config.hidden_size,
                out_dim=self.generator.model.dim,
            )
            # Precompute per-latent frame index (reused every forward)
            self.register_buffer(
                "_siglip_lat_idx",
                build_latent_siglip_index(F_vid=81, F_lat=21),
                persistent=False,
            )
            self.siglip_drop_distinct_p = float(getattr(args, "siglip_drop_distinct_p", 0.30))
            self.siglip_drop_same_p    = float(getattr(args, "siglip_drop_same_p", 0.80))
            print(f"[siglip] enabled: {model_id}  "
                  f"drop_distinct={self.siglip_drop_distinct_p}  "
                  f"drop_same={self.siglip_drop_same_p}", flush=True)
        else:
            self.siglip_enc  = None
            self.siglip_proj = None

        # Scheduler
        self.scheduler = self.generator.get_scheduler()
        self.scheduler.timesteps = self.scheduler.timesteps.to(device)

    @torch.no_grad()
    def encode_actions(self, source_video: torch.Tensor, num_latent_frames: int,
                       compression_ratio: int = 4,
                       mask_cam: Optional[torch.Tensor] = None,
                       mask_dyn: Optional[torch.Tensor] = None) -> torch.Tensor:
        """source_video: (B, T, 3, H, W) in [0, 1]. Returns actions (B, F_lat, r=compression_ratio, D).

        mask_cam/mask_dyn (each (B,) float in {0,1}) pick the LAM head per sample:
            (1, 0) → fc_cam (camera-only)
            (0, 1) → fc_dyn (dynamics-only)
            (1, 1) → fc_full (joint)
        When omitted (inference), the LAM defaults both to 1 → fc_full, which is
        what conditioning downstream wants.

        Derived from Olaf-World's `process_actions_for_latent_space`
        (world_model/inference/action_transfer.py), with ONE deliberate deviation:
        we pad the zero at the HEAD instead of the TAIL.
        """
        B, T = source_video.shape[0], source_video.shape[1]
        out_dtype = source_video.dtype
        # LAM expects fp32 input shape (B, T, H, W, 3). Resolution decoupling (resize source
        # -> the LAM's trained_resolution) lives INSIDE LatentActionModel.encode (shared by
        # ALL models), so nothing to do here.
        x = source_video.to(torch.float32).permute(0, 1, 3, 4, 2).contiguous()    # (B, T, H, W, 3) fp32
        lam_out = self.lam.lam.encode(x, mask_cam=mask_cam, mask_dyn=mask_dyn)
        z_rep = lam_out["z_rep"]                                                  # (B, T-1, 1, D)
        z = z_rep.squeeze(2)                                                      # (B, T-1, D)

        # IMPORTANT: we pad at the HEAD (not tail like Olaf).
        # Olaf's code pads at tail: z_full = [a_0, a_1, ..., a_79, 0]. With the
        # grouping `s = 1 + (i-1)*r`, this makes:
        #   latent 0 ← [a_0] × r  (masked anyway by DiT, so a_0 is lost)
        #   latent 1 ← [a_1, a_2, a_3, a_4]  (off by 1 vs latent 1's pixel window)
        #   ...
        #   latent 20 ← [..., a_79, 0]
        # a_0 (pixel 0→1 transition) gets masked and lost. Every latent i is
        # offset by +1 from its true pixel-motion window.
        #
        # Head pad: z_full = [0, a_0, a_1, ..., a_79]. Same grouping gives:
        #   latent 0 ← [0] × r  (zero broadcast, masked anyway — fine)
        #   latent 1 ← [a_0, a_1, a_2, a_3]  (pixel 0→1, 1→2, 2→3, 3→4 — exactly latent 1's window)
        #   ...
        #   latent 20 ← [a_76, ..., a_79]
        # All 80 LAM actions are used, each aligned to the correct latent's
        # VAE-compressed pixel window. The anchor latent 0 gets a true zero
        # (no prior transition exists for the first frame).
        D = z.shape[-1]
        pad = torch.zeros(B, 1, D, device=z.device, dtype=z.dtype)
        z_full = torch.cat([pad, z], dim=1)                                       # (B, T, D) — HEAD pad

        # Group into (B, F_lat, r, D) using Olaf's scheme
        F_lat = int(num_latent_frames)
        r = int(compression_ratio)
        out = torch.zeros(B, F_lat, r, D, device=z.device, dtype=z.dtype)
        out[:, 0, :, :] = z_full[:, 0:1, :].expand(B, r, D)
        for i in range(1, F_lat):
            s = 1 + (i - 1) * r
            if s >= T:
                break
            chunk = z_full[:, s:min(s + r, T), :]
            n = chunk.shape[1]
            if n < r:
                chunk = torch.cat(
                    [chunk, torch.zeros(B, r - n, D, device=z.device, dtype=z.dtype)],
                    dim=1,
                )
            out[:, i, :, :] = chunk
        return out.to(dtype=out_dtype).contiguous()

    @torch.no_grad()
    def encode_clip(self, first_frame_neg1_1: torch.Tensor) -> torch.Tensor:
        """first_frame (B, 3, H, W) in [-1, 1]. Returns CLIP features (B, 257, 1280)."""
        if self.clip is None:
            raise RuntimeError("CLIP not initialized; set clip_checkpoint + clip_tokenizer in config")
        # CLIP.visual iterates videos, each element must be (C, T, H, W) — not (T, C, H, W)!
        # See Olaf-World/wan/image2video.py: clip.visual([img[:, None, :, :]])
        videos = first_frame_neg1_1.unsqueeze(2)  # (B, 3, 1, H, W) — T=1 frame
        return self.clip.visual(videos).to(dtype=first_frame_neg1_1.dtype)

    def encode_siglip(
        self,
        ref_video: torch.Tensor,          # [B, F_vid, 3, H, W] float [0, 1]
        is_distinct: torch.Tensor,        # [B] bool — src != tgt
        training: bool = True,
    ) -> Optional[torch.Tensor]:
        """Encode ref video through frozen SigLIP + trainable projector.

        Applies per-sample drop according to siglip_drop_distinct_p / same_p.
        Returns [B, F_lat, stride*n_tokens, model_dim] or None if disabled.
        """
        if not self.use_siglip:
            return None

        B, F_vid = ref_video.shape[:2]
        device = ref_video.device

        # Per-sample drop mask
        keep = torch.ones(B, dtype=torch.bool, device=device)
        if training:
            for i in range(B):
                p = self.siglip_drop_same_p if not is_distinct[i] else self.siglip_drop_distinct_p
                if torch.rand(1).item() < p:
                    keep[i] = False

        if not keep.any():
            return None   # all dropped — skip encoder forward entirely

        # Encode only the kept samples (saves compute when drop rate is high)
        ref_kept = ref_video[keep]                               # [B', F_vid, 3, H, W]
        B_kept = ref_kept.shape[0]

        # SigLIP forward: [B'*F_vid, 3, H, W] → CLS [B'*F_vid, 1152]
        flat = ref_kept.flatten(0, 1)                            # [B'*F_vid, 3, H, W]
        with torch.no_grad():
            cls_feats = self.siglip_enc(flat.to(
                next(self.siglip_enc.parameters()).dtype
            ))                                                   # [B'*F_vid, hidden] (bf16)

        # Cast to projector dtype (fp32) — the encoder runs bf16 to save memory,
        # but the trainable projector keeps fp32 master weights for AdamW.
        proj_dtype = next(self.siglip_proj.parameters()).dtype
        proj = self.siglip_proj(cls_feats.to(proj_dtype))        # [B'*F_vid, 1, model_dim]
        proj = proj.view(B_kept, F_vid, *proj.shape[1:])         # [B', F_vid, 1, model_dim]
        if F_vid == 81:
            lat_idx = self.siglip_lat_idx.to(device)
        else:
            F_lat = (F_vid - 1) // 4 + 1
            lat_idx = build_latent_siglip_index(F_vid=F_vid, F_lat=F_lat).to(device)
        grouped = group_by_latent(proj, lat_idx)                 # [B', F_lat, 4, model_dim]

        # Scatter back into full-batch tensor (dropped samples stay zero)
        out = torch.zeros(B, *grouped.shape[1:], dtype=grouped.dtype, device=device)
        out[keep] = grouped
        return out                                               # [B, 21, 64, model_dim]

    @property
    def siglip_lat_idx(self):
        return self._siglip_lat_idx if self.use_siglip else None

    def build_source_cond(
        self,
        source_latent: torch.Tensor,    # [B, F, 16, H', W']  VAE-encoded
        is_distinct: torch.Tensor,       # [B] bool
        training: bool = True,
    ) -> Optional[torch.Tensor]:
        """Build source_cond [B, F, 20, H', W'] = cat(mask[4ch], latent[16ch]).

        Applies per-sample drop following the shortcut-prevention protocol:
          - src != tgt: drop with source_cond_drop_distinct_p  (CFG null augment)
          - src == tgt: drop with source_cond_drop_same_p      (≈1 to block shortcut)
        Returns None when ALL samples are dropped (skip the cat entirely).
        """
        if not self.use_source_cond:
            return None

        B, F, C, H, W = source_latent.shape
        device = source_latent.device

        keep = torch.ones(B, dtype=torch.bool, device=device)
        if training:
            for i in range(B):
                p = self.source_cond_drop_same_p if not is_distinct[i] else self.source_cond_drop_distinct_p
                if torch.rand(1).item() < p:
                    keep[i] = False

        # Allocate output tensor (dropped samples get all zeros = null source)
        mask    = torch.zeros(B, F, 4,  H, W, dtype=source_latent.dtype, device=device)
        latent  = torch.zeros(B, F, 16, H, W, dtype=source_latent.dtype, device=device)

        if keep.any():
            mask[keep]   = 1.0                    # mask=1 signals "source provided"
            latent[keep] = source_latent[keep]

        return torch.cat([mask, latent], dim=2)   # [B, F, 20, H', W']

    def generator_loss(
        self,
        image_or_video_shape,
        conditional_dict: dict,
        unconditional_dict: dict,
        clean_latent: torch.Tensor,     # [B, F, 16, H/8, W/8]
        initial_latent: torch.Tensor = None,
        clip_fea: Optional[torch.Tensor] = None,          # [B, 257, 1280]
        y: Optional[torch.Tensor] = None,                 # [B, F, 20, H/8, W/8]
        actions: Optional[torch.Tensor] = None,           # [B, F, r, action_dim]
        context_siglip: Optional[torch.Tensor] = None,   # [B, F_lat, K, model_dim] or None
        source_cond: Optional[torch.Tensor] = None,       # [B, F, 20, H', W'] or None
    ) -> Tuple[torch.Tensor, dict]:
        """Flow matching MSE loss on bidirectional action-conditioned I2V DiT."""
        noise = torch.randn_like(clean_latent)
        batch_size, num_frame = image_or_video_shape[:2]

        # Uniform timestep across frames (bidirectional)
        index = self._get_timestep(
            0, self.scheduler.num_train_timesteps,
            batch_size, num_frame,
            num_frame_per_block=1,
            uniform_timestep=True,
        )
        timestep = self.scheduler.timesteps[index].to(
            dtype=self.dtype, device=self.device
        )

        noisy_latents = self.scheduler.add_noise(
            clean_latent.flatten(0, 1),
            noise.flatten(0, 1),
            timestep.flatten(0, 1),
        ).unflatten(0, (batch_size, num_frame))

        training_target = self.scheduler.training_target(
            clean_latent, noise, timestep
        )

        flow_pred, x0_pred = self.generator(
            noisy_image_or_video=noisy_latents,
            conditional_dict=conditional_dict,
            timestep=timestep,
            clip_fea=clip_fea,
            y=y,
            actions=actions,
            context_siglip=context_siglip,
            source_cond=source_cond,
        )

        loss = torch.nn.functional.mse_loss(
            flow_pred.float(), training_target.float(), reduction="none"
        ).mean(dim=(2, 3, 4))
        loss = loss * self.scheduler.training_weight(timestep).unflatten(
            0, (batch_size, num_frame)
        )
        loss = loss.mean()

        log_dict = {
            "x0": clean_latent.detach(),
            "x0_pred": x0_pred.detach(),
        }
        return loss, log_dict
