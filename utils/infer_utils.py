"""Inference sampling and video visualization helpers."""
import subprocess
import numpy as np
import torch

from utils.scheduler import FlowMatchScheduler


def save_h264(frames_u8, path, fps=8):
    H, W = frames_u8[0].shape[:2]
    ph, pw = H % 2, W % 2
    if ph or pw:
        frames_u8 = [np.pad(f, ((0, ph), (0, pw), (0, 0)), mode="edge") for f in frames_u8]
        H, W = frames_u8[0].shape[:2]
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{W}x{H}", "-pix_fmt", "rgb24",
        "-r", str(fps), "-i", "-",
        "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-preset", "veryfast", "-crf", "20",
        "-movflags", "+faststart",
        path,
    ]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for f in frames_u8:
        p.stdin.write(np.ascontiguousarray(f).tobytes())
    p.stdin.close()
    p.wait()


def tensor_to_uint8(vid_bfchw_neg1_1):
    """(F, 3, H, W) in [-1,1] -> list of (H, W, 3) uint8."""
    vid = (vid_bfchw_neg1_1.clamp(-1, 1) + 1.0) / 2.0
    vid = vid.permute(0, 2, 3, 1).float().cpu().numpy()
    return [(f * 255).clip(0, 255).astype(np.uint8) for f in vid]


def save_panels(out_path, *panels, fps=10):
    """Concatenate any number of [F, H, W, 3] uint8 panel sequences side-by-side
    and save as h264 mp4. None panels are skipped; lengths are truncated to
    the shortest non-None panel.

    Use cases:
        save_panels(p, src, gt, gen)   # 3-panel — paired sanity (src/tgt same seq)
        save_panels(p, src, gen)       # 2-panel — cross-task / cross-dataset (no GT)
        save_panels(p, gt, gen)        # 2-panel — legacy gt-vs-gen viz
    """
    panels = [p for p in panels if p is not None and len(p) > 0]
    if not panels:
        raise ValueError("save_panels: no non-empty panels provided")
    F_min = min(len(p) for p in panels)
    sbs = [np.concatenate([p[k] for p in panels], axis=1) for k in range(F_min)]
    save_h264(sbs, out_path, fps=fps)
    return F_min


@torch.no_grad()
def run_inference(model, batch, dtype, num_steps=20,
                  guidance_scale=5.0,
                  negative_prompt="blurry, static, poor quality",
                  legacy_cfg=False,
                  denoising_step_list=None,
                  ablate_z=False, ablate_assets=False,
                  z_source_video=None, shuffle_z=False, degrade_assets=0):
    """... ablate_z: zero the latent action (no motion signal); ablate_assets:
    drop source_cond + SigLIP appearance routes. Inference-time ablations for the
    z/pairing/assets ladder (no retraining).

    z and the asset streams normally read the SAME source clip. The last three
    arguments split them apart for the mismatch audit (all no-ops by default):
    z_source_video reads z from a different clip than the assets, shuffle_z
    permutes z along latent time, degrade_assets blurs the asset stream by an
    integer factor while z stays clean."""
    """Sample a video via flow matching scheduler, using pretrained-class prep.

    Classifier-free guidance (CFG) is applied when guidance_scale > 1.0,
    matching Olaf-World's inference pipeline. This is critical for good
    output quality from pretrained or partially-trained models.
    """
    device = next(model.generator.parameters()).device
    frames = batch["frames"].to(device=device, dtype=dtype)                      # (B, F, 3, H, W)
    source_video = batch["source_video"].to(device=device, dtype=dtype)
    first_frame = batch["first_frame"].to(device=device, dtype=dtype)

    # Encode all conditions (same pipeline as training)
    clean_latent = model.vae.encode_to_latent(frames.permute(0, 2, 1, 3, 4)).to(dtype=dtype)  # (B, F_lat, 16, H8, W8)
    B, F_lat, C, H8, W8 = clean_latent.shape
    # mask_cam / mask_dyn must travel with the batch into LAM.encode so the
    # right 3-prompt head fires for each sample (smpl_dyn→fc_dyn, smpl_cam→
    # fc_cam, smpl_cam_dyn / uni3c / dynamo_gta→fc_full, …).  Without this the
    # default in LAM.encode is mask_cam=mask_dyn=1 → ALL samples go through
    # fc_full at val viz, which is the wrong head for cam-only / dyn-only
    # sources and reads as "broken disentanglement" on the saved mp4s.
    mask_cam = batch.get("mask_cam")
    mask_dyn = batch.get("mask_dyn")
    if mask_cam is not None and not isinstance(mask_cam, torch.Tensor):
        mask_cam = torch.tensor(mask_cam, dtype=torch.float32, device=device)
    if mask_dyn is not None and not isinstance(mask_dyn, torch.Tensor):
        mask_dyn = torch.tensor(mask_dyn, dtype=torch.float32, device=device)
    if mask_cam is not None:
        mask_cam = mask_cam.to(device=device, dtype=torch.float32)
    if mask_dyn is not None:
        mask_dyn = mask_dyn.to(device=device, dtype=torch.float32)
    z_source = source_video if z_source_video is None else \
        z_source_video.to(device=device, dtype=dtype)
    asset_source = source_video
    if degrade_assets and int(degrade_assets) > 1:
        f = int(degrade_assets)
        Bs, Fs, Cs, Hs, Ws = asset_source.shape
        flat = asset_source.reshape(Bs * Fs, Cs, Hs, Ws)
        flat = torch.nn.functional.interpolate(flat, scale_factor=1.0 / f, mode="area")
        flat = torch.nn.functional.interpolate(flat, size=(Hs, Ws), mode="bilinear",
                                               align_corners=False)
        asset_source = flat.reshape(Bs, Fs, Cs, Hs, Ws)
    actions = model.encode_actions(
        z_source, num_latent_frames=F_lat, compression_ratio=4,
        mask_cam=mask_cam, mask_dyn=mask_dyn,
    ).to(dtype=dtype)
    if ablate_z:                       # ABLATION (a): no latent action → pure I2V
        actions = torch.zeros_like(actions)
    if shuffle_z:                      # temporal order of z destroyed, assets intact
        actions = actions[:, torch.randperm(actions.shape[1], device=actions.device)]
    clip_fea = model.encode_clip(first_frame).to(dtype=dtype)

    # SigLIP + source_cond conditioning. At val we MUST hide spatial src from
    # DiT for src==tgt samples (is_distinct=False) — otherwise SigLIP features
    # / source_cond's tgt-latent leak the answer and the viz tests nothing.
    # Training enforces this via drop_same_p=0.95/0.80; at val we make it
    # deterministic (always drop is_distinct=False rows). `is_distinct=True`
    # samples are the informative paired-data tests and keep their src signal.
    is_distinct = batch.get("is_distinct")
    if is_distinct is not None and not isinstance(is_distinct, torch.Tensor):
        is_distinct = torch.tensor(is_distinct, dtype=torch.bool, device=device)

    context_siglip = None
    if getattr(model, "use_siglip", False) and is_distinct is not None and not ablate_assets:
        # source_video is in [0,1] (zero_one_keys at batch_to_device_float).
        context_siglip = model.encode_siglip(asset_source, is_distinct, training=False)
        if context_siglip is not None:
            # Force-drop src==tgt rows: zero matches what training-time drop
            # produces (encode_siglip returns zeros for dropped samples).
            same = ~is_distinct
            if same.any():
                context_siglip[same] = 0
            context_siglip = context_siglip.to(dtype=dtype)

    source_cond = None
    if getattr(model, "use_source_cond", False) and is_distinct is not None and not ablate_assets:
        # Reuse clean_latent for src==tgt samples (causal+identical input → identical latent).
        src_latent_full = clean_latent.clone()
        if is_distinct.any():
            distinct_idx = is_distinct.nonzero(as_tuple=True)[0]
            src_for_vae = (asset_source[distinct_idx]
                           .permute(0, 2, 1, 3, 4) * 2.0 - 1.0)
            src_lat_distinct = model.vae.encode_to_latent(src_for_vae).to(dtype=dtype)
            src_latent_full[distinct_idx] = src_lat_distinct
        source_cond = model.build_source_cond(src_latent_full, is_distinct, training=False)
        if source_cond is not None:
            # Force-drop src==tgt rows: zero matches build_source_cond's drop
            # output (mask=0 indicates "source not provided", latent=0).
            same = ~is_distinct
            if same.any():
                source_cond[same] = 0
            source_cond = source_cond.to(dtype=dtype)

    # y (SkyReels-V2 recipe)
    F_vid = frames.shape[1]; H, W = frames.shape[-2], frames.shape[-1]
    zero_pad = torch.zeros(B, 3, F_vid - 1, H, W, device=device, dtype=dtype)
    y_video = torch.cat([first_frame.unsqueeze(2), zero_pad], dim=2)
    y_lat = model.vae.encode_to_latent(y_video).to(dtype=dtype)
    y_lat = y_lat.permute(0, 2, 1, 3, 4)     # (B, 16, F_lat, H8, W8)
    mask = torch.ones_like(y_lat); mask[:, :, 1:] = 0
    y = torch.cat([mask[:, :4], y_lat], dim=1).permute(0, 2, 1, 3, 4)            # (B, F_lat, 20, H8, W8)

    # Text conditioning — broadcast a single prompt to batch size B so the
    # text-cond batch matches clean_latent/actions/etc. (fixes bs>1 viz).
    _p = batch["prompts"]
    if isinstance(_p, str):
        prompts_list = [_p] * B
    elif isinstance(_p, (list, tuple)):
        if len(_p) == 1:
            prompts_list = [_p[0]] * B
        elif len(_p) == B:
            prompts_list = list(_p)
        else:
            prompts_list = [_p[0]] * B
    else:
        prompts_list = [""] * B
    cond_dict = model.text_encoder(text_prompts=prompts_list)
    # Unconditional text encoding for CFG (only when guidance_scale > 1)
    use_cfg = float(guidance_scale) > 1.0
    uncond_dict = None
    if use_cfg:
        uncond_dict = model.text_encoder(text_prompts=[negative_prompt] * B)

    # ─────────────────────────────────────────────────────────────────────────
    # AR (block-causal streaming) inference: chunk-by-chunk with a rolling KV
    # cache, exactly how the causal model runs at deployment. Each chunk attends
    # ONLY to past chunks via the KV cache (not the full sequence), and the
    # per-frame conditions (action z / y / source_cond / SigLIP) are sliced to
    # each chunk's frame window. This is the correct inference for use_infinite_ar
    # models — the full-sequence sampler below is for the bidirectional model.
    # Detection: only the causal AR wrapper exposes init_kv_caches.
    # ─────────────────────────────────────────────────────────────────────────
    if hasattr(model.generator, "init_kv_caches"):
        # Reuse the EXISTING, validated chunk-AR rollout — the SAME pipeline the
        # DMD self-forcing stage uses. It slices the per-chunk conditions, rolls
        # the KV cache, and updates it with the clean chunk between blocks. Do NOT
        # hand-roll the chunk loop (batch/cache edge cases are already handled).
        from pipeline.self_forcing_training import SelfForcingTrainingPipeline
        _inner = getattr(model.generator.model, "module", model.generator.model)
        _, p_h, p_w = _inner.patch_size
        frame_seqlen = (H8 // p_h) * (W8 // p_w)
        # Denoising schedule. Two regimes:
        #   - AR teacher-forcing model (multi-step): build a num_steps (~30) flow-
        #     match schedule — it's NOT distilled, needs many steps for sharpness.
        #   - DMD-distilled model (few-step): the caller passes the model's actual
        #     (warped) `denoising_step_list` (e.g. 4 steps) — viz MUST use the same
        #     few-step regime the generator was distilled on, else it's off-regime.
        if denoising_step_list is not None:
            denoising_step_list = torch.as_tensor(denoising_step_list, dtype=torch.long)
        else:
            _dn_sched = FlowMatchScheduler(shift=5.0, sigma_min=0.0, extra_one_step=True)
            _dn_sched.set_timesteps(num_steps, training=False)
            denoising_step_list = _dn_sched.timesteps.to(torch.long)
        pipe = SelfForcingTrainingPipeline(
            denoising_step_list=denoising_step_list,
            scheduler=model.scheduler,
            generator=model.generator,
            num_frame_per_block=int(getattr(model.generator, "num_frame_per_block", 3)),
            same_step_across_blocks=True,
            last_step_only=True,                 # full denoise per chunk (clean viz, not a training trajectory)
            num_max_frames=F_lat,
            context_noise=0,
            independent_first_frame=getattr(model, "independent_first_frame", False),
        )
        # Override the 1.3B hardcode (frame_seq_length=1560 = 480p latent); compute
        # from the ACTUAL latent grid so KV-cache token offsets are correct.
        pipe.frame_seq_length = frame_seqlen
        pipe.kv_cache_size = F_lat * frame_seqlen
        ar_cond = {"prompt_embeds": cond_dict["prompt_embeds"], "actions": actions,
                   "clip_fea": clip_fea, "y": y, "context_siglip": context_siglip,
                   "source_cond": source_cond}
        noise = torch.randn_like(clean_latent)
        output, *_ = pipe.inference_with_trajectory(noise, **ar_cond)
        if os.environ.get("AR_DUMP_LATENT"):
            _npb = int(getattr(model.generator, "num_frame_per_block", 3))
            for _f in range(output.shape[1]):
                _v = output[:, _f].float()
                _b = "  <-- chunk start" if _f % _npb == 0 else ""
                print(f"[lat] f{_f:2d} absmean={_v.abs().mean():.3f} "
                      f"std={_v.std():.3f} max={_v.max():.2f} min={_v.min():.2f}{_b}", flush=True)
        gen_px = model.vae.decode_to_pixel(output)
        return gen_px, frames

    # Flow matching sampling loop (bidirectional full-sequence sampler)
    scheduler = FlowMatchScheduler(shift=5.0, sigma_min=0.0, extra_one_step=True)
    scheduler.set_timesteps(num_steps, training=False)

    # Start from random noise at same shape as clean_latent
    latents = torch.randn_like(clean_latent)
    for t in scheduler.timesteps:
        t_ten = t.to(device=device, dtype=dtype).expand(B, F_lat)
        flow_pred_cond, _ = model.generator(
            noisy_image_or_video=latents,
            conditional_dict=cond_dict,
            timestep=t_ten,
            clip_fea=clip_fea,
            y=y,
            actions=actions,
            context_siglip=context_siglip,
            source_cond=source_cond,
        )
        if use_cfg:
            # NEW (default): text-only CFG — uncond branch keeps the same visual
            # conditioning (source_cond/SigLIP) as cond.  CFG amplifies only the
            # text-prompt direction.  Avoids amplifying mismatched source_cond on
            # cross-camera data (e.g. maniskill).
            #
            # LEGACY (--legacy_cfg): uncond branch nulls source_cond+SigLIP so CFG
            # amplifies all visual conditionings together at scale=guidance_scale.
            # Better for in-domain smplx human (visual conditioning is helpful and
            # gets sharpened by amplification); worse for cross-camera robotics.
            _ctx_siglip_uncond = None        if legacy_cfg else context_siglip
            _src_cond_uncond   = None        if legacy_cfg else source_cond
            flow_pred_uncond, _ = model.generator(
                noisy_image_or_video=latents,
                conditional_dict=uncond_dict,
                timestep=t_ten,
                clip_fea=clip_fea,
                y=y,
                actions=actions,
                context_siglip=_ctx_siglip_uncond,
                source_cond=_src_cond_uncond,
            )
            flow_pred = flow_pred_uncond + guidance_scale * (flow_pred_cond - flow_pred_uncond)
        else:
            flow_pred = flow_pred_cond
        # Euler step in flow matching: x_{t-1} = x_t - (sigma_{t} - sigma_{t-1}) * flow_pred
        sigma_idx = (scheduler.timesteps == t).nonzero(as_tuple=True)[0].item()
        cur_sigma = scheduler.sigmas[sigma_idx]
        nxt_sigma = scheduler.sigmas[sigma_idx + 1] if sigma_idx + 1 < len(scheduler.sigmas) else torch.zeros_like(cur_sigma)
        dt = nxt_sigma - cur_sigma
        latents = latents + dt.to(device=device, dtype=dtype) * flow_pred

    # Decode to pixels
    gen = model.vae.decode_to_pixel(latents)                                      # (B, F_vid, 3, H, W) in [-1,1]
    return gen, frames           # (B, F, 3, H, W) each — caller handles batch indexing


