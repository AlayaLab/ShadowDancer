"""ShadowDancer Bidirectional 480x720 Inference CLI.

Transfer frame-level actions from a source video onto a target first-frame image
or target video.

Examples:
  # Run all 4 bundled multi-embodiment examples (human, first-person, third-person, robotics):
  python infer.py \
      --config configs/shadowdancer_480x720.yaml \
      --ckpt checkpoints/shadowdancer_480x720.pt \
      --pairs_file examples/pairs.txt \
      --output_dir outputs/examples

  # Single pair (target can be an image .png/.jpg or a video .mp4):
  python infer.py \
      --config configs/shadowdancer_480x720.yaml \
      --ckpt checkpoints/shadowdancer_480x720.pt \
      --source_video examples/robotics/source.mp4 \
      --target examples/robotics/target_first_frame.png \
      --mask_cam 0 --mask_dyn 1 \
      --output outputs/robotics.mp4
"""
import argparse
import os

import cv2 as cv
import decord
import numpy as np
import torch
from einops import rearrange
from omegaconf import OmegaConf

from model.action_diffusion import BidirectionalActionDiffusion
from utils.infer_utils import run_inference, save_h264, save_panels, tensor_to_uint8
from utils.toreba_dataset import (
    _inflate_clip_random_dup,
    batch_to_device_float,
    numpy_collate,
)


IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".webp")


def _parse_resolution(resolution):
    if isinstance(resolution, int):
        return int(resolution), int(resolution)
    return int(resolution[0]), int(resolution[1])


def _center_crop_and_resize(frames, Ht, Wt):
    """Center-crop (F, H, W, 3) uint8 to target aspect ratio and resize to (Ht, Wt)."""
    h, w = frames.shape[1:3]
    tgt_ar, src_ar = Wt / Ht, w / h
    if src_ar > tgt_ar:
        cw = int(round(h * tgt_ar))
        left = (w - cw) // 2
        frames = frames[:, :, left:left + cw]
    elif src_ar < tgt_ar:
        ch = int(round(w / tgt_ar))
        top = (h - ch) // 2
        frames = frames[:, top:top + ch, :]
    if frames.shape[1] != Ht or frames.shape[2] != Wt:
        out = np.empty((len(frames), Ht, Wt, 3), dtype=np.uint8)
        for i in range(len(frames)):
            out[i] = cv.resize(frames[i], (Wt, Ht), interpolation=cv.INTER_AREA)
        frames = out
    return frames


def load_video_clip(video_path, num_frames, resolution, frame_skip=2, min_real_frames=16):
    """Load `num_frames` frames from an mp4 as (F, 3, H, W) uint8."""
    vr = decord.VideoReader(video_path, num_threads=1)
    n = len(vr)
    if n < min_real_frames:
        raise RuntimeError(f"{video_path}: too short ({n} < {min_real_frames} frames)")
    if n >= num_frames * frame_skip:
        skip = frame_skip
        span = num_frames * skip
        start = max(0, (n - span) // 2)
        indices = [start + i * skip for i in range(num_frames)]
        frames = vr.get_batch(indices).asnumpy()
    elif n >= num_frames:
        skip = 1
        start = max(0, (n - num_frames) // 2)
        indices = [start + i for i in range(num_frames)]
        frames = vr.get_batch(indices).asnumpy()
    else:
        skip = 1
        start = 0
        frames_all = vr.get_batch(list(range(n))).asnumpy()
        frames = _inflate_clip_random_dup(frames_all, num_frames)
    Ht, Wt = _parse_resolution(resolution)
    frames = _center_crop_and_resize(frames, Ht, Wt)
    print(f"[ShadowDancer] video {video_path}: total={n} frames, stride={skip}, start={start}", flush=True)
    return rearrange(frames, "f h w c -> f c h w")


def load_image_clip(image_path, num_frames, resolution):
    """Load a single target first-frame image and repeat to (F, 3, H, W) uint8."""
    im = cv.imread(image_path, cv.IMREAD_COLOR)
    if im is None:
        raise FileNotFoundError(f"Failed to load target image: {image_path}")
    im = cv.cvtColor(im, cv.COLOR_BGR2RGB)
    Ht, Wt = _parse_resolution(resolution)
    arr = _center_crop_and_resize(im[None], Ht, Wt)
    arr = np.tile(arr, (num_frames, 1, 1, 1))
    print(f"[ShadowDancer] image target {image_path} -> ({num_frames}, {Ht}, {Wt})", flush=True)
    return rearrange(arr, "f h w c -> f c h w")


def build_pair_item(source_path, target_path, num_frames, resolution, prompt,
                    frame_skip=2, mask_cam=None, mask_dyn=None):
    is_image = target_path.lower().endswith(IMAGE_EXTS)
    if is_image:
        tgt = load_image_clip(target_path, num_frames, resolution)
    else:
        tgt = load_video_clip(target_path, num_frames, resolution, frame_skip=frame_skip)

    if source_path is not None and os.path.abspath(source_path) != os.path.abspath(target_path):
        src = load_video_clip(source_path, num_frames, resolution, frame_skip=frame_skip)
        is_distinct = True
    else:
        src = tgt.copy()
        source_path = target_path
        is_distinct = False

    item = {
        "frames": tgt,
        "source_video": src,
        "first_frame": tgt[0].copy(),
        "prompts": prompt,
        "target_path": target_path,
        "source_path": source_path,
        "is_distinct": is_distinct,
    }
    if mask_cam is not None:
        item["mask_cam"] = np.asarray(float(mask_cam), dtype=np.float32)
    if mask_dyn is not None:
        item["mask_dyn"] = np.asarray(float(mask_dyn), dtype=np.float32)
    return item, is_image


def main():
    ap = argparse.ArgumentParser(description="ShadowDancer Bidirectional 480x720 Inference")
    ap.add_argument("--config", default="configs/shadowdancer_480x720.yaml")
    ap.add_argument("--ckpt", required=True, help="Path to shadowdancer_480x720.pt")
    ap.add_argument("--lam_ckpt", default=None, help="Override lam_ckpt from config")
    ap.add_argument("--source_video", default=None, help="Source action video (.mp4)")
    ap.add_argument("--target", default=None, help="Target first-frame image (.png/.jpg) or target video (.mp4)")
    ap.add_argument("--output", default="outputs/result.mp4", help="Output mp4 path for single-pair mode")
    ap.add_argument("--pairs_file", default=None, help="Batch pairs file: src | tgt | name [| mask_cam | mask_dyn]")
    ap.add_argument("--output_dir", default="outputs", help="Output dir for batch mode")
    ap.add_argument("--prompt", default=None, help="Override text prompt")
    ap.add_argument("--num_steps", type=int, default=30)
    ap.add_argument("--guidance_scale", type=float, default=5.0)
    ap.add_argument("--fps", type=int, default=15)
    ap.add_argument("--frame_skip", type=int, default=2, help="Temporal stride when sampling long source/target videos")
    ap.add_argument("--mask_cam", type=float, default=None, help="Camera motion mask (0=static camera, 1=camera motion)")
    ap.add_argument("--mask_dyn", type=float, default=None, help="Dynamics motion mask (0=static scene, 1=object/agent motion)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no_panel", action="store_true", help="Save only the generated video (no side-by-side comparison)")
    ap.add_argument("--use_ema", action="store_true", help="Use generator_ema weights if present in checkpoint")
    args = ap.parse_args()

    if not args.pairs_file and not (args.source_video and args.target):
        ap.error("Provide either (--source_video and --target) or --pairs_file.")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    config = OmegaConf.load(args.config)
    config.no_save = True
    config.no_visualize = True
    config.disable_wandb = True
    if args.lam_ckpt is not None:
        config.lam_ckpt = args.lam_ckpt
    config.video_num_training_frames = 81  # Released 480x720 model is trained for 81 frames (21 latent frames)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if config.mixed_precision else torch.float32

    print("[ShadowDancer] Building BidirectionalActionDiffusion (VAE + T5 + CLIP + SigLIP + LAM + DiT) ...", flush=True)
    model = BidirectionalActionDiffusion(config, device=device)
    model.text_encoder = model.text_encoder.to(device=device, dtype=dtype)
    model.text_encoder.requires_grad_(False)
    model.vae = model.vae.to(device=device, dtype=dtype)
    model.lam = model.lam.to(device=device, dtype=torch.float32)
    if getattr(model, "clip", None) is not None:
        model.clip.model = model.clip.model.to(device=device, dtype=dtype)
    if getattr(model, "siglip_enc", None) is not None:
        model.siglip_enc = model.siglip_enc.to(device=device, dtype=dtype)
    if getattr(model, "siglip_proj", None) is not None:
        model.siglip_proj = model.siglip_proj.to(device=device, dtype=torch.float32)
    model.generator = model.generator.to(device=device, dtype=dtype)
    model.generator.requires_grad_(False)

    print(f"[ShadowDancer] Loading checkpoint: {args.ckpt}", flush=True)
    sd = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    if isinstance(sd, dict):
        if args.use_ema and "generator_ema" in sd:
            sd = sd["generator_ema"]
        elif "generator" in sd:
            sd = sd["generator"]
        elif "model" in sd:
            sd = sd["model"]
    msg = model.generator.load_state_dict(sd, strict=False)
    print(f"[ShadowDancer] Loaded generator: missing={len(msg.missing_keys)} unexpected={len(msg.unexpected_keys)}", flush=True)
    del sd

    prompt_default = args.prompt or getattr(config, "prompt", "a video of a scene with dynamic motion")

    jobs = []
    if args.pairs_file:
        os.makedirs(args.output_dir, exist_ok=True)
        with open(args.pairs_file) as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                parts = [p.strip() for p in line.split("|")]
                if len(parts) < 3:
                    print(f"[ShadowDancer] Skipping malformed line: {line}", flush=True)
                    continue
                mc = float(parts[3]) if len(parts) > 3 and parts[3] != "" else args.mask_cam
                md = float(parts[4]) if len(parts) > 4 and parts[4] != "" else args.mask_dyn
                jobs.append((parts[0], parts[1], os.path.join(args.output_dir, f"{parts[2]}.mp4"), mc, md))
    else:
        os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
        jobs.append((args.source_video, args.target, args.output, args.mask_cam, args.mask_dyn))

    for idx, (src, tgt, out_path, mc, md) in enumerate(jobs, 1):
        item, is_image = build_pair_item(
            src, tgt,
            num_frames=config.video_num_training_frames,
            resolution=config.resolution,
            prompt=prompt_default,
            frame_skip=args.frame_skip,
            mask_cam=mc,
            mask_dyn=md,
        )
        batch = batch_to_device_float(numpy_collate([item]), device, dtype=dtype)
        gen_frames, gt_frames = run_inference(
            model, batch, dtype,
            num_steps=args.num_steps,
            guidance_scale=args.guidance_scale,
            negative_prompt=getattr(config, "negative_prompt", "blurry, static, poor quality"),
        )
        g_u8 = tensor_to_uint8(gen_frames[0].cpu())
        if args.no_panel:
            save_h264(g_u8, out_path, fps=args.fps)
            mode_str = "gen-only"
        else:
            src_v = batch["source_video"][0].clamp(0, 1).permute(0, 2, 3, 1).float().cpu().numpy()
            s_u8 = [(fr * 255).clip(0, 255).astype(np.uint8) for fr in src_v]
            is_paired = (not is_image) and (os.path.dirname(os.path.abspath(src)) == os.path.dirname(os.path.abspath(tgt)))
            if is_paired:
                t_u8 = tensor_to_uint8(gt_frames[0].cpu())
                save_panels(out_path, s_u8, t_u8, g_u8, fps=args.fps)
                mode_str = "3-panel src|gt|gen"
            else:
                save_panels(out_path, s_u8, g_u8, fps=args.fps)
                mode_str = "2-panel src|gen"
        print(f"[ShadowDancer] ({idx}/{len(jobs)}) Saved {out_path} ({mode_str})", flush=True)


if __name__ == "__main__":
    main()
