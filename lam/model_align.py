"""τ-aligned Latent Action Model (SeqΔ-REPA).

Extends the baseline VAE LAM with a regression loss that aligns latent actions
to the temporal difference features of a frozen visual teacher
(V-JEPA 2 or VideoMAEv2).
"""
from os import makedirs, path
from typing import Callable, Dict, Iterable, List, Tuple, Union

import numpy as np
import piq
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from einops import rearrange
from lightning import LightningModule
from torch import Tensor
from torch.optim import AdamW, Optimizer

from lam.modules import LatentActionModel

OptimizerCallable = Callable[[Iterable], Optimizer]


class LAMAlign(LightningModule):
    def __init__(
        self,
        image_channels: int = 3,
        lam_model_dim: int = 512,
        lam_latent_dim: int = 32,
        lam_patch_size: int = 16,
        lam_enc_blocks: int = 8,
        lam_dec_blocks: int = 8,
        lam_num_heads: int = 8,
        lam_dropout: float = 0.0,
        lam_causal_temporal: bool = False,
        lam_single_head: bool = False,   # ABLATION (iii)
        trained_resolution: Union[Tuple[int, int], List[int]] = (256, 256),   # [H,W] LAM trains at; encode() resizes sources to this. (272,480) for high-reso.
        beta: float = 0.0002,
        align_weight: float = 0.01,
        teacher_type: str = "vjepa",
        vjepa_weights_path: str = "checkpoints/ref_encoders/vjepa2/vitg-384.pt",
        vjepa_img_size: int = 384,
        videomae_weights_path: str = "checkpoints/ref_encoders/VideoMAEv2-giant",
        videomae_img_size: int = 224,
        align_dim: int = 1408,
        log_interval: int = 1000,
        log_path: str = "log_imgs",
        optimizer: OptimizerCallable = AdamW,
    ):
        super().__init__()

        self.lam = LatentActionModel(
            in_dim=image_channels,
            model_dim=lam_model_dim,
            latent_dim=lam_latent_dim,
            patch_size=lam_patch_size,
            enc_blocks=lam_enc_blocks,
            dec_blocks=lam_dec_blocks,
            num_heads=lam_num_heads,
            dropout=lam_dropout,
            causal_temporal=lam_causal_temporal,
            trained_resolution=trained_resolution,
            single_head=lam_single_head,
        )

        self.align_dim = align_dim
        self.traj_head = nn.Sequential(
            nn.LayerNorm(lam_latent_dim),
            nn.Linear(lam_latent_dim, lam_latent_dim),
            nn.SiLU(inplace=True),
            nn.Linear(lam_latent_dim, lam_latent_dim),
            nn.SiLU(inplace=True),
            nn.Linear(lam_latent_dim, align_dim),
        )
        self.traj_head.apply(self._init_linear)

        # Teacher loads on CPU; Lightning's `.to(device)` will move it to the
        # rank-correct GPU. Don't pre-bind to "cuda" (= cuda:0 for all ranks).
        if teacher_type == "videomae":
            from lam.align_utils.videomae_aligner import VideoMAEv2Aligner
            self.teacher = VideoMAEv2Aligner(
                model_path=videomae_weights_path,
                img_size=videomae_img_size,
                device=None,
            )
        elif teacher_type == "vjepa":
            from lam.align_utils.vjepa_aligner import VJEPAAligner
            self.teacher = VJEPAAligner(
                vjepa_weights_path=vjepa_weights_path,
                img_size=vjepa_img_size,
                device=None,
            )
        else:
            raise ValueError(
                f"Unsupported teacher_type '{teacher_type}'. "
                "Supported: {'vjepa', 'videomae'}"
            )

        self.beta = beta
        self.align_weight = align_weight
        self.log_interval = log_interval
        self.log_path = log_path
        self.optimizer = optimizer
        self.save_hyperparameters()

    def _init_linear(self, module: nn.Module):
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def _make_traj_embed(self, z_rep: Tensor) -> Tensor:
        z_seq = z_rep.squeeze(2)
        z_pool = z_seq.mean(dim=1)
        z_emb = self.traj_head(z_pool)
        return z_emb

    def _align_loss(self, z_emb: Tensor, tau: Tensor) -> Tensor:
        device = z_emb.device
        tau = tau.to(device=device, dtype=torch.float32)
        assert tau.shape[-1] == self.align_dim, "D_teacher must match align_dim"

        z_emb = torch.nan_to_num(z_emb, nan=0.0, posinf=0.0, neginf=0.0)
        tau = torch.nan_to_num(tau, nan=0.0, posinf=0.0, neginf=0.0)

        student = F.normalize(z_emb.float(), dim=-1, eps=1e-6)
        teacher = F.normalize(tau, dim=-1, eps=1e-6)
        loss = 1.0 - (student * teacher).sum(dim=-1)

        return loss.mean()

    def on_before_batch_transfer(self, batch: Dict, dataloader_idx: int = 0) -> Dict:
        """numpy → torch tensor (keep uint8 for cheap CPU→GPU transfer)."""
        out = {}
        for k, v in batch.items():
            if isinstance(v, np.ndarray):
                out[k] = torch.from_numpy(v)
            else:
                out[k] = v
        return out

    def on_after_batch_transfer(self, batch: Dict, dataloader_idx: int = 0) -> Dict:
        """On GPU: uint8 → float [0,1]. Cheaper than doing /255 on CPU before transfer."""
        out = {}
        for k, v in batch.items():
            if isinstance(v, torch.Tensor) and v.dtype == torch.uint8:
                out[k] = v.float() / 255.0
            else:
                out[k] = v
        return out

    @staticmethod
    def _gpu_time_ms(start_evt, end_evt) -> float:
        end_evt.record()
        torch.cuda.synchronize()
        return start_evt.elapsed_time(end_evt)

    def _shared_compute(self, batch: Dict) -> Tuple[Dict, Tensor, dict]:
        # Fine-grained per-line GPU timing. Set LAM_PROFILE_FINE=1 to enable.
        # WARNING: each ckpt does torch.cuda.synchronize() — slows training but
        # gives ground-truth GPU times for every step.
        import os, time
        FINE = os.environ.get("LAM_PROFILE_FINE", "0") == "1"
        try:
            rank = self.trainer.global_rank
        except Exception:
            rank = 0
        def ck(label: str):
            if FINE and rank == 0:
                torch.cuda.synchronize()
                self._fine_t.append((label, time.time()))
        if FINE:
            self._fine_t = []
            ck("start")

        # GPU-side timing via cuda events (always-on, used by on_train_batch_end printer)
        e_lam_start = torch.cuda.Event(enable_timing=True)
        e_lam_end   = torch.cuda.Event(enable_timing=True)
        e_tau_start = torch.cuda.Event(enable_timing=True)
        e_tau_end   = torch.cuda.Event(enable_timing=True)
        e_loss_end  = torch.cuda.Event(enable_timing=True)

        e_lam_start.record()
        outputs = self.lam(batch)
        e_lam_end.record()
        ck("lam_forward")

        gt_future = batch["target_videos"][:, 1:]
        gt_safe = torch.nan_to_num(gt_future, nan=0.0, posinf=1.0, neginf=0.0)
        rc_safe = torch.nan_to_num(outputs["recon"], nan=0.0, posinf=1.0, neginf=0.0)
        ck("nan_to_num")

        gt_f32 = gt_safe.float()
        rc_f32 = rc_safe.float()
        mse = ((gt_f32 - rc_f32) ** 2).mean()
        ck("mse")

        z_mu = outputs["z_mu"].float()
        z_var = outputs["z_var"].float()
        kl = -0.5 * torch.sum(1 + z_var - z_mu**2 - z_var.exp(), dim=1).mean()
        ck("kl")

        z_emb = self._make_traj_embed(outputs["z_rep"])
        ck("traj_head")

        e_tau_start.record()
        with torch.no_grad():
            taus = self.teacher.compute_tau_batch(batch["target_videos"])
        e_tau_end.record()
        ck("vjepa_tau")

        align = self._align_loss(z_emb, taus)
        ck("align_loss")

        total = mse + self.beta * kl + self.align_weight * align
        e_loss_end.record()
        ck("total_loss")

        gt = torch.nan_to_num(gt_future, nan=0.0, posinf=1.0, neginf=0.0).clamp(0, 1)
        rc = torch.nan_to_num(outputs["recon"], nan=0.0, posinf=1.0, neginf=0.0).clamp(0, 1)
        gt = rearrange(gt, "b t h w c -> (b t) c h w").float()
        rc = rearrange(rc, "b t h w c -> (b t) c h w").float()
        psnr = piq.psnr(gt, rc, data_range=1.0).mean()
        ssim = piq.ssim(gt, rc, data_range=1.0).mean()
        ck("psnr_ssim")
        if FINE and rank == 0 and self._fine_t:
            t0 = self._fine_t[0][1]
            parts = []
            prev_t = t0
            for label, t in self._fine_t[1:]:
                parts.append(f"{label}={(t - prev_t) * 1000:5.0f}")
                prev_t = t
            print(f"[fine step={getattr(self, 'global_step', '?')}] " + "  ".join(parts), flush=True)

        logs = {
            "mse_loss": mse,
            "kl_loss": kl,
            "align_loss": align,
            "psnr": psnr,
            "ssim": ssim,
        }
        # Stash events on self for training_step's printer (no extra sync here).
        self._last_events = (e_lam_start, e_lam_end, e_tau_start, e_tau_end, e_loss_end)
        return outputs, total, logs

    def on_train_batch_start(self, batch, batch_idx):
        # Wall clock for "between batches" → catches dataloader fetch + transfer + DDP idle.
        import time
        if hasattr(self, "_last_step_end_t"):
            self._gap_ms = (time.time() - self._last_step_end_t) * 1000.0
        else:
            self._gap_ms = 0.0
        self._step_t0 = time.time()
        # Backward+optim timing via cuda events spanning training_step → optimizer.step
        self._e_full_start = torch.cuda.Event(enable_timing=True)
        self._e_full_end = torch.cuda.Event(enable_timing=True)
        self._e_full_start.record()

    def training_step(self, batch: Dict, batch_idx: int) -> Tensor:
        outputs, loss, logs = self._shared_compute(batch)
        self.log_dict(
            {"train_loss": loss, **{f"train/{k}": v for k, v in logs.items()}},
            prog_bar=True,
            logger=True,
            on_step=True,
            on_epoch=True,
            sync_dist=True,
        )
        if batch_idx % self.log_interval == 0:
            self._log_images(batch, outputs, split="train")
        return loss

    def on_train_batch_end(self, outputs, batch, batch_idx):
        import time
        # Read cuda events from _shared_compute + the full-step span recorded in
        # on_train_batch_start. One sync per batch (mandatory for elapsed_time).
        e_lam_s, e_lam_e, e_tau_s, e_tau_e, _e_loss_e = self._last_events
        self._e_full_end.record()
        torch.cuda.synchronize()
        t_lam_ms  = e_lam_s.elapsed_time(e_lam_e)                       # LAM encoder + decoder forward
        t_tau_ms  = e_tau_s.elapsed_time(e_tau_e)                       # V-JEPA forward (frozen teacher)
        t_full_ms = self._e_full_start.elapsed_time(self._e_full_end)   # entire training step (fwd + bwd + optim + DDP)
        t_other_ms = max(0.0, t_full_ms - t_lam_ms - t_tau_ms)          # KL + align loss + backward + optimizer + all-reduce

        # 4 columns, mutually exclusive, sum ≈ total wall clock per step:
        #   gap   = between-batch wait (data fetch + DDP idle, on CPU)
        #   lam   = LAM forward GPU
        #   tau   = V-JEPA τ GPU
        #   other = loss compute + backward + optimizer + DDP all-reduce
        # The biggest column → that's your bottleneck.
        N = 5
        if batch_idx % N == 0 and self.trainer.is_global_zero:
            print(
                f"[step {self.global_step:5d}] "
                f"gap={self._gap_ms:6.0f}  "
                f"lam={t_lam_ms:6.0f}  "
                f"tau={t_tau_ms:6.0f}  "
                f"other={t_other_ms:6.0f}  "
                f"TOTAL={t_full_ms + self._gap_ms:6.0f}ms",
                flush=True,
            )
        self._last_step_end_t = time.time()

    @torch.no_grad()
    def validation_step(self, batch: Dict, batch_idx: int, dataloader_idx: int = 0) -> Tensor:
        outputs, loss, logs = self._shared_compute(batch)
        # Per-source stash; aggregate val_loss is logged once in on_validation_epoch_end
        # (Lightning errors on duplicate self.log("val_loss") across multiple dataloaders).
        try:
            src_name = self.trainer.datamodule.val_source_names[dataloader_idx]
        except Exception:
            src_name = f"idx{dataloader_idx}"
        if not hasattr(self, "_val_acc"):
            self._val_acc = {}
        self._val_acc.setdefault(src_name, []).append({
            "loss": float(loss.detach()),
            "mse":  float(logs["mse_loss"].detach()),
            "psnr": float(logs["psnr"].detach()),
        })
        if batch_idx == 0:
            self._log_images(batch, outputs, split="val", tag=src_name)
        return loss

    def on_validation_epoch_end(self) -> None:
        if not hasattr(self, "_val_acc") or not self._val_acc:
            return
        # Compute aggregate val_loss across all sources, all batches (rank-local).
        all_losses = [x["loss"] for items in self._val_acc.values() for x in items]
        if all_losses:
            agg = sum(all_losses) / len(all_losses)
            # sync_dist averages across ranks for ckpt monitor / early-stop.
            self.log("val_loss", torch.tensor(agg, device=self.device),
                     on_step=False, on_epoch=True, prog_bar=True, sync_dist=True)
        if self.trainer.is_global_zero:
            order = getattr(self.trainer.datamodule, "val_source_names", list(self._val_acc.keys()))
            parts = []
            for name in order:
                items = self._val_acc.get(name)
                if not items:
                    continue
                n = len(items)
                avg = lambda k: sum(x[k] for x in items) / n
                parts.append(f"{name}: L={avg('loss'):.3f} mse={avg('mse'):.4f} psnr={avg('psnr'):.2f}")
            print(f"[val ep{self.current_epoch} step{self.global_step}] " + " | ".join(parts), flush=True)
        self._val_acc = {}

    @torch.no_grad()
    def test_step(self, batch: Dict, batch_idx: int) -> Tensor:
        outputs, loss, logs = self._shared_compute(batch)
        self.log_dict(
            {"test_loss": loss, **{f"test/{k}": v for k, v in logs.items()}},
            prog_bar=True,
            logger=True,
            on_step=True,
            on_epoch=True,
            sync_dist=True,
        )
        self._log_images(batch, outputs, split="test")
        return loss

    def _log_images(self, batch: Dict, outputs: Dict, split: str, tag: str = "") -> None:
        """Save side-by-side viz [source | target | recon] as H.264 mp4 + still PNG.

        Each frame is 3 panels concatenated horizontally:
          left    = source[t]   (encoder input)
          middle  = target[t]   (decoder ground truth)
          right   = recon[t]    (decoder output; recon[0] is gt[0] for alignment)

        Two outputs share a basename:
          {split}{tag}_step{N}.mp4  — H.264 (libx264 / yuv420p) — VSCode/browsers OK
          {split}{tag}_step{N}.png  — vertical stack of all T frames (always works)

        PNG is the safety net if the mp4 encoder ever breaks (codec, ffmpeg, etc.).
        """
        import imageio.v2 as imageio  # bundled ffmpeg via imageio_ffmpeg

        src_seq = torch.nan_to_num(batch["source_videos"][0], nan=0.0, posinf=1.0, neginf=0.0).clamp(0, 1).cpu()
        gt_seq  = torch.nan_to_num(batch["target_videos"][0], nan=0.0, posinf=1.0, neginf=0.0).clamp(0, 1).cpu()
        rc_seq  = torch.nan_to_num(outputs["recon"][0],        nan=0.0, posinf=1.0, neginf=0.0).clamp(0, 1).cpu()
        # recon is T-1 frames (predicts t+1 from t); prepend gt[0] so all panels share T frames.
        rc_seq = torch.cat([gt_seq[:1], rc_seq], dim=0)
        # (T, H, 3W, 3) by horizontal concat of (T, H, W, 3) panels
        combined = torch.cat([src_seq, gt_seq, rc_seq], dim=2)
        combined = (combined * 255).byte().numpy()                 # (T, H, 3W, 3) uint8 RGB

        suffix = f"_{tag}" if tag else ""
        # Tag viz filename with the dual-head mask of batch[0] so we can tell
        # (1,0) cam-only vs (1,1) joint vs (0,1) dyn-only at a glance.
        mc_tag = ""
        try:
            mc = int(batch["mask_cam"][0].item())
            md = int(batch["mask_dyn"][0].item())
            mc_tag = f"_m{mc}{md}"
        except Exception:
            pass
        base = path.join(self.hparams.log_path, f"{split}{suffix}{mc_tag}_step{self.global_step:06}")
        makedirs(path.dirname(base), exist_ok=True)

        # --- PNG fallback: vertical stack of all T frames → (T*H, 3W, 3) ---
        # Always writes; doesn't depend on ffmpeg / codec availability.
        png_path = base + ".png"
        try:
            png_grid = combined.reshape(-1, combined.shape[2], 3)  # (T*H, 3W, 3)
            imageio.imwrite(png_path, png_grid)
        except Exception as e:
            print(f"[viz] PNG write failed for {png_path}: {e!r}")

        # --- MP4: H.264 yuv420p, pad to even dims, verify on close ---
        T_, H, W3, _ = combined.shape
        if H % 2 or W3 % 2:
            ph, pw = H % 2, W3 % 2
            combined = np.pad(combined, ((0, 0), (0, ph), (0, pw), (0, 0)))
        mp4_path = base + ".mp4"
        try:
            imageio.mimsave(
                mp4_path, list(combined), fps=8, codec="libx264",
                pixelformat="yuv420p", macro_block_size=1,
                ffmpeg_params=["-crf", "23", "-preset", "veryfast"],
            )
            # ffmpeg finalizes mp4 (writes the moov atom) asynchronously after mimsave
            # returns. Poll the size briefly before flagging failure to avoid false
            # positives. Real codec/encoder failure leaves a 0-byte file indefinitely.
            import time as _t
            for _ in range(10):
                if path.isfile(mp4_path) and path.getsize(mp4_path) >= 1024:
                    break
                _t.sleep(0.1)
            else:
                size = path.getsize(mp4_path) if path.isfile(mp4_path) else 0
                raise RuntimeError(f"mp4 stayed at {size}B for 1s (encoder likely failed)")
        except Exception as e:
            print(f"[viz] mp4 write failed for {mp4_path}: {e!r}  (PNG fallback at {png_path})")

    def configure_optimizers(self) -> Optimizer:
        return self.optimizer(self.parameters())

    def on_save_checkpoint(self, checkpoint: Dict) -> None:
        """Strip frozen V-JEPA teacher (~1B params, ~9 GB) from saved state_dict.
        Teacher is always re-initialized from its own weights file at load time."""
        sd = checkpoint.get("state_dict", {})
        for k in list(sd.keys()):
            if k.startswith("teacher."):
                del sd[k]

    def setup(self, stage: str) -> None:
        """Cross-run weights-only warm-start (separate from Lightning's
        --ckpt_path which is full-state resume).  Triggered by env var
        LAM_WARMSTART pointing to a ckpt path.

        Behavior:
          - Loads ckpt, runs on_load_checkpoint shim (legacy 1-slot → dual-head
            symmetric copy + traj_head/teacher seeding), then strict load.
          - Does NOT restore optimizer / LR scheduler / epoch counter.
          - Runs *before* configure_optimizers, so optimizer starts fresh.

        Use this for: AdaWorld → v4, or any cross-run init where the source
        ckpt has no optimizer state or comes from a different training run.
        Use --ckpt_path / RESUME for: continuing the same training run.
        """
        if stage != "fit":
            return
        import os, torch as _torch
        warmstart = os.environ.get("LAM_WARMSTART", "").strip()
        if not warmstart:
            return
        if not os.path.exists(warmstart):
            raise FileNotFoundError(f"LAM_WARMSTART path does not exist: {warmstart}")
        print(f"[warmstart] loading weights from {warmstart}", flush=True)
        ckpt = _torch.load(warmstart, map_location="cpu", weights_only=False)
        # Apply the same migration shim used for --ckpt_path
        self.on_load_checkpoint(ckpt)
        sd = ckpt.get("state_dict", ckpt)
        msg = self.load_state_dict(sd, strict=True)
        print(f"[warmstart] strict load OK: missing={len(msg.missing_keys)} "
              f"unexpected={len(msg.unexpected_keys)}", flush=True)

    def on_load_checkpoint(self, checkpoint: Dict) -> None:
        """Insert current teacher weights and migrate older LAM layouts so
        Lightning's strict=True load succeeds.

        Three source layouts are supported:

          (1) legacy 1-slot (AdaWorld / v3): has `lam.fc.{w,b}` and
              `lam.action_prompt: (1,1,1,D)`. Duplicate fc into all three
              heads, prompt into all three slots → step-0 symmetry means every
              mask category outputs `legacy_z` exactly (h_cam ≈ h_dyn ≈ h_full
              by 3-way symmetry, fc_cam = fc_dyn = fc_full = legacy_fc).

          (2) v4 2-slot dual-head: has `lam.fc_cam/fc_dyn.*` and
              `lam.action_prompt: (1,1,2,D)`. Preserve fc_cam/fc_dyn as
              specialists; seed `fc_full` and slot 2 as a **copy of cam**
              (slot 0 / fc_cam). At v4-trained point the (1,1) head doesn't
              exist yet — picking a clean specialist as the init (rather
              than avg, which is a smeared mixture) lets fc_full diverge
              under (1,1) gradient with a well-conditioned starting point.

          (3) v5 3-slot (this layout): no migration needed; strict load works.
        """
        sd = checkpoint.get("state_dict", {})
        own = self.state_dict()

        has_v5_fc = "lam.fc_full.weight" in own
        has_v4_fc_in_ckpt = "lam.fc_cam.weight" in sd and "lam.fc_dyn.weight" in sd
        has_v4_fc_full_in_ckpt = "lam.fc_full.weight" in sd
        has_legacy_fc_in_ckpt = "lam.fc.weight" in sd

        # ─── Case (1): legacy 1-slot → triplicate fc into cam/dyn/full ──────
        if has_legacy_fc_in_ckpt and has_v5_fc:
            old_fc_w = sd.pop("lam.fc.weight")
            old_fc_b = sd.pop("lam.fc.bias", None)
            for prefix in ("lam.fc_cam", "lam.fc_dyn", "lam.fc_full"):
                sd[f"{prefix}.weight"] = old_fc_w.clone()
                if old_fc_b is not None:
                    sd[f"{prefix}.bias"] = old_fc_b.clone()
            print("[ckpt-migrate] legacy lam.fc.{w,b} → lam.fc_cam.* + "
                  "lam.fc_dyn.* + lam.fc_full.* (3-way symmetric init)",
                  flush=True)

        # ─── Case (2): v4 2-slot → seed fc_full from a COPY of fc_cam ───────
        elif has_v4_fc_in_ckpt and has_v5_fc and not has_v4_fc_full_in_ckpt:
            sd["lam.fc_full.weight"] = sd["lam.fc_cam.weight"].clone()
            if "lam.fc_cam.bias" in sd:
                sd["lam.fc_full.bias"] = sd["lam.fc_cam.bias"].clone()
            print("[ckpt-migrate] v4 dual-head → seeded lam.fc_full.* = "
                  "copy(fc_cam) (full head starts as cam specialist; (1,1) "
                  "gradient will diverge it)", flush=True)

        # ─── action_prompt: migrate 1-slot or 2-slot → 3-slot ────────────────
        ap_old = sd.get("lam.action_prompt", None)
        ap_new = own.get("lam.action_prompt", None)
        if ap_old is not None and ap_new is not None and ap_old.shape != ap_new.shape:
            same_outer = (ap_old.shape[:2] == ap_new.shape[:2]
                          and ap_old.shape[3] == ap_new.shape[3]
                          and ap_new.shape[2] == 3)
            if same_outer and ap_old.shape[2] == 1:
                # Legacy: triplicate the single slot
                merged = ap_new.clone()
                merged[..., 0:1, :] = ap_old
                merged[..., 1:2, :] = ap_old
                merged[..., 2:3, :] = ap_old
                sd["lam.action_prompt"] = merged
                print(f"[ckpt-migrate] action_prompt {tuple(ap_old.shape)} → "
                      f"{tuple(merged.shape)}: all 3 slots = legacy prompt",
                      flush=True)
            elif same_outer and ap_old.shape[2] == 2:
                # v4 dual-head: keep slots 0,1; slot 2 = COPY of slot 0 (cam)
                merged = ap_new.clone()
                merged[..., 0:1, :] = ap_old[..., 0:1, :]
                merged[..., 1:2, :] = ap_old[..., 1:2, :]
                merged[..., 2:3, :] = ap_old[..., 0:1, :]
                sd["lam.action_prompt"] = merged
                print(f"[ckpt-migrate] action_prompt {tuple(ap_old.shape)} → "
                      f"{tuple(merged.shape)}: slot2 = copy(slot0 / cam)",
                      flush=True)
            else:
                print(f"[ckpt-migrate] WARN: action_prompt shape mismatch "
                      f"old={tuple(ap_old.shape)} new={tuple(ap_new.shape)} — leaving as-is",
                      flush=True)

        # ─── Re-insert teacher (always; stripped on save) ────────────────────
        # Also seed traj_head from the freshly-initialized module — AdaWorld
        # ckpts don't have it (different training paradigm, no V-JEPA align),
        # so strict-load would fail with Missing key(s) "traj_head.*".
        seeded_traj = 0
        for k, v in own.items():
            if k.startswith("teacher.") and k not in sd:
                sd[k] = v
            elif k.startswith("traj_head.") and k not in sd:
                sd[k] = v.clone()
                seeded_traj += 1
        if seeded_traj:
            print(f"[ckpt-migrate] seeded {seeded_traj} traj_head.* keys from random init "
                  "(legacy ckpt has no V-JEPA align head)", flush=True)
