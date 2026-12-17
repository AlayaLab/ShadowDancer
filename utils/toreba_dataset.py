"""Toreba paired dataset for ToreWan (bidirectional I2V + action training).

Per-item output (raw tensors; encoding done in trainer to amortize cost on GPU):
    frames         (F_vid, 3, H, W) float in [-1, 1]  — target video for VAE encode + diffusion target
    source_video   (F_vid, 3, H, W) float in [0, 1]   — source video for LAM per-pair action extraction
                                                       (same length as target; LAM outputs F_vid-1 pair-wise actions)
    first_frame    (3, H, W)        float in [-1, 1]  — target[0] for CLIP + VAE (I2V conditioning)
    prompt         str                                — text prompt (empty or generic for ManiSkill)

F_vid = video_num_training_frames (e.g. 97 → 25 latent frames with r=4).
"""
import os
from os import path, listdir
from random import choice, choices, randint, random, sample
from typing import Dict, List, Optional

import cv2 as cv
import numpy as np
import torch
from einops import rearrange
from torch.utils.data import Dataset

from lam.toreba_dataset import MultiSourceLAMDataset, load_video_slice, load_frames_slice


def _slice_any(pth, num_frames, start, skip, resolution, total_frames=None, head_skip=0,
               crop_right_frac=0.0):
    """Load a clip slice, auto-picking the reader: a DIRECTORY of image frames
    (MHW jpg / DL3DV png) → load_frames_slice; an .mp4 FILE → load_video_slice.
    Both share the same (num_frames, H, W, 3) uint8 contract + signature, so
    paired_uniform with clips_are_frames works transparently.
    crop_right_frac (drop right strip, e.g. baked-in UI) applies to the frame-dir
    path only; mp4 sources leave it 0."""
    if os.path.isdir(pth):
        return load_frames_slice(pth, num_frames, start, skip, resolution,
                                 total_frames=total_frames, head_skip=head_skip,
                                 crop_right_frac=crop_right_frac)
    return load_video_slice(pth, num_frames, start, skip, resolution,
                            total_frames=total_frames, head_skip=head_skip)


def cycle(dataloader):
    while True:
        for batch in dataloader:
            yield batch


def numpy_collate(batch):
    """Stack numpy arrays (bypasses torch's /dev/shm sharing for multi-worker)."""
    out = {}
    for k in batch[0]:
        v0 = batch[0][k]
        if isinstance(v0, np.ndarray):
            out[k] = np.stack([b[k] for b in batch], axis=0)
        else:
            out[k] = [b[k] for b in batch]       # e.g. prompts list
    return out


def batch_to_device_float(batch, device, dtype=torch.bfloat16, normalize_keys=("frames", "first_frame"),
                          zero_one_keys=("source_video",)):
    """Convert numpy-uint8 batch to tensor on device: frames/first → [-1,1], source_video → [0,1]."""
    out = {}
    for k, v in batch.items():
        if isinstance(v, np.ndarray):
            t = torch.from_numpy(v).to(device=device, dtype=dtype)
            if k in normalize_keys:
                t = t / 255.0 * 2.0 - 1.0
            elif k in zero_one_keys:
                t = t / 255.0
            out[k] = t
        else:
            out[k] = v
    return out


def _load_strided(video_path: str, start: int, n: int, stride: int,
                  total_hint: Optional[int], resolution) -> np.ndarray:
    """Return (n, H, W, 3) uint8 frames at indices start + k*stride.

    resolution:
      int     -> center-SQUARE-crop then resize to (res, res)   (legacy, unchanged).
      [H, W]  -> center-crop to the target H:W aspect (no squish) then resize to
                 (W, H). For SkyReels 540P native pass [544, 960]. Sources at any
                 aspect are aspect-cropped to H:W first, so e.g. 960×544 data is
                 used in full while square-ish sources crop to the wide frame.
    """
    if isinstance(resolution, int):
        out_h = out_w = resolution
        rect = False
    else:
        out_h, out_w = int(resolution[0]), int(resolution[1])   # [H, W]
        rect = (out_h != out_w)
    cap = cv.VideoCapture(video_path)
    total = total_hint if total_hint and total_hint > 0 else int(cap.get(cv.CAP_PROP_FRAME_COUNT))
    frames, last = [], None
    for k in range(n):
        idx = start + k * stride
        if idx >= total:
            frames.append(last if last is not None else np.zeros((out_h, out_w, 3), dtype=np.uint8))
            continue
        cap.set(cv.CAP_PROP_POS_FRAMES, idx)
        ret, f = cap.read()
        if not ret:
            frames.append(last if last is not None else np.zeros((out_h, out_w, 3), dtype=np.uint8))
            continue
        f = cv.cvtColor(f, cv.COLOR_BGR2RGB)
        h, w = f.shape[:2]
        if rect:
            target_ar = out_w / out_h
            if w / h > target_ar:                      # too wide → crop width
                cw = int(round(h * target_ar)); x0 = (w - cw) // 2
                f = f[:, x0:x0 + cw]
            else:                                      # too tall → crop height
                ch = int(round(w / target_ar)); y0 = (h - ch) // 2
                f = f[y0:y0 + ch, :]
        else:
            side = min(h, w)
            f = f[(h - side) // 2:(h - side) // 2 + side,
                  (w - side) // 2:(w - side) // 2 + side]
        if f.shape[0] != out_h or f.shape[1] != out_w:
            f = cv.resize(f, (out_w, out_h), interpolation=cv.INTER_AREA)
        frames.append(f)
        last = f
    cap.release()
    return np.stack(frames)


class TorebaWanDataset(Dataset):
    """AdaWorld-style random sampler over Toreba paired sequences."""

    def __init__(
            self,
            data_root: str,
            num_frames: int = 97,            # target video length in original frames
            resolution: int = 256,
            samples_per_epoch: int = 100_000,
            frame_skip=4,                    # int or list[int] — per-sample random choice
            prompt: str = "a robot arm manipulating objects on a table",
            sequences_whitelist: Optional[List[str]] = None,  # e.g. ["seq_0001_demo_StackCube"]
            sequences_blacklist: Optional[List[str]] = None,  # hold-out set for val (exclude from train)
            source_eq_target_only: bool = False,              # if True: source == target, both drawn from _target scenes only
    ):
        super().__init__()
        self.data_root = data_root
        self.num_frames = num_frames
        self.resolution = resolution
        self.samples_per_epoch = samples_per_epoch
        self.frame_skips = [frame_skip] if isinstance(frame_skip, int) else list(frame_skip)
        self.prompt = prompt
        self.sequences_whitelist = set(sequences_whitelist) if sequences_whitelist else None
        self.sequences_blacklist = set(sequences_blacklist) if sequences_blacklist else None
        self.source_eq_target_only = bool(source_eq_target_only)

        self._frame_count: Dict[str, int] = {}
        self.sequences: List[Dict] = []
        for d in sorted(listdir(data_root)):
            seq_dir = path.join(data_root, d)
            if not path.isdir(seq_dir) or not d.startswith("seq_"):
                continue
            if self.sequences_whitelist and d not in self.sequences_whitelist:
                continue
            if self.sequences_blacklist and d in self.sequences_blacklist:
                continue
            scenes, targets = [], []
            for f in listdir(seq_dir):
                if not f.endswith(".mp4"):
                    continue
                fp = path.join(seq_dir, f)
                scenes.append(fp)
                if "_target" in f:
                    targets.append(fp)
            if scenes and targets:
                self.sequences.append({"scenes": scenes, "targets": targets})
        if not self.sequences:
            raise RuntimeError(f"No sequences found under {data_root}")
        mode_note = " [source_eq_target_only]" if self.source_eq_target_only else ""
        print(f"[TorebaWanDataset] {len(self.sequences)} sequences, samples/epoch={samples_per_epoch}{mode_note}")

    def _fcount(self, p: str) -> int:
        if p not in self._frame_count:
            cap = cv.VideoCapture(p)
            self._frame_count[p] = int(cap.get(cv.CAP_PROP_FRAME_COUNT))
            cap.release()
        return self._frame_count[p]

    def __len__(self) -> int:
        return self.samples_per_epoch

    def _load_item(self, seq: Dict) -> Dict:
        target_path = choice(seq["targets"])
        if self.source_eq_target_only:
            # AdaWorld-style self-reconstruction test: source == target. No cross-scene
            # ambiguity, LAM encodes motion from the exact video it has to reconstruct.
            source_path = target_path
        else:
            source_path = choice(seq["scenes"])
        stride = choice(self.frame_skips)
        t_total = self._fcount(target_path)
        s_total = self._fcount(source_path)
        total = min(t_total, s_total) if s_total > 0 and t_total > 0 else max(t_total, s_total)

        span_target = (self.num_frames - 1) + 1       # stride 1 within clip (for diffusion target we keep native sampling rate)
        min_real_frames = max(10, self.num_frames // 2)   # < this → skip; [this, span_target) → pad with last-frame repeat
        if total < min_real_frames:
            raise RuntimeError(f"too short: {total} < {min_real_frames} (min real frames)")
        if total < span_target:
            # Short but usable — start at 0; _load_strided's `last` fallback pads the tail.
            start = 0
        else:
            start = randint(0, total - span_target)

        # Target: `num_frames` consecutive frames at stride 1
        tgt_np = _load_strided(target_path, start, self.num_frames, 1, t_total, self.resolution)

        # Source video: `num_frames` consecutive frames at stride 1 — same length as target so
        # LAM can produce F_vid-1 per-pair actions aligned to the VAE-compressed latent frames.
        if s_total < min_real_frames:
            raise RuntimeError(f"source too short: {s_total} < {min_real_frames}")
        if self.source_eq_target_only:
            # Must share the exact temporal window so the LAM encodes the SAME motion
            # the DiT is reconstructing.
            src_start = start
        elif s_total < span_target:
            src_start = 0
        else:
            src_start = randint(0, s_total - span_target)
        src_np = _load_strided(source_path, src_start, self.num_frames, 1, s_total, self.resolution)

        # Return uint8 numpy arrays (F, H, W, 3) — pickled over the pipe without
        # torch's /dev/shm sharing. Collate stacks as numpy; trainer converts to
        # tensor + normalize on GPU.
        tgt = rearrange(tgt_np, "f h w c -> f c h w")            # (F_vid, 3, H, W) uint8
        src = rearrange(src_np, "f h w c -> f c h w")            # (F_vid, 3, H, W) uint8
        first = tgt[0].copy()                                     # (3, H, W) uint8

        return {
            "frames": tgt,                                      # (F_vid, 3, H, W)  uint8 [0,255]
            "source_video": src,                                # (F_vid, 3, H, W)  uint8 [0,255]
            "first_frame": first,                               # (3, H, W)         uint8
            "prompts": self.prompt,
            "target_path": target_path,
            "source_path": source_path,
            # is_distinct flags that src and tgt are different clips (no shortcut risk).
            # SigLIP eats source_video directly — no separate ref_video key.
            "is_distinct": bool(source_path != target_path),
        }

    def __getitem__(self, idx: int) -> Dict:
        # Retry silently on individual sample failures (short videos, corrupted files, etc.).
        # The 5000 cap catches genuine pathology; otherwise no log spam.
        fails = 0
        while True:
            seq = choice(self.sequences)
            try:
                return self._load_item(seq)
            except Exception as e:
                fails += 1
                if fails >= 5000:
                    raise RuntimeError(f"[TorebaWanDataset] too many consecutive failures ({fails}); last={type(e).__name__}: {e}")


# ============================================================================
# Multi-source videogen dataset
# ============================================================================
#
# Inherits source enumeration + deterministic val split from MultiSourceLAMDataset
# (lam/toreba_dataset.py) and rewrites __getitem__ to produce videogen-shaped
# samples (channels-first uint8, plus first_frame / prompts / paths) and to
# survive openx clips that are shorter than `num_frames`.
#
# Length handling for a clip with N frames at chosen stride s, target = num_frames:
#   regime A: N >= num_frames * s          → clean strided window (stride respected)
#   regime B: num_frames <= N < num_frames*s → fall back to stride=1 (still clean)
#   regime C: min_real_frames <= N < num_frames → load all N at stride=1, then
#             "inflate by random in-place duplication": pick (num_frames - N)
#             random frame indices, duplicate each one once where it sits.
#             Distributes the stutter throughout the clip (vs trailing freeze).
#   regime D: N < min_real_frames           → drop, retry another sample.


class _TooShort(Exception):
    """Raised when a sampled clip falls below `min_real_frames` and gets dropped.
    Distinct from genuine load errors so __getitem__ can retry silently —
    bridge has median 32 frames, so this fires constantly and is not a bug."""


# ── Corrupt / truncated mp4 guard ────────────────────────────────────────────
# A single corrupt clip (e.g. `moov atom not found`) that raises is already
# handled by _draw_item's resample loop.  The DANGEROUS case is a clip whose
# decode *blocks* inside decord/ffmpeg instead of raising: that DataLoader
# worker never returns a batch → its rank never reaches the dynamic batch-min
# all_reduce(MIN) → the other 7 ranks block in the collective forever → the
# whole node sits at 0% GPU util → the cluster's low-utilization reaper reclaims
# it (exactly how ar_high_reso6 lost the H200 at step 2744).  A hard per-clip
# decode timeout converts that silent block into a normal exception, which the
# existing resample loop then absorbs (and we blacklist the offending path so it
# is never retried).  SIGALRM works here because each DataLoader worker runs the
# dataset in its own process main thread.
import signal as _signal

DECODE_TIMEOUT_SEC = 60          # generous: a 249f stride-1 gpfs read is a few s; only a true hang trips this


class _DecodeTimeout(Exception):
    """Per-clip decode exceeded DECODE_TIMEOUT_SEC — treat as a corrupt/blocking file."""


def _decode_alarm_handler(signum, frame):
    raise _DecodeTimeout(f"clip decode exceeded {DECODE_TIMEOUT_SEC}s (corrupt/blocking mp4)")


class _decode_timeout:
    """Context manager: raise _DecodeTimeout if the wrapped decode runs too long.
    No-op (and safe) when not on the main thread of the process (can't set a
    signal handler there) — the util-based GPU keep-alive is the backstop then."""
    def __enter__(self):
        self._armed = False
        try:
            self._prev = _signal.signal(_signal.SIGALRM, _decode_alarm_handler)
            _signal.setitimer(_signal.ITIMER_REAL, DECODE_TIMEOUT_SEC)
            self._armed = True
        except (ValueError, OSError):
            pass  # not main thread / signals unavailable — skip, rely on keep-alive
        return self

    def __exit__(self, *exc):
        if self._armed:
            _signal.setitimer(_signal.ITIMER_REAL, 0)
            _signal.signal(_signal.SIGALRM, self._prev)
        return False


def _inflate_clip_random_dup(clip: np.ndarray, target_n: int) -> np.ndarray:
    """Inflate (n, H, W, 3) → (target_n, H, W, 3) by duplicating random frames in place.

    For each of (target_n - n) extra slots, pick a random source index in [0, n)
    and emit it twice in sequence. Same index can be picked multiple times — that
    frame appears 3x, etc. Order preserved; motion intact between duplicates.
    """
    n = int(clip.shape[0])
    if n == target_n:
        return clip
    if n > target_n:
        return clip[:target_n]
    extra = target_n - n
    dup_at = sorted(np.random.choice(n, size=extra, replace=True).tolist())
    out = np.empty((target_n,) + clip.shape[1:], dtype=clip.dtype)
    pos = 0
    di = 0
    for i in range(n):
        out[pos] = clip[i]
        pos += 1
        while di < extra and dup_at[di] == i:
            out[pos] = clip[i]
            pos += 1
            di += 1
    return out


class MultiSourceWanDataset(MultiSourceLAMDataset):
    """Videogen variant of MultiSourceLAMDataset.

    Same `sources` config (paired/single + per-source frame_skip + weight + val
    split), but per-item output matches TorebaWanDataset's contract so the
    diffusion trainer can swap it in:

        frames        (F, 3, H, W) uint8 [0, 255]   — diffusion target
        source_video  (F, 3, H, W) uint8 [0, 255]   — LAM input
        first_frame   (3, H, W)    uint8            — I2V conditioning
        prompts       str
        target_path   str
        source_path   str
    """

    def __init__(
        self,
        sources: List[Dict],
        split: str = "train",
        val_ratio: float = 0.02,
        val_max_per_source: int = 100,
        samples_per_epoch: int = 1_000_000,
        num_frames: int = 81,
        resolution: int = 256,
        frame_skip=1,
        min_real_frames: int = 60,
        prompt: str = "a robot arm manipulating objects on a table",
        source_eq_target_only: bool = True,
        overfit_single: bool = False,
        overfit_n: int = 0,
        no_inflate: bool = False,
        dynamic_min_frames: bool = False,
        dynamic_floor_frames: int = 81,
    ) -> None:
        # no_inflate: drop clips shorter than num_frames (retry) instead of
        # frame-duplicating them (regime C). Essential for long-window training so
        # the model never learns fake static motion from duplicated frames.
        self.no_inflate = bool(no_inflate)
        # dynamic_min_frames: instead of loading a FIXED `num_frames` window, load
        # each clip at its own real available length (stride 1), capped at
        # `num_frames`, latent-aligned (n-1)%4==0. The trainer then crops the
        # whole batch to the GLOBAL-MIN length across ranks (all ranks identical →
        # no FSDP hang). Lets short sources (uni3c=81f) be used alongside long ones
        # (smpl=300f) — the batch window varies, floored by the shortest clip.
        # Clips below `dynamic_floor_frames` are dropped (too short to be useful).
        self.dynamic_min_frames = bool(dynamic_min_frames)
        self.dynamic_floor_frames = int(dynamic_floor_frames)
        # overfit debugging (bug isolation, real training code — just a fixed sample set):
        #   overfit_single=True  → always return ONE fixed cached sample
        #   overfit_n=N (>0)     → cache N fixed samples, return cache[idx % N]
        # Cached on first access so every batch/rank sees byte-identical data.
        self.overfit_single = bool(overfit_single)
        self.overfit_n = int(overfit_n)
        self._overfit_cache = None       # single sample (overfit_single)
        self._overfit_cache_n = None     # list of N samples (overfit_n)
        # Color aug off for diffusion target (Wan VAE was trained on natural colours).
        super().__init__(
            sources=sources,
            split=split,
            val_ratio=val_ratio,
            val_max_per_source=val_max_per_source,
            samples_per_epoch=samples_per_epoch,
            num_frames=num_frames,
            resolution=resolution,
            color_aug=False,
            frame_skip=frame_skip,
        )
        self.min_real_frames = int(min_real_frames)
        self.prompt = prompt
        self.source_eq_target_only = bool(source_eq_target_only)
        if self.min_real_frames > self.num_frames:
            raise ValueError(f"min_real_frames ({self.min_real_frames}) > num_frames ({self.num_frames})")
        # Drop short clips at __init__ using cached frame counts written by
        # scripts/preprocess_filter_videos.py — runtime sees zero too-short rejections.
        # Cache absent → fall back to runtime _TooShort retries (silent, slower).
        if self.min_real_frames > 0:
            self._prefilter_short_clips()

    def _prefilter_short_clips(self) -> None:
        """For each `single`-mode pool, read <root>/.frame_counts.json and drop
        items below min_real_frames. Paired pools skipped (multi-mp4 per seq;
        much less likely to be too short — ManiSkill clips are long)."""
        import json as _json
        for pool in self.pools:
            if pool["mode"] != "single":
                continue
            cache_path = path.join(pool["root"], ".frame_counts.json")
            if not path.isfile(cache_path):
                print(f"[prefilter '{pool['name']}'] no cache at {cache_path} "
                      f"— runtime fallback (silent _TooShort retries)")
                continue
            with open(cache_path) as f:
                counts = _json.load(f)
            n_before = len(pool["items"])
            kept = []
            missing = 0
            for p in pool["items"]:
                rel = path.relpath(p, pool["root"])
                n = counts.get(rel, None)
                if n is None:
                    missing += 1
                    kept.append(p)         # no cache entry → keep, retry at runtime
                elif n >= self.min_real_frames:
                    kept.append(p)
            pool["items"] = kept
            pct = 100.0 * len(kept) / max(n_before, 1)
            extra = f"  (cache miss: {missing})" if missing else ""
            print(f"[prefilter '{pool['name']}'] {n_before} → {len(kept)} items "
                  f"({pct:.1f}% kept, threshold ≥ {self.min_real_frames} frames){extra}")

    def _dyn_target_len(self, avail: int) -> int:
        """dynamic_min_frames target: largest n <= min(avail, num_frames) that is
        VAE-latent-aligned ((n-1) % 4 == 0). Returns 0 if below dynamic_floor
        (clip too short → drop). The trainer further crops the batch to the
        cross-rank global min (aligned to num_frame_per_block)."""
        cap = min(int(avail), int(self.num_frames))
        if cap < self.dynamic_floor_frames:
            return 0
        # round DOWN to nearest (4k+1): n = ((cap-1)//4)*4 + 1
        n = ((cap - 1) // 4) * 4 + 1
        return n if n >= self.dynamic_floor_frames else 0

    def _load_videogen_clip(
        self,
        video_path: str,
        skips: List[int],
        total: int,
        weights: Optional[List[float]] = None,
        head_skip: int = 0,
        crop_right_frac: float = 0.0,
    ) -> np.ndarray:
        """Load a (num_frames, H, W, 3) uint8 clip from `video_path`. Picks regime
        A/B/C based on `total`. Raises _TooShort if total < min_real_frames (regime D).
        `head_skip` drops the first N warm-up frames (SPEAR/UE frame0 = bad spawn frame)."""
        avail = max(0, total - head_skip)        # sampleable frames after dropping warm-up head
        # dynamic_min_frames: load this clip's OWN real length (stride 1), capped at
        # num_frames, latent-aligned. Drop if below the dynamic floor.
        if getattr(self, "dynamic_min_frames", False):
            n = self._dyn_target_len(avail)
            if n <= 0:
                raise _TooShort(f"{avail} < dynamic_floor {self.dynamic_floor_frames}")
            start = randint(0, avail - n)
            return _slice_any(video_path, n, start, 1,
                                    self.resolution, total_frames=total, head_skip=head_skip, crop_right_frac=crop_right_frac)
        # no_inflate: raise the drop threshold to num_frames so clips shorter than the
        # full window are DROPPED (retry another sample) instead of frame-duplicated
        # (regime C). Duplicated frames teach fake static motion → poison long-window AR.
        _drop = self.num_frames if getattr(self, "no_inflate", False) else self.min_real_frames
        if avail < _drop:
            raise _TooShort(f"{avail} < {_drop}")
        # Regime A: weighted pick among strides that fit. Weights let configs
        # mark a stride as a 'rescue valve' that fires rarely (e.g. skip=2 for
        # 81-frame human clips, where skip=4/5 is preferred for visible motion
        # but skip=2 is sometimes needed when the clip is too short for skip=4).
        valid = [(s, (weights[i] if weights else 1.0))
                 for i, s in enumerate(skips) if avail >= self.num_frames * s]
        if valid:
            skip_vals, skip_ws = zip(*valid)
            skip = choices(skip_vals, weights=skip_ws, k=1)[0]
            start = randint(0, avail - self.num_frames * skip)
            return _slice_any(video_path, self.num_frames, start, skip,
                                    self.resolution, total_frames=total, head_skip=head_skip, crop_right_frac=crop_right_frac)
        # Regime B: fewer than num_frames*min_skip but >= num_frames → stride=1 window.
        if avail >= self.num_frames:
            start = randint(0, avail - self.num_frames)
            return _slice_any(video_path, self.num_frames, start, 1,
                                    self.resolution, total_frames=total, head_skip=head_skip, crop_right_frac=crop_right_frac)
        # Regime C: load all N consecutive frames, inflate by random duplication.
        clip = _slice_any(video_path, avail, 0, 1,
                                self.resolution, total_frames=total, head_skip=head_skip, crop_right_frac=crop_right_frac)
        return _inflate_clip_random_dup(clip, self.num_frames)

    def _load_videogen_pair(
        self,
        src_path: str,
        tgt_path: str,
        s_total: int,
        t_total: int,
        skips: List[int],
        weights: Optional[List[float]] = None,
        head_skip: int = 0,
        crop_right_frac: float = 0.0,
    ):
        """Load src + tgt with SHARED (start, skip) so they're temporally aligned.

        Mirrors lam/toreba_dataset.py::_load_pair: paired-data semantics assume
        src and tgt show the same motion at the same time window (just different
        camera / appearance / clothing), so they MUST share the temporal window.
        Picking independent (start, skip) per clip — which the old per-clip
        _load_videogen_clip path did — produces src/tgt with different time
        offsets, breaking the paired-data invariant that the val viz mp4s
        exposed visually (source plays one motion, target plays another).

        The pair-load uses min(s_total, t_total) for regime selection, raises
        _TooShort if either side falls below min_real_frames.
        """
        # dynamic_min_frames: shared (start, stride 1) at this pair's own real
        # length (capped at num_frames, latent-aligned). Drop if below floor.
        if getattr(self, "dynamic_min_frames", False):
            total = min(s_total, t_total) - head_skip
            n = self._dyn_target_len(total)
            if n <= 0:
                raise _TooShort(f"{total} < dynamic_floor {self.dynamic_floor_frames}")
            start = randint(0, total - n)
            tgt = _slice_any(tgt_path, n, start, 1,
                                   self.resolution, total_frames=t_total, head_skip=head_skip, crop_right_frac=crop_right_frac)
            src = _slice_any(src_path, n, start, 1,
                                   self.resolution, total_frames=s_total, head_skip=head_skip, crop_right_frac=crop_right_frac)
            return src, tgt
        _drop = self.num_frames if getattr(self, "no_inflate", False) else self.min_real_frames
        if s_total < _drop or t_total < _drop:
            raise _TooShort(f"{min(s_total, t_total)} < {_drop} (no_inflate={getattr(self,'no_inflate',False)})")
        total = min(s_total, t_total) - head_skip       # shared sampleable range after dropping warm-up head
        # Regime A: shared (start, skip) that fits both clips
        valid = [(s, (weights[i] if weights else 1.0))
                 for i, s in enumerate(skips) if total >= self.num_frames * s]
        if valid:
            skip_vals, skip_ws = zip(*valid)
            skip = choices(skip_vals, weights=skip_ws, k=1)[0]
            start = randint(0, total - self.num_frames * skip)
            tgt = _slice_any(tgt_path, self.num_frames, start, skip,
                                   self.resolution, total_frames=t_total, head_skip=head_skip, crop_right_frac=crop_right_frac)
            src = _slice_any(src_path, self.num_frames, start, skip,
                                   self.resolution, total_frames=s_total, head_skip=head_skip, crop_right_frac=crop_right_frac)
            return src, tgt
        # Regime B: shared start at stride 1
        if total >= self.num_frames:
            start = randint(0, total - self.num_frames)
            tgt = _slice_any(tgt_path, self.num_frames, start, 1,
                                   self.resolution, total_frames=t_total, head_skip=head_skip, crop_right_frac=crop_right_frac)
            src = _slice_any(src_path, self.num_frames, start, 1,
                                   self.resolution, total_frames=s_total, head_skip=head_skip, crop_right_frac=crop_right_frac)
            return src, tgt
        # Regime C: load all common-prefix frames, inflate by random dup.
        # Both clips inflated by the SAME dup pattern via np.random seed,
        # so the duplications align — keeping the paired invariant intact.
        tgt_short = _slice_any(tgt_path, total, 0, 1,
                                     self.resolution, total_frames=t_total, head_skip=head_skip, crop_right_frac=crop_right_frac)
        src_short = _slice_any(src_path, total, 0, 1,
                                     self.resolution, total_frames=s_total, head_skip=head_skip, crop_right_frac=crop_right_frac)
        # Share dup pattern by snapshotting numpy RNG around the second call.
        state = np.random.get_state()
        tgt_inf = _inflate_clip_random_dup(tgt_short, self.num_frames)
        np.random.set_state(state)
        src_inf = _inflate_clip_random_dup(src_short, self.num_frames)
        return src_inf, tgt_inf

    def _load_videogen_frames(
        self,
        frames_dir: str,
        n_frames: int,
        skips: List[int],
        weights: Optional[List[float]] = None,
        head_skip: int = 0,
        crop_right_frac: float = 0.0,
    ) -> np.ndarray:
        """PNG-sequence variant of _load_videogen_clip. Regime A/B/C — same
        rules as video mode, but reads from a frames_dir via load_frames_slice.
        `head_skip` drops the first N warm-up frames."""
        avail = max(0, n_frames - head_skip)
        if avail < self.min_real_frames:
            raise _TooShort(f"{avail} < {self.min_real_frames}")
        valid = [(s, (weights[i] if weights else 1.0))
                 for i, s in enumerate(skips) if avail >= self.num_frames * s]
        if valid:
            skip_vals, skip_ws = zip(*valid)
            skip = choices(skip_vals, weights=skip_ws, k=1)[0]
            start = randint(0, avail - self.num_frames * skip)
            return load_frames_slice(frames_dir, self.num_frames, start, skip,
                                     self.resolution, total_frames=n_frames, head_skip=head_skip, crop_right_frac=crop_right_frac)
        if avail >= self.num_frames:
            start = randint(0, avail - self.num_frames)
            return load_frames_slice(frames_dir, self.num_frames, start, 1,
                                     self.resolution, total_frames=n_frames, head_skip=head_skip, crop_right_frac=crop_right_frac)
        clip = load_frames_slice(frames_dir, avail, 0, 1,
                                 self.resolution, total_frames=n_frames, head_skip=head_skip, crop_right_frac=crop_right_frac)
        return _inflate_clip_random_dup(clip, self.num_frames)

    def __getitem__(self, idx: int) -> Dict:
        # N-sample overfit: cache N deterministic samples (seeded), return cache[idx % N].
        if self.overfit_n and self.overfit_n > 0:
            if self._overfit_cache_n is None:
                import random as _r
                import numpy as _np
                _rs, _ns = _r.getstate(), _np.random.get_state()
                cache = []
                for j in range(self.overfit_n):
                    _r.seed(1234 + j); _np.random.seed(1234 + j)
                    cache.append(self._draw_item(j))
                _r.setstate(_rs); _np.random.set_state(_ns)
                self._overfit_cache_n = cache
            return self._overfit_cache_n[idx % self.overfit_n]
        # Single-sample overfit: draw ONE deterministic sample (seeded) and cache it,
        # so every subsequent call / batch item / rank returns byte-identical data.
        if self.overfit_single:
            if self._overfit_cache is None:
                import random as _r
                import numpy as _np
                _rs, _ns = _r.getstate(), _np.random.get_state()
                _r.seed(1234); _np.random.seed(1234)
                self._overfit_cache = self._draw_item(0)
                _r.setstate(_rs); _np.random.set_state(_ns)
            return self._overfit_cache
        return self._draw_item(idx)

    def _draw_item(self, idx: int) -> Dict:
        fails = 0
        if not hasattr(self, "_bad_paths"):
            self._bad_paths = set()   # corrupt/blocking clips discovered at runtime → never retried
        while True:
            pi = choices(range(len(self.pools)), weights=self._weights, k=1)[0]
            pool = self.pools[pi]
            try:
                # ---- 1) Pick (src_path, tgt_path) + mc per pool mode ----
                # Mirrors lam/toreba_dataset.py MultiSourceLAMDataset.__getitem__
                # so the same yaml `sources:` block produces identical sample
                # dispatch in LAM and videogen training.
                frames_mode = False
                frames_item = None
                if pool["mode"] == "paired":
                    seq = choice(pool["items"])
                    if random() < pool.get("p_target_static", 1.0):
                        # `_target.mp4` branch → tgt is canonical target view.
                        # smpl_dyn: static cam → (0,1) body-only
                        # smpl_cam / maniskill_cam: static body → (1,0) cam-only
                        tgt_path = choice(seq["targets"])
                        eq_prob = pool.get("source_eq_target_prob", 0.0)
                        if random() < eq_prob:
                            src_path = tgt_path
                        else:
                            src_pool = [p for p in seq["scenes"]
                                        if "_target" not in path.basename(p)]
                            if not src_pool:
                                src_pool = seq["scenes"]
                            src_path = choice(src_pool)
                        mc = pool["mc_target"]
                    else:
                        non_targets = [p for p in seq["scenes"]
                                       if "_target" not in path.basename(p)]
                        if not non_targets:
                            tgt_path = choice(seq["targets"])
                            src_path = tgt_path
                            mc = pool["mc_target"]
                        else:
                            tgt_path = choice(non_targets)
                            src_path = tgt_path
                            mc = pool["mc_non_target"]
                elif pool["mode"] == "paired_uniform":
                    seq = choice(pool["items"])
                    clips = seq["clips"]
                    tgt_pattern = pool.get("tgt_pattern")
                    if tgt_pattern and len(clips) >= 2:
                        preferred = [c for c in clips
                                     if tgt_pattern.lower() in path.basename(c).lower()]
                        others   = [c for c in clips if c not in preferred]
                        if preferred and others:
                            tgt_path = choice(preferred)
                            src_path = choice(others)
                        else:
                            src_path, tgt_path = sample(clips, 2)
                    elif len(clips) >= 2:
                        src_path, tgt_path = sample(clips, 2)
                    else:
                        src_path = tgt_path = clips[0]
                    mc = pool["motion_category"]
                elif pool["mode"] == "paired_meta_split":
                    seq = choice(pool["items"])
                    tgt_path = choice(seq["targets"])
                    src_path = choice(seq["scenes"])
                    mc = pool["motion_category"]
                elif pool["mode"] == "single":
                    video_path = choice(pool["items"])
                    src_path = tgt_path = video_path
                    mc = pool["motion_category"]
                elif pool["mode"] == "frames":
                    frames_mode = True
                    frames_item = choice(pool["items"])
                    src_path = tgt_path = frames_item["frames_dir"]
                    mc = pool["motion_category"]
                else:
                    raise RuntimeError(f"unknown pool mode {pool['mode']}")

                # Skip clips already known corrupt/blocking (silent resample).
                if src_path in self._bad_paths or tgt_path in self._bad_paths:
                    raise _TooShort("blacklisted (corrupt/blocking clip)")

                # ---- 2) Load clips. For src≠tgt use _load_videogen_pair so
                # both share (start, skip) → temporally aligned (paired-data
                # invariant). For src=tgt or frames-mode, reuse one load.
                # A hard decode timeout turns a blocking corrupt mp4 into an
                # exception so the resample loop below can absorb it (a silent
                # block would instead deadlock the dynamic batch-min collective).
                pool_skip_w = pool.get("frame_skip_weights")
                pool_head_skip = pool.get("head_skip", 0)
                pool_crop_rf = float(pool.get("crop_right_frac", 0.0))   # strip baked-in UI (MHW imperfect); frame-dir sources only
                with _decode_timeout():
                    if frames_mode:
                        n = int(frames_item["n_frames"])
                        tgt_np = self._load_videogen_frames(tgt_path, n, pool["frame_skips"],
                                                            weights=pool_skip_w, head_skip=pool_head_skip,
                                                            crop_right_frac=pool_crop_rf)
                        # frames mode is self-recon (src=tgt=dir) → reuse load
                        src_np = tgt_np.copy()
                    elif src_path == tgt_path:
                        t_total = self._frame_count_of(tgt_path)
                        tgt_np = self._load_videogen_clip(tgt_path, pool["frame_skips"], t_total,
                                                          weights=pool_skip_w, head_skip=pool_head_skip,
                                                          crop_right_frac=pool_crop_rf)
                        src_np = tgt_np.copy()
                    else:
                        t_total = self._frame_count_of(tgt_path)
                        s_total = self._frame_count_of(src_path)
                        src_np, tgt_np = self._load_videogen_pair(
                            src_path, tgt_path, s_total, t_total,
                            pool["frame_skips"], weights=pool_skip_w, head_skip=pool_head_skip,
                            crop_right_frac=pool_crop_rf)

                # (T, H, W, 3) uint8 → (T, 3, H, W) uint8
                tgt = rearrange(tgt_np, "f h w c -> f c h w")
                src = rearrange(src_np, "f h w c -> f c h w")
                first = tgt[0].copy()

                # 0-d ndarrays so numpy_collate stacks into (B,) for the trainer.
                m_cam = np.asarray(mc[0], dtype=np.float32)
                m_dyn = np.asarray(mc[1], dtype=np.float32)

                return {
                    "frames": tgt,
                    "source_video": src,
                    "first_frame": first,
                    "prompts": self.prompt,
                    "target_path": tgt_path,
                    "source_path": src_path,
                    "source_name": pool["name"],
                    "is_distinct": bool(src_path != tgt_path),
                    "mask_cam": m_cam,
                    "mask_dyn": m_dyn,
                }
            except _TooShort:
                # Predictable: clip < min_real_frames (or blacklisted). Silent retry.
                continue
            except _DecodeTimeout as e:
                # Blocking corrupt mp4 — blacklist BOTH paths so we never retry it
                # (a repeated 60s timeout would itself crawl training to a halt),
                # then resample.  This is the case that used to deadlock the node.
                for _p in (locals().get("src_path"), locals().get("tgt_path")):
                    if _p:
                        self._bad_paths.add(_p)
                fails += 1
                print(f"[MultiSourceWanDataset DECODE-TIMEOUT source={pool['name']}] "
                      f"blacklisted src={locals().get('src_path')} tgt={locals().get('tgt_path')}: {e}")
                continue
            except Exception as e:
                fails += 1
                if fails <= 3 or fails % 500 == 0:
                    print(f"[MultiSourceWanDataset fail#{fails} source={pool['name']}] "
                          f"{type(e).__name__}: {e}")
                if fails >= 5000:
                    raise RuntimeError(
                        f"[MultiSourceWanDataset] too many consecutive failures "
                        f"({fails}); last={type(e).__name__}: {e}"
                    )


class MultiShotStitchedDataset(torch.utils.data.Dataset):
    """Wraps `MultiSourceWanDataset` to produce **multi-shot** training samples.

    Each `__getitem__` call:
      1. Draws `shots_per_sample` independent samples from the underlying
         dataset (different seqs, possibly different sources).
      2. Concats their frames along the time axis → one long pseudo-video.
      3. Builds per-shot "chunk metadata" (frame index ranges) so the trainer
         knows where action conditioning should swap.

    Used to train `ActionSkyReelsV2I2V_ARLong` on chunk-AR pairs without
    needing a true long-video corpus: each shot becomes one chunk's
    conditioning context, and the model learns to handle chunk-boundary
    appearance/motion cuts.

    Output shape (when each underlying sample has F frames):
      frames:        (shots_per_sample * F, 3, H, W) uint8
      source_video:  (shots_per_sample * F, 3, H, W) uint8
      first_frame:   (3, H, W) uint8 — from shot 0 (acts as I2V anchor)
      shot_lengths:  (shots_per_sample,) int   — equal F (for now)
      shot_sources:  list[str]                 — source names per shot
      prompts:       str (shared)
    """

    def __init__(
        self,
        base: "MultiSourceWanDataset",
        shots_per_sample: int = 4,
    ):
        super().__init__()
        self.base = base
        self.shots_per_sample = int(shots_per_sample)
        if self.shots_per_sample < 1:
            raise ValueError(f"shots_per_sample must be >= 1, got {shots_per_sample}")

    def __len__(self):
        # Same length as the base — we sample `shots_per_sample` items per
        # __getitem__ from the same underlying pool. The "samples_per_epoch"
        # contract is preserved.
        return len(self.base)

    def __getitem__(self, idx):
        shots = [self.base[idx] for _ in range(self.shots_per_sample)]

        frames = np.concatenate([s["frames"] for s in shots], axis=0)
        source = np.concatenate([s["source_video"] for s in shots], axis=0)
        first_frame = shots[0]["first_frame"].copy()
        shot_lengths = np.array([s["frames"].shape[0] for s in shots], dtype=np.int64)
        shot_sources = [s["source_name"] for s in shots]
        # Multi-shot pseudo-video: LAM encode currently takes one mask per sample.
        # Use shot 0's mask — if shots have heterogeneous motion_categories the
        # LAM head select still gates the right behaviour for ≥half the seq.
        # Future: per-shot mask would need LAM encode_actions to accept (B, T-1)
        # masks instead of (B,).
        m_cam = shots[0].get("mask_cam", np.asarray(1.0, dtype=np.float32))
        m_dyn = shots[0].get("mask_dyn", np.asarray(1.0, dtype=np.float32))
        return {
            "frames": frames,
            "source_video": source,
            "first_frame": first_frame,
            "shot_lengths": shot_lengths,
            "shot_sources": shot_sources,
            "prompts": shots[0]["prompts"],
            "target_path": shots[0]["target_path"],
            "source_path": shots[0]["source_path"],
            "is_distinct": any(s.get("is_distinct", False) for s in shots),
            "mask_cam": m_cam,
            "mask_dyn": m_dyn,
        }


class SingleSeqWanDataset(MultiSourceWanDataset):
    """Overfit / code-verification dataset: ALWAYS returns the same single
    (src, tgt) clip pair. No pool enumeration, no enum-cache, no train/val
    split — just one fixed sample looped `samples_per_epoch` times. Reuses the
    parent's frame-loading helpers (_frame_count_of / _load_videogen_clip /
    _load_videogen_pair), which only need num_frames / resolution /
    min_real_frames. Output dict matches MultiSourceWanDataset.__getitem__.
    """
    def __init__(self, src_mp4, tgt_mp4, num_frames=81, resolution=256,
                 frame_skip=4, prompt="a video", mc=(1, 0),
                 samples_per_epoch=200, min_real_frames=0, **_ignored):
        # Intentionally DO NOT call super().__init__ (it enumerates pools).
        self.num_frames = int(num_frames)
        self.resolution = int(resolution)
        self.min_real_frames = int(min_real_frames)
        self.prompt = prompt
        self.samples_per_epoch = int(samples_per_epoch)
        self._frame_count = {}          # cache used by inherited _frame_count_of
        self._src = src_mp4
        self._tgt = tgt_mp4
        self._mc = tuple(mc)
        self._skips = [frame_skip] if isinstance(frame_skip, int) else list(frame_skip)
        print(f"[SingleSeqWanDataset] OVERFIT one pair "
              f"src={src_mp4} tgt={tgt_mp4} distinct={src_mp4 != tgt_mp4} "
              f"({self.samples_per_epoch}/epoch, skips={self._skips})", flush=True)

    def __len__(self):
        return self.samples_per_epoch

    def __getitem__(self, idx):
        if self._src == self._tgt:
            t_total = self._frame_count_of(self._tgt)
            tgt_np = self._load_videogen_clip(self._tgt, self._skips, t_total)
            src_np = tgt_np.copy()
        else:
            t_total = self._frame_count_of(self._tgt)
            s_total = self._frame_count_of(self._src)
            src_np, tgt_np = self._load_videogen_pair(
                self._src, self._tgt, s_total, t_total, self._skips)
        tgt = rearrange(tgt_np, "f h w c -> f c h w")
        src = rearrange(src_np, "f h w c -> f c h w")
        return {
            "frames": tgt,
            "source_video": src,
            "first_frame": tgt[0].copy(),
            "prompts": self.prompt,
            "target_path": self._tgt,
            "source_path": self._src,
            "source_name": "single_seq",
            "is_distinct": bool(self._src != self._tgt),
            "mask_cam": np.asarray(self._mc[0], dtype=np.float32),
            "mask_dyn": np.asarray(self._mc[1], dtype=np.float32),
        }
