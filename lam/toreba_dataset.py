"""Multi-source LAM training dataset.

Two modes per source:
  paired  - <root>/seq_*/{scene_*.mp4, scene_*_target.mp4}
            encoder sees any scene, decoder reconstructs scene_*_target
            from the same seq/start_frame (Toreba ManiSkill style).
  single  - any flat folder of mp4 (openx-style); each video is its own
            item. source == target  — self-reconstruction.

Train/val split is deterministic per source: items are sorted alphabetically
and the first `val_ratio` fraction (capped at `val_max_per_source`) is reserved
for val; the rest is train. Same `val_ratio` → identical split every run,
regardless of torch seed.

Batch format (uniform): {"source_videos": (T,H,W,3) uint8,
                         "target_videos": (T,H,W,3) uint8}.
"""
import os
from os import listdir, path
from random import choice, choices, randint, random, sample
from typing import Dict, List, Optional, Tuple, Union

import cv2 as cv
import numpy as np
from lightning import LightningDataModule
from torch.utils.data import DataLoader, Dataset

# Decord: faster sequential video decode than cv2 (batched index read instead of
# seek-and-read-N-times). Required dependency — already in env.
import decord
decord.bridge.set_bridge("native")   # .asnumpy() returns numpy uint8 directly


def _silence_libav_worker_init(worker_id):
    """DataLoader worker_init_fn — redirect stderr to /dev/null so FFmpeg/decord
    warnings (av1 hw-decode unavailable, occasional Missing Sequence Header on
    corrupt clips that the retry loop catches anyway) don't pollute the training
    log.  Set env LAM_QUIET_LIBAV=0 to disable.
    """
    import os, sys
    if os.environ.get("LAM_QUIET_LIBAV", "1") != "0":
        try:
            devnull = os.open(os.devnull, os.O_WRONLY)
            os.dup2(devnull, 2)
            os.close(devnull)
        except Exception:
            pass


# ------------------------------ source enumeration ------------------------------

# Process-level cache: re-scanning 35k+ seqs for each per-source val dataset is wasteful.
_ENUM_CACHE: Dict[Tuple[str, str], list] = {}

# Disk-based cache: surviving across processes. Each root gets a json file
# next to the data; delete to force a re-scan if data was added/removed.
import json as _json
_PAIRED_CACHE_NAME         = ".enum_cache_paired.json"
_PAIRED_UNIFORM_CACHE_NAME = ".enum_cache_paired_uniform.json"
_SINGLE_CACHE_NAME         = ".enum_cache_single.json"
_FRAMES_CACHE_NAME         = ".enum_cache_frames.json"
# Sub-folder name under each scene that holds PNG frames (DL3DV layout).
_FRAMES_SUBDIR_CANDIDATES = ("images_8", "images_4", "images_2", "images")


def _load_disk_cache(cache_path: str):
    try:
        if path.isfile(cache_path):
            with open(cache_path) as f:
                return _json.load(f)
    except Exception as _e:
        print(f"[enum-cache] failed to read {cache_path}: {_e!r} — re-scanning", flush=True)
    return None


def _save_disk_cache(cache_path: str, data) -> None:
    try:
        tmp = cache_path + ".tmp"
        with open(tmp, "w") as f:
            _json.dump(data, f)
        import os as _os
        _os.replace(tmp, cache_path)
    except Exception as _e:
        print(f"[enum-cache] failed to write {cache_path}: {_e!r}", flush=True)


def _enumerate_paired(root: str) -> List[Dict]:
    cache_path = path.join(root, _PAIRED_CACHE_NAME)
    cached = _load_disk_cache(cache_path)
    if cached is not None and isinstance(cached, list):
        print(f"[enum-cache] paired '{root}': loaded {len(cached)} seqs from {cache_path}", flush=True)
        return _apply_target_whitelist(root, cached)
    out = []
    for d in sorted(listdir(root)):
        seq_dir = path.join(root, d)
        if not path.isdir(seq_dir) or not d.startswith("seq_"):
            continue
        scenes, targets = [], []
        for f in sorted(listdir(seq_dir)):
            if not f.endswith(".mp4"):
                continue
            fp = path.join(seq_dir, f)
            scenes.append(fp)
            if "_target" in f:
                targets.append(fp)
        if scenes and targets:
            out.append({"scenes": scenes, "targets": targets, "_sort_key": seq_dir})
    _save_disk_cache(cache_path, out)
    print(f"[enum-cache] paired '{root}': scanned {len(out)} seqs, wrote {cache_path}", flush=True)
    return _apply_target_whitelist(root, out)


def _apply_target_whitelist(root: str, items: List[Dict]) -> List[Dict]:
    """Filter `_target.mp4` entries against `_logs/target_whitelist.txt` if it
    exists. Drops moving-body files that were misnamed `_target` due to a
    build_jobs race (smpl_cam: ~31% of `_target.mp4` files had non-frozen PC2;
    see audit in `_logs/target_blacklist.txt`). Seqs whose targets all get
    filtered out are dropped from the pool.

    Whitelist format: one absolute mp4 path per line. Missing whitelist file
    = no filtering (legacy behaviour).
    """
    wl_path = path.join(root, "_logs", "target_whitelist.txt")
    if not path.exists(wl_path):
        return items
    with open(wl_path) as f:
        whitelist = {ln.strip() for ln in f if ln.strip()}
    out, dropped_seqs, dropped_targets = [], 0, 0
    for seq in items:
        kept = [t for t in seq["targets"] if t in whitelist]
        dropped_targets += len(seq["targets"]) - len(kept)
        if kept:
            out.append({**seq, "targets": kept})
        else:
            dropped_seqs += 1
    print(f"[enum-cache] paired '{root}': whitelist filter dropped "
          f"{dropped_targets} bad _target.mp4 files, {dropped_seqs} seqs "
          f"(no good target left); {len(out)} seqs remain", flush=True)
    return out


def _enumerate_paired_meta_split(root: str,
                                  target_key: str = "body_mode",
                                  target_value: str = "static") -> List[Dict]:
    """Enumerate paired seqs where target / scene split comes from meta.json
    (not filename suffix). For each seq:
      - read meta.json
      - clips with `meta[clip][target_key] == target_value` go to `targets`
      - others go to `scenes`
    Drop seqs lacking either side.

    Use case: smpl_cam / maniskill_cam where the `_target` filename convention
    isn't there but `body_mode: 'static'` in meta marks the body-frozen clip
    (used as tgt so the decoder reconstructs cam motion against a still body
    — pure (1,0) signal).
    """
    cache_path = path.join(root, f".enum_cache_paired_meta_{target_value}.json")
    cached = _load_disk_cache(cache_path)
    if cached is not None and isinstance(cached, list):
        print(f"[enum-cache] paired_meta '{root}': loaded {len(cached)} seqs from {cache_path}", flush=True)
        return cached
    out = []
    for d in sorted(listdir(root)):
        seq_dir = path.join(root, d)
        if not path.isdir(seq_dir) or d.startswith(".") or d.startswith("_"):
            continue
        meta_path = path.join(seq_dir, "meta.json")
        if not path.isfile(meta_path):
            continue
        try:
            with open(meta_path) as f:
                meta = _json.load(f)
        except Exception:
            continue
        targets, scenes = [], []
        for clip_name, info in meta.items():
            if not isinstance(info, dict) or not clip_name.lower().endswith(".mp4"):
                continue
            clip_path = path.join(seq_dir, clip_name)
            if not path.isfile(clip_path):
                continue
            if info.get(target_key) == target_value:
                targets.append(clip_path)
            else:
                scenes.append(clip_path)
        if targets and scenes:
            out.append({"targets": targets, "scenes": scenes, "_sort_key": seq_dir})
    _save_disk_cache(cache_path, out)
    print(f"[enum-cache] paired_meta '{root}': scanned {len(out)} seqs "
          f"(both target+scene), wrote {cache_path}", flush=True)
    return out


def _enumerate_paired_uniform(root: str, clip_prefix: Optional[str] = None,
                              nested: bool = False,
                              clips_are_frames: bool = False) -> List[Dict]:
    """Enumerate `paired_uniform` seqs: each seq dir holds N mp4 clips that
    all share the same training signal (e.g. cam path shape for smpl_cam,
    cam+action for smpl_cam_dyn, SMPL motion+camera for uni3c_paired).

    Sample-time draws 2 distinct clips per seq → (src, tgt). The mask is
    constant for the source pool (set via yaml `motion_category`).

    Per-seq layout: `<root>/<seq_dir>/*.mp4` (flat). Sub-directories like
    `aligned/` (uni3c sidecar) are ignored — only top-level *.mp4 files
    count as clips.

    clip_prefix: keep only clips whose basename (lowercased) starts with this
                 (e.g. "loc" → cp_paired_data keeps loc*.mp4 paired views and
                 drops the `paired_*_farpool.mp4` composite preview).
    nested:      seq dirs may be nested arbitrarily deep under root (e.g. the
                 SPEAR UE data: <root>/L<ts>_p<port>/seq_<id>/<scene>.mp4).
                 ANY directory directly holding >=2 matching mp4 clips is a seq;
                 intermediate dirs (which hold no mp4 directly) are skipped.

    Returns items of {clips: [path, ...], _sort_key: seq_dir}.
    """
    # Cache filename varies by filter so a flat/unfiltered cache can't shadow a
    # prefixed/nested enumeration (or vice-versa) on the same root.
    suffix = (f"_p-{clip_prefix}" if clip_prefix else "") + ("_nested" if nested else "") \
             + ("_frames" if clips_are_frames else "")
    cache_name = (_PAIRED_UNIFORM_CACHE_NAME if not suffix
                  else _PAIRED_UNIFORM_CACHE_NAME[:-5] + suffix + ".json")
    cache_path = path.join(root, cache_name)
    cached = _load_disk_cache(cache_path)
    if cached is not None and isinstance(cached, list):
        print(f"[enum-cache] paired_uniform '{root}'{suffix}: loaded {len(cached)} seqs from {cache_path}", flush=True)
        return cached

    pfx = clip_prefix.lower() if clip_prefix else None

    def _clips_in(seq_dir: str) -> List[str]:
        clips = []
        # clips_are_frames: a "clip" is a SUBDIRECTORY of image frames (MHW:
        # mNNNN/al/<scene>/f_*.jpg → seq=mNNNN/al, clips=the <scene> dirs),
        # loaded via load_frames_slice. Otherwise a clip is a flat *.mp4 file.
        if clips_are_frames:
            for f in sorted(listdir(seq_dir)):
                if pfx and not f.lower().startswith(pfx):
                    continue
                fp = path.join(seq_dir, f)
                if _dir_is_frames(fp):
                    clips.append(fp)
            return clips
        for f in sorted(listdir(seq_dir)):
            fl = f.lower()
            if not fl.endswith(".mp4"):
                continue
            # Skip visualization composites (e.g. dynamo_gta's sidebyside.mp4
            # is a stitched preview, not a real same-trajectory clip).
            if "sidebyside" in fl or fl.startswith("vis_"):
                continue
            if pfx and not fl.startswith(pfx):
                continue
            fp = path.join(seq_dir, f)
            if path.isfile(fp):
                clips.append(fp)
        return clips

    out = []
    if nested:
        for dirpath, dirnames, _files in os.walk(root):
            # prune hidden / underscore dirs from the walk
            dirnames[:] = [d for d in dirnames if not d.startswith(".") and not d.startswith("_")]
            clips = _clips_in(dirpath)
            if len(clips) >= 2:
                out.append({"clips": clips, "_sort_key": dirpath})
            if clips_are_frames and clips:
                # clips ARE frame-dirs (leaf scene dirs, e.g. MHW mNNNN/al/<scene>).
                # STOP os.walk from descending into them — otherwise it lists every
                # frame (~300 jpg × thousands of scene dirs = ~830K stats, ×8 DDP
                # ranks = a gpfs storm that hung startup). _clips_in already found
                # them via a 1-entry scandir, so pruning here is free. os.walk then
                # only visits container levels (root / mNNNN / al), never scene dirs.
                _clip_names = {path.basename(c) for c in clips}
                dirnames[:] = [d for d in dirnames if d not in _clip_names]
    else:
        for d in sorted(listdir(root)):
            seq_dir = path.join(root, d)
            if not path.isdir(seq_dir) or d.startswith(".") or d.startswith("_"):
                continue
            clips = _clips_in(seq_dir)
            if len(clips) >= 2:                  # need at least 2 clips to pair
                out.append({"clips": clips, "_sort_key": seq_dir})
    out.sort(key=lambda x: x["_sort_key"])
    _save_disk_cache(cache_path, out)
    print(f"[enum-cache] paired_uniform '{root}'{suffix}: scanned {len(out)} seqs, wrote {cache_path}", flush=True)
    return out


# Image-sequence frame files accepted by frame-dir clips (DL3DV=png, MHW=jpg).
_IMG_EXTS = (".png", ".jpg", ".jpeg")


def _dir_is_frames(d: str) -> bool:
    """True if `d` is a directory containing >=1 image frame (png/jpg).
    Uses os.scandir + early-return so it costs ~1 dir entry, NOT a full listdir
    of a 300-frame scene dir — critical for MHW (2766 scene dirs); a full-listdir
    check × 8 DDP ranks was a gpfs metadata storm that hung dataset startup."""
    try:
        with os.scandir(d) as it:
            for e in it:
                if e.name.lower().endswith(_IMG_EXTS):
                    return True
    except OSError:
        pass
    return False


def _slice_any(pth, num_frames, start, skip, resolution, total_frames=None, head_skip=0,
               crop_right_frac=0.0):
    """Load a clip slice, auto-picking the reader: a DIRECTORY of image frames
    (MHW jpg / DL3DV png) → load_frames_slice; an .mp4 FILE → load_video_slice.
    Identical signature/contract, so paired loading works for frame-dir clips.
    crop_right_frac only applies to the frame-dir path (mp4 sources don't set it)."""
    if path.isdir(pth):
        return load_frames_slice(pth, num_frames, start, skip, resolution,
                                 total_frames=total_frames, head_skip=head_skip,
                                 crop_right_frac=crop_right_frac)
    return load_video_slice(pth, num_frames, start, skip, resolution,
                            total_frames=total_frames, head_skip=head_skip)


def _enumerate_frames(root: str) -> List[Dict]:
    """NeRF-style frame-folder enumeration (DL3DV layout).

    Each scene is `<root>/<hash>/images_8/frame_NNNNN.png` (preferred), with
    a `transforms.json` sibling.  We accept any of `images_8`/`images_4`/
    `images_2`/`images` (in that order — pick the first that exists with
    enough PNGs).

    Returns items of {frames_dir, n_frames, _sort_key}.
    """
    cache_path = path.join(root, _FRAMES_CACHE_NAME)
    cached = _load_disk_cache(cache_path)
    if cached is not None and isinstance(cached, list):
        print(f"[enum-cache] frames '{root}': loaded {len(cached)} scenes from {cache_path}", flush=True)
        return cached
    out = []
    for d in sorted(listdir(root)):
        scene_dir = path.join(root, d)
        if not path.isdir(scene_dir) or d.startswith("."):
            continue
        for sub in _FRAMES_SUBDIR_CANDIDATES:
            frames_dir = path.join(scene_dir, sub)
            if not path.isdir(frames_dir):
                continue
            pngs = [f for f in listdir(frames_dir) if f.lower().endswith(_IMG_EXTS)]
            if len(pngs) >= 8:                                    # need some headroom for stride
                out.append({"frames_dir": frames_dir, "n_frames": len(pngs),
                            "_sort_key": scene_dir})
                break
    _save_disk_cache(cache_path, out)
    print(f"[enum-cache] frames '{root}': scanned {len(out)} scenes, wrote {cache_path}", flush=True)
    return out


def _enumerate_single(root: str) -> List[str]:
    cache_path = path.join(root, _SINGLE_CACHE_NAME)
    cached = _load_disk_cache(cache_path)
    if cached is not None and isinstance(cached, list):
        print(f"[enum-cache] single '{root}': loaded {len(cached)} mp4s from {cache_path}", flush=True)
        return cached
    out = []
    for f in sorted(listdir(root)):
        fp = path.join(root, f)
        if path.isfile(fp) and f.lower().endswith(".mp4"):
            out.append(fp)
        elif path.isdir(fp):
            for ff in sorted(listdir(fp)):
                if ff.lower().endswith(".mp4"):
                    out.append(path.join(fp, ff))
    _save_disk_cache(cache_path, out)
    print(f"[enum-cache] single '{root}': scanned {len(out)} mp4s, wrote {cache_path}", flush=True)
    return out


# ------------------------------ video loading ------------------------------


def load_video_slice(
        video_path: str,
        num_frames: int,
        start_frame: int,
        frame_skip: int,
        resolution: Union[int, List[int]],
        total_frames: Optional[int] = None,
        head_skip: int = 0,
) -> np.ndarray:
    """Load num_frames frames starting at start_frame with given stride.
    Returns (T, resolution, resolution, 3) uint8 numpy, square-cropped + resized.

    `head_skip` shifts every read index forward by this many frames, so the
    first `head_skip` frames of the file are never returned. SPEAR/UE renders
    emit a spawn/warm-up frame 0 (camera+character not yet settled) that is
    discontinuous with frame 1+ (measured |Δ| frame0→1 ≈ 37 vs ≈ 4 for normal
    motion); setting head_skip=1 on those sources drops it for both training
    (i2v first-frame condition) and inference viz.

    Decord-based: batched index read (decord.VideoReader.get_batch) avoids
    cv2's seek-and-read-N-times pattern that dominated dataloader time.
    Frame loading drops 2-3× vs cv2 + cv.resize INTER_AREA per frame.
    """
    vr = decord.VideoReader(video_path, num_threads=1)
    n_avail = total_frames if (total_frames is not None and total_frames > 0) else len(vr)
    need = num_frames * frame_skip

    # Strided indices, clamped to valid range (last-frame repeat for short videos).
    # head_skip offsets past the bad warm-up frame(s) at the start of the file.
    raw_idx = [start_frame + head_skip + i for i in range(need)]
    indices = [min(i, n_avail - 1) for i in raw_idx[::frame_skip]]   # length == num_frames

    # Single batched read — much faster than cv2 seek+read loop
    frames = vr.get_batch(indices).asnumpy()                         # (num_frames, H, W, 3) uint8
    del vr

    # Crop+resize. resolution int → center-SQUARE-crop + resize (res,res) [legacy].
    # [H,W] → center-crop to the H:W aspect (no squish) + resize to (W,H) [rectangular].
    if isinstance(resolution, int):
        out_h = out_w = resolution
    else:
        out_h, out_w = int(resolution[0]), int(resolution[1])
    h, w = frames.shape[1:3]
    if out_h == out_w:
        if h != w:
            side = min(h, w); top = (h - side) // 2; left = (w - side) // 2
            frames = frames[:, top:top + side, left:left + side]
    else:
        target_ar = out_w / out_h
        if w / h > target_ar:                       # too wide → crop width
            cw = int(round(h * target_ar)); left = (w - cw) // 2
            frames = frames[:, :, left:left + cw]
        else:                                       # too tall → crop height
            ch = int(round(w / target_ar)); top = (h - ch) // 2
            frames = frames[:, top:top + ch, :]

    if frames.shape[1] != out_h or frames.shape[2] != out_w:
        out = np.empty((num_frames, out_h, out_w, 3), dtype=np.uint8)
        for i in range(num_frames):
            out[i] = cv.resize(frames[i], (out_w, out_h), interpolation=cv.INTER_AREA)
        frames = out
    return frames


def load_frames_slice(
        frames_dir: str,
        num_frames: int,
        start_frame: int,
        frame_skip: int,
        resolution: Union[int, List[int]],
        total_frames: Optional[int] = None,
        head_skip: int = 0,
        crop_right_frac: float = 0.0,
) -> np.ndarray:
    """Load num_frames PNGs from `frames_dir` with the same shape contract as
    load_video_slice: returns (num_frames, resolution, resolution, 3) uint8.
    `head_skip` skips the first `head_skip` files (warm-up frames); see
    load_video_slice for rationale.
    `crop_right_frac` drops the rightmost fraction of each frame BEFORE the
    aspect crop (e.g. MHW imperfect render has a baked-in debug menu in the
    right ~18% -> crop_right_frac=0.18 removes it). All crop math flows from the
    (reduced) width, so nothing else changes.

    Filenames are sorted lexically (DL3DV uses zero-padded frame_NNNNN.png so
    lex sort == temporal order).  PIL load + cv2 resize -- fastest CPU path.
    """
    import os as _os
    files = sorted(f for f in _os.listdir(frames_dir) if f.lower().endswith(_IMG_EXTS))
    n_avail = len(files) if total_frames is None or total_frames <= 0 else min(total_frames, len(files))
    need = num_frames * frame_skip
    raw_idx = [start_frame + head_skip + i for i in range(need)]
    indices = [min(i, n_avail - 1) for i in raw_idx[::frame_skip]]   # length == num_frames

    # PIL → np.array.  All frames in a scene share the same shape (DL3DV), so
    # square-crop + resize once-per-frame is fine.
    from PIL import Image
    first = np.array(Image.open(path.join(frames_dir, files[indices[0]])).convert("RGB"))
    h, w = first.shape[:2]
    if crop_right_frac and crop_right_frac > 0.0:
        w = int(round(w * (1.0 - float(crop_right_frac))))   # drop right strip (baked-in UI); crop box below uses reduced w → excludes it
    if isinstance(resolution, int):
        out_h = out_w = resolution
    else:
        out_h, out_w = int(resolution[0]), int(resolution[1])
    if out_h == out_w:
        side = min(h, w); top = (h - side) // 2; left = (w - side) // 2; ch = cw = side
    else:
        target_ar = out_w / out_h
        if w / h > target_ar:                       # too wide → crop width
            cw = int(round(h * target_ar)); ch = h; left = (w - cw) // 2; top = 0
        else:                                       # too tall → crop height
            ch = int(round(w / target_ar)); cw = w; top = (h - ch) // 2; left = 0

    out = np.empty((num_frames, out_h, out_w, 3), dtype=np.uint8)
    for i, idx in enumerate(indices):
        img = np.array(Image.open(path.join(frames_dir, files[idx])).convert("RGB"))
        img = img[top:top + ch, left:left + cw]
        if img.shape[0] != out_h or img.shape[1] != out_w:
            img = cv.resize(img, (out_w, out_h), interpolation=cv.INTER_AREA)
        out[i] = img
    return out


# ------------------------------ dataset ------------------------------


class MultiSourceLAMDataset(Dataset):
    def __init__(
            self,
            sources: List[Dict],
            split: str = "train",
            val_ratio: float = 0.02,
            val_max_per_source: int = 100,
            samples_per_epoch: int = 1_000_000,
            num_frames: int = 16,
            resolution: Union[int, List[int]] = 256,
            color_aug: bool = True,
            frame_skip=1,
            force_self_pair_prob: float = 0.0,   # ABLATION (i)/(v): see _draw override
    ) -> None:
        super().__init__()
        assert split in ("train", "val")
        self.split = split
        self.force_self_pair_prob = float(force_self_pair_prob)
        if self.force_self_pair_prob > 0:
            print(f"[ABLATION] MultiSourceLAMDataset({split}): force_self_pair_prob={self.force_self_pair_prob}", flush=True)
        self.samples_per_epoch = samples_per_epoch
        self.num_frames = num_frames
        self.resolution = resolution
        self.color_aug = bool(color_aug) and split == "train"
        self.frame_skips = [frame_skip] if isinstance(frame_skip, int) else list(frame_skip)
        self._frame_count: Dict[str, int] = {}

        self.pools: List[Dict] = []
        for s in sources:
            name, root, mode = s["name"], s["root"], s.get("mode", "paired")
            # clip_prefix / nested participate in the in-memory cache key so two
            # sources sharing (mode, root) but different filters don't collide.
            pu_prefix = s.get("clip_prefix")
            pu_nested = bool(s.get("nested", False))
            pu_frames = bool(s.get("clips_are_frames", False))
            cache_key = (mode, root, pu_prefix, pu_nested, pu_frames)
            if cache_key in _ENUM_CACHE:
                items = list(_ENUM_CACHE[cache_key])            # shallow copy; items are split below
            else:
                if mode == "paired":
                    items = _enumerate_paired(root)
                    items.sort(key=lambda x: x["_sort_key"])
                elif mode == "paired_uniform":
                    items = _enumerate_paired_uniform(root, clip_prefix=pu_prefix, nested=pu_nested,
                                                      clips_are_frames=pu_frames)
                    items.sort(key=lambda x: x["_sort_key"])
                elif mode == "paired_meta_split":
                    items = _enumerate_paired_meta_split(
                        root,
                        target_key=s.get("meta_target_key", "body_mode"),
                        target_value=s.get("meta_target_value", "static"))
                    items.sort(key=lambda x: x["_sort_key"])
                elif mode == "single":
                    items = _enumerate_single(root)
                elif mode == "frames":
                    items = _enumerate_frames(root)
                    items.sort(key=lambda x: x["_sort_key"])
                else:
                    raise ValueError(f"[{name}] unknown mode '{mode}'")
                _ENUM_CACHE[cache_key] = list(items)
            if not items:
                raise RuntimeError(f"[{name}] no items found under {root}")

            # Deterministic split — first N items = val, rest = train.
            n_val = min(max(1, int(len(items) * val_ratio)), val_max_per_source)
            picked = items[:n_val] if split == "val" else items[n_val:]
            # Per-source frame_skip overrides global. Accept int or list.
            # frame_skip can be int (single value), list[int] (uniform pick),
            # or dict {value: weight} (weighted pick — useful when some
            # strides are 'rescue valves' that should fire rarely, e.g.
            # {2: 0.1, 4: 0.45, 5: 0.45} for 81-frame human clips where
            # skip=2 is sometimes needed for short clips but skip=5 is
            # preferred for visible motion).
            src_skip = s.get("frame_skip", None)
            pool_weights = None
            if src_skip is None:
                pool_skips = self.frame_skips
            elif isinstance(src_skip, int):
                pool_skips = [src_skip]
            elif isinstance(src_skip, dict):
                items_sorted = sorted(src_skip.items())
                pool_skips   = [int(k) for k, _ in items_sorted]
                pool_weights = [float(v) for _, v in items_sorted]
            else:
                pool_skips = list(src_skip)
            # source_eq_target_prob: probability that src == tgt for THIS source
            # (only used when mode == "paired"). Default 0.0 = always pick a
            # different scene (pure cross-view action-transfer).
            # Non-zero value pulls the LAM toward self-reconstruction — useful
            # for human sources where the LAM struggles to track motion across
            # camera viewpoints; let it learn within-view tracking first.
            seq_eq_prob = float(s.get("source_eq_target_prob", 0.0))
            # motion_category: (cam_active, dyn_active) for `single` mode pools.
            # `paired` mode IGNORES this and dispatches per-sample based on
            # which target was rolled — see __getitem__.
            # Single-mode defaults:
            #   motion_category: [1, 0]   # MiraData (camera-motion clips)
            #   motion_category: [0, 1]   # openx / TikTok (body-motion clips)
            mc_default = s.get("motion_category", [0, 1])
            # Paired pools: probability of rolling a `*_target.mp4` view.
            # 1.0 = tgt always = _target. Complement rolls a non-target scene
            # with src=tgt forced (the legacy v4 dual-purpose dispatch).
            p_target_static = float(s.get("p_target_static", 1.0))
            # mc_target / mc_non_target: mask category emitted on each branch.
            # Legacy defaults (smpl_dyn, AISTpp...): `_target` = static cam →
            # (0,1) body-only; non-target = moving cam → (1,1) joint.
            # For smpl_cam / maniskill_cam (NEW): `_target` = static *body* +
            # moving cam → (1,0) cam-only. Override via yaml:
            #     mc_target: [1, 0]
            mc_target     = tuple(s.get("mc_target",     [0, 1]))
            mc_non_target = tuple(s.get("mc_non_target", [1, 1]))
            self.pools.append({
                "name": name, "mode": mode, "items": picked,
                "root": root,                # used by MultiSourceWanDataset to find frame-count cache
                "weight": float(s.get("weight", 1.0)),
                "frame_skips": pool_skips,
                "frame_skip_weights": pool_weights,    # None = uniform
                "source_eq_target_prob": seq_eq_prob,
                "motion_category": tuple(mc_default),
                "p_target_static": p_target_static,
                "mc_target":     mc_target,
                "mc_non_target": mc_non_target,
                "tgt_pattern":   s.get("tgt_pattern"),  # paired_uniform: prefer clips whose basename contains this as tgt (e.g. "uni3c")
                "head_skip":     int(s.get("skip_head_frames", 0)),  # drop N warm-up frames at clip start (SPEAR/UE frame0 = spawn bad frame)
                "crop_right_frac": float(s.get("crop_right_frac", 0.0)),  # drop right strip (baked-in UI, e.g. MHW imperfect render debug menu)
            })
            eq_note = f"  src=tgt_prob={seq_eq_prob:.2f}" if seq_eq_prob > 0 else ""
            skip_note = f"={pool_skips}" if pool_weights is None else f"={dict(zip(pool_skips, pool_weights))}"
            print(f"[MultiSource {split:5s} '{name}' ({mode})] {len(picked)}/{len(items)} items  skips{skip_note}{eq_note}")

        total_w = sum(p["weight"] for p in self.pools) or 1.0
        self._weights = [p["weight"] / total_w for p in self.pools]

    def __len__(self) -> int:
        return self.samples_per_epoch

    def _frame_count_of(self, p: str) -> int:
        if p not in self._frame_count:
            if path.isdir(p):                       # frame-dir clip → count image files
                self._frame_count[p] = sum(
                    1 for f in listdir(p) if f.lower().endswith(_IMG_EXTS))
            else:                                   # mp4 clip
                cap = cv.VideoCapture(p)
                self._frame_count[p] = int(cap.get(cv.CAP_PROP_FRAME_COUNT))
                cap.release()
        return self._frame_count[p]

    def _pick_skip(self, total: int, skips: Optional[List[int]] = None,
                   weights: Optional[List[float]] = None) -> int:
        skips = skips if skips is not None else self.frame_skips
        # Filter to strides that fit the clip; carry weights along.
        valid = [(s, (weights[i] if weights else 1.0))
                 for i, s in enumerate(skips) if total >= self.num_frames * s]
        if not valid:
            return min(skips)
        skip_vals, skip_ws = zip(*valid)
        return choices(skip_vals, weights=skip_ws, k=1)[0]

    def _load_pair_frames(self, frames_dir: str, n_frames: int,
                          skips: Optional[List[int]] = None,
                          weights: Optional[List[float]] = None,
                          head_skip: int = 0) -> Tuple[np.ndarray, np.ndarray]:
        """Self-recon load for a PNG-sequence scene (src=tgt=frames_dir)."""
        avail = max(0, n_frames - head_skip)
        skip = self._pick_skip(avail, skips, weights)
        start = randint(0, max(0, avail - self.num_frames * skip))
        tgt = load_frames_slice(frames_dir, self.num_frames, start, skip,
                                self.resolution, total_frames=n_frames, head_skip=head_skip)
        return tgt.copy(), tgt

    def _load_pair(self, source_path: str, target_path: str,
                   skips: Optional[List[int]] = None,
                   weights: Optional[List[float]] = None,
                   head_skip: int = 0, crop_right_frac: float = 0.0) -> Tuple[np.ndarray, np.ndarray]:
        t_total = self._frame_count_of(target_path)
        s_total = self._frame_count_of(source_path) if source_path != target_path else t_total
        total = min(t_total, s_total) if (s_total > 0 and t_total > 0) else max(t_total, s_total)
        if total <= 0:
            raise RuntimeError(f"zero-length: {target_path}")
        avail = max(0, total - head_skip)        # exclude warm-up head frame(s) from the sampleable range
        skip = self._pick_skip(avail, skips, weights)
        start = randint(0, max(0, avail - self.num_frames * skip))
        tgt = _slice_any(target_path, self.num_frames, start, skip,
                         self.resolution, total_frames=t_total, head_skip=head_skip,
                         crop_right_frac=crop_right_frac)
        if source_path == target_path:
            src = tgt.copy()
        else:
            src = _slice_any(source_path, self.num_frames, start, skip,
                             self.resolution, total_frames=s_total, head_skip=head_skip,
                             crop_right_frac=crop_right_frac)
        return src, tgt

    def __getitem__(self, idx: int) -> Dict:
        fails = 0
        while True:
            pi = choices(range(len(self.pools)), weights=self._weights, k=1)[0]
            pool = self.pools[pi]
            try:
                if pool["mode"] == "paired":
                    seq = choice(pool["items"])
                    # Roll: `_target.mp4` clip (→ pool['mc_target']) vs.
                    # non-target clip (→ pool['mc_non_target'], src=tgt forced).
                    if random() < pool["p_target_static"]:
                        # mc_target path — tgt is a `_target` clip.
                        #   smpl_dyn (default): _target = static cam → (0,1)
                        #   smpl_cam / maniskill_cam: _target = static body → (1,0)
                        tgt_path = choice(seq["targets"])
                        if random() < pool.get("source_eq_target_prob", 0.0):
                            src_path = tgt_path
                        else:
                            # Prefer non-`_target` clips as src so encoder sees
                            # the moving/cam-perturbed view (informative) while
                            # decoder always reconstructs the canonical _target.
                            # Fall back to `scenes` if every clip is a _target.
                            src_pool = [p for p in seq["scenes"]
                                        if "_target" not in path.basename(p)]
                            if not src_pool:
                                src_pool = seq["scenes"]
                            src_path = choice(src_pool)
                        mc = pool["mc_target"]
                    else:
                        # mc_non_target path — pick a non-target clip as tgt;
                        # src=tgt forced. Used for v4-style (1,1) augmentation.
                        non_targets = [p for p in seq["scenes"]
                                       if "_target" not in path.basename(p)]
                        if not non_targets:
                            # Degenerate seq (only _target.mp4 exists) — fall
                            # back to the mc_target branch (self-recon).
                            tgt_path = choice(seq["targets"])
                            src_path = tgt_path
                            mc = pool["mc_target"]
                        else:
                            tgt_path = choice(non_targets)
                            src_path = tgt_path
                            mc = pool["mc_non_target"]
                elif pool["mode"] == "paired_uniform":
                    # Each seq has N clips (no _target/_non-target distinction).
                    # Sample 2 distinct clips → (src, tgt). Mask is the source-
                    # pool's `motion_category` (fixed for the whole pool):
                    #   smpl_cam_dyn, maniskill_cam_dyn, uni3c_paired → (1, 1)
                    #
                    # `tgt_pattern` (optional): substring match on basename. When
                    # set, any clip whose basename contains it is preferred as
                    # tgt (decoder reconstructs the high-quality view). Used for
                    # uni3c_paired so the realistic `uni3c.mp4` is tgt and the
                    # Blender renders feed in as src.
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
                        # `sample` returns 2 distinct elements without replacement.
                        src_path, tgt_path = sample(clips, 2)
                    else:
                        src_path = tgt_path = clips[0]
                    mc = pool["motion_category"]
                elif pool["mode"] == "paired_meta_split":
                    # Mirror of `paired`'s static-cam-target dispatch, but
                    # the target/scene split comes from meta.json (e.g.
                    # body_mode=='static' for smpl_cam / maniskill_cam):
                    #   tgt = clip with frozen body → decoder reconstructs
                    #         pure cam motion against still body
                    #   src = clip where body is moving (uncorrelated noise)
                    # Mask = pool['motion_category'] (typically (1, 0)).
                    seq = choice(pool["items"])
                    tgt_path = choice(seq["targets"])
                    src_path = choice(seq["scenes"])
                    mc = pool["motion_category"]
                elif pool["mode"] == "single":
                    video_path = choice(pool["items"])
                    src_path = tgt_path = video_path
                    mc = pool["motion_category"]
                else:  # mode == "frames" — NeRF-style PNG sequence (DL3DV)
                    item = choice(pool["items"])
                    src_path = tgt_path = item["frames_dir"]
                    mc = pool["motion_category"]
                    # Cache the total directly so _frame_count_of doesn't try cv2.
                    self._frame_count[src_path] = int(item["n_frames"])

                # ABLATION (i)/(v): global self-pair override — with prob p replace
                # the drawn (src, tgt) by (tgt, tgt). p=1.0 → pure self-reconstruction
                # training (x̃=x); 0<p<1 → self-pair ratio sweep. mc kept as drawn.
                # frames-mode untouched (already src=tgt by construction).
                if (self.force_self_pair_prob > 0.0 and pool["mode"] != "frames"
                        and random() < self.force_self_pair_prob):
                    src_path = tgt_path

                pool_head_skip = pool.get("head_skip", 0)
                pool_crop_rf = float(pool.get("crop_right_frac", 0.0))
                if pool["mode"] == "frames":
                    src, tgt = self._load_pair_frames(src_path, item["n_frames"],
                                                      skips=pool.get("frame_skips"),
                                                      weights=pool.get("frame_skip_weights"),
                                                      head_skip=pool_head_skip)
                else:
                    src, tgt = self._load_pair(src_path, tgt_path,
                                               skips=pool.get("frame_skips"),
                                               weights=pool.get("frame_skip_weights"),
                                               head_skip=pool_head_skip,
                                               crop_right_frac=pool_crop_rf)
                if self.color_aug:
                    src = np.clip(src.astype(np.int16) + int(np.random.randint(-25, 26)), 0, 255).astype(np.uint8)
                    tgt = np.clip(tgt.astype(np.int16) + int(np.random.randint(-25, 26)), 0, 255).astype(np.uint8)

                # 0-d ndarray (not bare np.float32) so numpy_collate stacks it
                # via np.stack into a (B,) ndarray, which on_before_batch_transfer
                # then turns into a torch tensor.
                m_cam = np.asarray(mc[0], dtype=np.float32)
                m_dyn = np.asarray(mc[1], dtype=np.float32)

                return {
                    "source_videos": src,
                    "target_videos": tgt,
                    "mask_cam": m_cam,
                    "mask_dyn": m_dyn,
                }
            except Exception as e:
                fails += 1
                if fails <= 3 or fails % 500 == 0:
                    print(f"[MultiSource fail#{fails} source={pool['name']}] "
                          f"{type(e).__name__}: {e}")
                if fails >= 5000:
                    raise RuntimeError(f"too many consecutive failures ({fails})")


def numpy_collate(batch):
    out = {}
    for k in batch[0]:
        v0 = batch[0][k]
        out[k] = np.stack([b[k] for b in batch], axis=0) if isinstance(v0, np.ndarray) else [b[k] for b in batch]
    return out


# ------------------------------ lightning wrapper ------------------------------


class MultiSourceLAMDataModule(LightningDataModule):
    """Build one train dataset (all sources mixed by weight) and one val dataset
    PER source (so Lightning logs per-source val metrics via dataloader_idx)."""

    def __init__(
            self,
            sources: List[Dict],
            val_ratio: float = 0.02,
            val_max_per_source: int = 100,
            samples_per_epoch: int = 1_000_000,
            val_samples_per_source: int = 200,
            num_frames: int = 16,
            resolution: Union[int, List[int]] = 256,
            color_aug: bool = True,
            frame_skip=1,
            batch_size: int = 8,
            num_workers: int = 16,
            force_self_pair_prob: float = 0.0,   # ABLATION (i)/(v): train-only self-pair override
    ) -> None:
        super().__init__()
        self.save_hyperparameters()
        self.train_ds: Optional[MultiSourceLAMDataset] = None
        self.val_datasets: List[MultiSourceLAMDataset] = []
        self.val_source_names: List[str] = []

    def setup(self, stage: Optional[str] = None) -> None:
        h = self.hparams
        common = dict(
            val_ratio=h.val_ratio, val_max_per_source=h.val_max_per_source,
            num_frames=h.num_frames, resolution=h.resolution,
            color_aug=h.color_aug, frame_skip=h.frame_skip,
        )
        # Train: all sources mixed (weights as configured)
        # ABLATION: force_self_pair_prob applies to TRAIN only — val keeps natural
        # cross-pairs, so a self-recon-trained LAM's val_loss directly exposes its
        # cross-pair transfer failure (free metric for ablation (i)).
        _fsp = float(getattr(h, "force_self_pair_prob", 0.0) or 0.0)
        self.train_ds = MultiSourceLAMDataset(sources=h.sources, split="train",
                                              samples_per_epoch=h.samples_per_epoch,
                                              force_self_pair_prob=_fsp, **common)
        # Val: one dataset per source → list of loaders. Enum cache makes rescans cheap.
        self.val_datasets, self.val_source_names = [], []
        for s in h.sources:
            single = [{**s, "weight": 1.0}]
            ds = MultiSourceLAMDataset(sources=single, split="val",
                                        samples_per_epoch=h.val_samples_per_source, **common)
            self.val_datasets.append(ds)
            self.val_source_names.append(s["name"])
        print(f"[MultiSourceLAMDataModule] val sources in order: {self.val_source_names}")

    def train_dataloader(self) -> DataLoader:
        h = self.hparams
        return DataLoader(self.train_ds, batch_size=h.batch_size, shuffle=True,
                          num_workers=h.num_workers, drop_last=True,
                          collate_fn=numpy_collate,
                          pin_memory=True,
                          prefetch_factor=4 if h.num_workers > 0 else None,
                          persistent_workers=h.num_workers > 0,
                          worker_init_fn=_silence_libav_worker_init)

    def val_dataloader(self) -> List[DataLoader]:
        h = self.hparams
        nw = max(1, h.num_workers // 2)
        # persistent_workers MUST be False here: val_dataloader returns a LIST of
        # ~17 per-source loaders. With persistent_workers=True, each loader's `nw`
        # workers stay alive after its one-shot iteration → they ACCUMULATE across
        # all 17 loaders (17*nw per rank), ×N ranks. On 8×H200 that's ~1088 worker
        # processes (each prefetching video) → host-RAM/PID OOM → the kernel reaps
        # training AND the bridge daemon mid-validation (observed: crash at val
        # DataLoader ~12, daemon killed). Persistent workers give no benefit here
        # (each val loader runs once), so disable → at most one loader's nw workers
        # live at a time. 1-GPU and 4-GPU val already pass; this makes 8-GPU safe too.
        kw = dict(batch_size=h.batch_size, shuffle=False, num_workers=nw, drop_last=False,
                  collate_fn=numpy_collate,
                  pin_memory=True,
                  prefetch_factor=2 if nw > 0 else None,
                  persistent_workers=False,
                  worker_init_fn=_silence_libav_worker_init)
        return [DataLoader(ds, **kw) for ds in self.val_datasets]
