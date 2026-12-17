<h1 align="center">
  <img src="assets/icon2.png" height="60" align="center" alt="" />&nbsp;ShadowDancer
</h1>

<p align="center"><b>Teaching Video World Models Any Action from a Video and Its Shadow</b></p>

<div align="center">

[![Website](https://img.shields.io/badge/Website-ShadowDancer-blue)](https://shadowdancer-1.github.io/)
[![arXiv](https://img.shields.io/badge/arXiv-2607.28362-red)](https://arxiv.org/abs/2607.28362)
[![HuggingFace Weights](https://img.shields.io/badge/🤗%20Weights-ShadowDancer-yellow)](https://huggingface.co/TmaKiss/ShadowDancer)
[![HuggingFace Dataset](https://img.shields.io/badge/🤗%20Dataset-ShadowDancer-green)](https://huggingface.co/datasets/TmaKiss/ShadowDancer-Dataset)

</div>

> #### [ShadowDancer: Teaching Video World Models Any Action by Learning Unified Dynamics Representations from a Video and Its Shadow](https://arxiv.org/abs/2607.28362)
>
> ##### [Jin Cao](https://jin-cao-tma.github.io/), Zian Meng, [Kaipeng Zhang](https://kpzhang93.github.io/)&dagger;  (&dagger; corresponding author)

<p align="center">
  <img src="assets/teaser.png" width="100%" alt="ShadowDancer teaser" />
</p>

ShadowDancer gives video world models **any-action, frame-level control** across diverse embodiments (human motion, first-person & third-person gaming, and robotics) by learning a unified Latent Action Model (Stage 1) and conditioning a bidirectional video world model on the extracted frame-level latent actions (Stage 2).

This repository releases the **480×720 bidirectional ShadowDancer** training & inference codebase, pretrained weights, and ready-to-run multi-embodiment examples.

---

## Installation

```bash
conda create -n shadowdancer python=3.10 -y
conda activate shadowdancer
pip install -r requirements.txt
```

> **Note:** `flash-attn` (optional, recommended for faster attention) and `ffmpeg` (for H.264 video saving) should be available in your environment.

---

## Download Pretrained Weights

1. **ShadowDancer checkpoints** (Stage 1 LAM + Stage 2 480×720 bidirectional world model) from [TmaKiss/ShadowDancer](https://huggingface.co/TmaKiss/ShadowDancer):

```bash
huggingface-cli download TmaKiss/ShadowDancer \
    lam_240x360.ckpt shadowdancer_480x720.pt \
    --local-dir checkpoints
```

2. **Base SkyReels-V2 I2V backbone** (provides the pretrained VAE, UMT5 text encoder, CLIP image encoder, and DiT architecture config):

```bash
huggingface-cli download Skywork/SkyReels-V2-I2V-1.3B-540P \
    --local-dir wan_models/SkyReels-V2-I2V-1.3B-540P
```

3. **SigLIP encoder** (`google/siglip-so400m-patch14-384`) is downloaded automatically by `transformers` on first run (or set `siglip_model_id` in `configs/shadowdancer_480x720.yaml` to a local path).

Expected directory layout:

```text
checkpoints/
├── lam_240x360.ckpt
└── shadowdancer_480x720.pt
wan_models/
└── SkyReels-V2-I2V-1.3B-540P/
```

---

## Inference

### Run the 4 Bundled Multi-Embodiment Examples

We include 4 ready-to-run examples under `examples/` covering four distinct embodiments:

| Example | Embodiment | Motion Routing (`mask_cam`, `mask_dyn`) |
|---|---|---|
| `examples/human_motion/` | Human motion (static camera) | `(0, 1)` |
| `examples/first_person_gaming/` | First-person gaming (camera + dynamics) | `(1, 1)` |
| `examples/third_person_gaming/` | Third-person action game (camera + dynamics) | `(1, 1)` |
| `examples/robotics/` | Robotic manipulation (static camera) | `(0, 1)` |

Run all 4 examples in one command (outputs side-by-side `source | target_gt | generated` videos under `outputs/examples/`):

```bash
python infer.py \
    --config configs/shadowdancer_480x720.yaml \
    --ckpt checkpoints/shadowdancer_480x720.pt \
    --pairs_file examples/pairs.txt \
    --output_dir outputs/examples \
    --num_steps 30 \
    --guidance_scale 5.0 \
    --fps 15
```

### Single-Pair Inference (Target Image or Video)

You can transfer actions from any source video onto either a **single target first-frame image** (`.png`/`.jpg`) or a **target video** (`.mp4`):

```bash
python infer.py \
    --config configs/shadowdancer_480x720.yaml \
    --ckpt checkpoints/shadowdancer_480x720.pt \
    --source_video examples/robotics/source.mp4 \
    --target examples/robotics/target_first_frame.png \
    --mask_cam 0 --mask_dyn 1 \
    --output outputs/robotics_from_image.mp4
```

- Use `--mask_cam 0 --mask_dyn 1` for static-camera object/body dynamics, `--mask_cam 1 --mask_dyn 0` for camera-only motion, and `--mask_cam 1 --mask_dyn 1` for joint camera + scene dynamics.
- Add `--no_panel` to save only the generated video without the side-by-side comparison.
- The released 480×720 checkpoint is trained at **81 frames** (21 latent frames), which is the default setting in `configs/shadowdancer_480x720.yaml`.

---

## Training Data

Our paired multi-embodiment training datasets are publicly released on Hugging Face:

### ShadowDancer Paired Datasets

| Dataset | Embodiment | Motion Type `(mask_cam, mask_dyn)` | Size | Download |
|---|---|---|---|---|
| `smpl_dyn_high_reso` | Human motion (SMPL, static camera) | `(0, 1)` | 2.42 GB | [TmaKiss/ShadowDancer-Dataset](https://huggingface.co/datasets/TmaKiss/ShadowDancer-Dataset) |
| `smpl_cam_high_reso` | Human motion (SMPL, camera motion) | `(1, 0)` | 5.70 GB | [TmaKiss/ShadowDancer-Dataset](https://huggingface.co/datasets/TmaKiss/ShadowDancer-Dataset) |
| `smpl_cam_dyn_high_reso` | Human motion (SMPL, camera + dynamics) | `(1, 1)` | 5.10 GB | [TmaKiss/ShadowDancer-Dataset](https://huggingface.co/datasets/TmaKiss/ShadowDancer-Dataset) |
| `maniskill_dyn_high_reso` | Robotic manipulation (ManiSkill, static camera) | `(0, 1)` | 3.52 GB | [TmaKiss/ShadowDancer-Dataset](https://huggingface.co/datasets/TmaKiss/ShadowDancer-Dataset) |
| `maniskill_cam_high_reso` | Robotic manipulation (ManiSkill, camera motion) | `(1, 0)` | 6.63 GB | [TmaKiss/ShadowDancer-Dataset](https://huggingface.co/datasets/TmaKiss/ShadowDancer-Dataset) |
| `maniskill_cam_dyn_high_reso` | Robotic manipulation (ManiSkill, camera + dynamics) | `(1, 1)` | 5.95 GB | [TmaKiss/ShadowDancer-Dataset](https://huggingface.co/datasets/TmaKiss/ShadowDancer-Dataset) |
| `uni3c_paired_v2_intense` | Blender human paired videos | `(1, 1)` | 2.21 GB | [TmaKiss/ShadowDancer-Dataset](https://huggingface.co/datasets/TmaKiss/ShadowDancer-Dataset) |
| `gt_high` | GTA first-person paired videos | `(1, 1)` | 8.7 GB | [TmaKiss/gt_high](https://huggingface.co/datasets/TmaKiss/gt_high) |
| `cp_high` | Cyberpunk paired videos | `(1, 1)` | 37 GB | [TmaKiss/cp_high](https://huggingface.co/datasets/TmaKiss/cp_high) |

Download and extract into `data/`:

```bash
# 1. Core paired archives (SMPL + ManiSkill + Uni3C)
huggingface-cli download TmaKiss/ShadowDancer-Dataset --repo-type dataset --local-dir data
cd data && for f in *.tar; do tar -xf "$f"; done && cd ..

# 2. First-person gaming paired datasets (GTA + Cyberpunk)
huggingface-cli download TmaKiss/gt_high --repo-type dataset --local-dir data/gt_high
huggingface-cli download TmaKiss/cp_high --repo-type dataset --local-dir data/cp_high
```

### Public Third-Party Datasets

Training also incorporates single-video clips from public datasets:
- **Open X-Embodiment**: [robotics-transformer-x.github.io](https://robotics-transformer-x.github.io/)
- **DL3DV-10K**: [DL3DV/DL3DV-10K](https://huggingface.co/datasets/DL3DV/DL3DV-10K)
- **MiraData**: [TencentARC/MiraData](https://huggingface.co/datasets/TencentARC/MiraData)

---

## Training

ShadowDancer trains in two stages:

### Stage 1: Latent Action Model (LAM)

Download the datasets into `data/` (and set your V-JEPA 2 checkpoint path in `configs/lam_240x360.yaml`), then launch PyTorch Lightning DDP training:

```bash
python -m lam.main fit \
    --model-type lam_align \
    --config configs/lam_240x360.yaml
```

### Stage 2: Bidirectional Action-Conditioned Video World Model (480×720)

Ensure `data/` and `lam_ckpt` in `configs/shadowdancer_480x720.yaml` are set, then launch FSDP multi-GPU training:

```bash
torchrun --nproc_per_node=8 train.py \
    --config_path configs/shadowdancer_480x720.yaml \
    --logdir runs/shadowdancer_480x720 \
    --disable-wandb
```

You can override any YAML key from the command line, e.g., `batch_size=2 lr=5e-5 video_num_training_frames=49`.

---

## Citation

```bibtex
@misc{cao2026shadow,
  title={ShadowDancer: Teaching Video World Models Any Action by Learning Unified Dynamics Representations from a Video and Its Shadow},
  author={Jin Cao and Zian Meng and Kaipeng Zhang},
  year={2026},
  eprint={2607.28362},
  archivePrefix={arXiv},
  primaryClass={cs.CV},
  url={https://arxiv.org/abs/2607.28362},
}
```
