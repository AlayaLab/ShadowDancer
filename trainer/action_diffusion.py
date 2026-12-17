import gc
import logging
from contextlib import nullcontext

import numpy as np
from tqdm import tqdm

from model.action_diffusion import BidirectionalActionDiffusion
from utils.toreba_dataset import (
    TorebaWanDataset, MultiSourceWanDataset, MultiShotStitchedDataset,
    cycle, numpy_collate, batch_to_device_float,
)
from utils.misc import set_seed
# Reuse viz helpers from utils.infer_utils: save_h264, tensor_to_uint8, run_inference.
# They're pure functions (no top-level side effects beyond imports).
from utils.infer_utils import save_h264, tensor_to_uint8, run_inference
import torch.distributed as dist
from omegaconf import OmegaConf
import torch
import wandb
import time
import os

from utils.distributed import EMA_FSDP, barrier, fsdp_wrap, fsdp_state_dict, launch_distributed_job


class Trainer:
    def __init__(self, config):
        self.config = config
        self.step = 0

        # Step 1: Initialize the distributed training environment (rank, seed, dtype, logging etc.)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

        launch_distributed_job()
        global_rank = dist.get_rank()

        self.dtype = torch.bfloat16 if config.mixed_precision else torch.float32
        self.device = torch.cuda.current_device()
        self.is_main_process = global_rank == 0
        self.causal = config.causal
        self.disable_wandb = config.disable_wandb

        # use a random seed for the training
        if config.seed == 0:
            random_seed = torch.randint(0, 10000000, (1,), device=self.device)
            dist.broadcast(random_seed, src=0)
            config.seed = random_seed.item()

        set_seed(config.seed + global_rank)

        if self.is_main_process and not self.disable_wandb:
            wandb.login(host=config.wandb_host, key=config.wandb_key)
            wandb.init(
                config=OmegaConf.to_container(config, resolve=True),
                name=config.config_name,
                mode="online",
                entity=config.wandb_entity,
                project=config.wandb_project,
                dir=config.wandb_save_dir
            )

        self.output_path = config.logdir

        # Step 2: Initialize the model and optimizer.
        # `use_infinite_ar: true` selects the causal AR (LongLive-style infinite
        # streaming) model in model_inf/; default keeps the bidirectional model
        # bit-identical (production unchanged).
        if getattr(config, "use_infinite_ar", False):
            # `backbone: wan5b` → Wan2.2-TI2V-5B engine (LongLive vendored);
            # default `ar_1p3b` → the 1.3B SkyReels AR model. Both reuse the same
            # conditioning + paired-training path.
            if getattr(config, "backbone", "ar_1p3b") == "wan5b":
                from model_inf.action_diffusion_5b import CausalActionDiffusion5B
                print("[trainer] use_infinite_ar + backbone=wan5b → CausalActionDiffusion5B", flush=True)
                self.model = CausalActionDiffusion5B(config, device=self.device)
            else:
                from model_inf.action_diffusion import CausalActionDiffusion
                print("[trainer] use_infinite_ar=True → CausalActionDiffusion (model_inf 1.3B)", flush=True)
                self.model = CausalActionDiffusion(config, device=self.device)
        else:
            self.model = BidirectionalActionDiffusion(config, device=self.device)
        # min_num_params=2e9 (> total 1.56B) → size_based auto_wrap_policy
        # wraps NO inner module; the entire generator becomes one outer
        # FSDP unit / one flat_param. Required workaround for a PyTorch FSDP
        # bug where summon_full_params (and state_dict_type/get_model_state_dict)
        # silently return INIT values for params held by NESTED FSDP units
        # under use_orig_params=True + mixed_precision=True. Empirically
        # verified: with default 5e7 each ~77M Wan block became its own FSDP
        # unit and 960/986 saved keys were stuck at init across training
        # steps. Single outer unit memory peak is ~2.6GB bf16 all-gather,
        # easily fits on 48GB.
        # 1.3B: whole generator = one flat FSDP unit (min_num_params=2e9) for
        # state_dict correctness. 5B: that flat_param is ~5B → an ~18GB
        # flatten-cat alloc that OOMs; use size-based per-block wrapping instead
        # (state_dict-correctness flat unit only matters for ckpt save; the smoke
        # is NO_SAVE). Gate on `flat_generator_fsdp` (default: True for 1.3B).
        _flat_gen = bool(getattr(config, "flat_generator_fsdp",
                                 getattr(config, "backbone", "ar_1p3b") != "wan5b"))
        _gen_extra = {"min_num_params": int(2e9)} if _flat_gen else {}
        self.model.generator = fsdp_wrap(
            self.model.generator,
            sharding_strategy=config.sharding_strategy,
            mixed_precision=config.mixed_precision,
            wrap_strategy=config.generator_fsdp_wrap_strategy,
            **_gen_extra,
        )

        self.model.text_encoder = fsdp_wrap(
            self.model.text_encoder,
            sharding_strategy=config.sharding_strategy,
            mixed_precision=config.mixed_precision,
            wrap_strategy=config.text_encoder_fsdp_wrap_strategy,
            # 5B umt5 is ~11GB — CPU-offload it (used once/step) to free GPU.
            cpu_offload=(getattr(config, "backbone", "ar_1p3b") == "wan5b"),
        )

        _enc_dtype = torch.bfloat16 if config.mixed_precision else torch.float32
        if not config.no_visualize or config.load_raw_video:
            self.model.vae = self.model.vae.to(device=self.device, dtype=_enc_dtype)
        # Frozen LAM + CLIP encoders need to move to GPU too (Self-Forcing base only moved VAE).
        # LAM was trained in fp32 — keep fp32 to avoid dtype incompatibilities inside AdaWorld LAM blocks.
        self.model.lam = self.model.lam.to(device=self.device, dtype=torch.float32)
        if self.model.clip is not None:
            self.model.clip.model = self.model.clip.model.to(device=self.device, dtype=_enc_dtype)
        # SigLIP: frozen encoder in _enc_dtype, trainable projector follows generator dtype.
        if self.model.siglip_enc is not None:
            self.model.siglip_enc = self.model.siglip_enc.to(device=self.device, dtype=_enc_dtype)
            self.model.siglip_proj = self.model.siglip_proj.to(device=self.device, dtype=torch.float32)

        # siglip_proj lives at self.model.siglip_proj (sibling of generator), so its
        # params must be added explicitly — generator.parameters() does not include them.
        _opt_params = [p for p in self.model.generator.parameters() if p.requires_grad]
        if self.model.siglip_proj is not None:
            _opt_params += [p for p in self.model.siglip_proj.parameters() if p.requires_grad]
        self.generator_optimizer = torch.optim.AdamW(
            _opt_params,
            lr=config.lr,
            betas=(config.beta1, config.beta2),
            weight_decay=config.weight_decay
        )

        # Step 3: Initialize the dataloader.
        # Two modes:
        #   (a) Multi-source: yaml has `sources: [...]` → MultiSourceWanDataset
        #       (paired ManiSkill + N openx subsets, val held out via val_ratio).
        #   (b) Legacy single-source: yaml has `data_root: ...` → TorebaWanDataset
        #       (paired ManiSkill only, val held out via last N seq_* dirs).
        sources_cfg = getattr(config, "sources", None)
        # OmegaConf ListConfig → resolve to plain list of dicts so dataset gets dicts not DictConfig
        if sources_cfg is not None:
            try:
                from omegaconf import OmegaConf as _OC
                sources_cfg = _OC.to_container(sources_cfg, resolve=True)
            except Exception:
                pass

        if sources_cfg:
            self.val_seq_names = []   # not used in multi-source mode
            dataset = MultiSourceWanDataset(
                sources=sources_cfg,
                split="train",
                val_ratio=getattr(config, "val_ratio", 0.02),
                val_max_per_source=getattr(config, "val_max_per_source", 100),
                samples_per_epoch=getattr(config, "samples_per_epoch", 100000),
                num_frames=config.video_num_training_frames,
                resolution=config.resolution,
                frame_skip=getattr(config, "frame_skip", 1),
                min_real_frames=getattr(config, "min_real_frames", 60),
                prompt=getattr(config, "prompt", "a robot arm manipulating objects on a table"),
                source_eq_target_only=getattr(config, "source_eq_target_only", True),
                no_inflate=getattr(config, "no_inflate", False),
                dynamic_min_frames=getattr(config, "dynamic_min_frames", False),
                dynamic_floor_frames=getattr(config, "dynamic_floor_frames", 81),
                overfit_single=getattr(config, "overfit_single", False),
                overfit_n=getattr(config, "overfit_n", 0),
            )
        else:
            # Pick N sequences to hold out for viz-time val, deterministic (last N sorted).
            # These are excluded from training data so viz can show "did the model
            # generalize" — train viz vs val viz at each viz step.
            self.val_seq_names = list(getattr(config, "val_sequences", []) or [])
            if not self.val_seq_names:
                n_val = int(getattr(config, "n_val_sequences", 20))
                if n_val > 0:
                    all_seqs = sorted(d for d in os.listdir(config.data_root)
                                      if d.startswith("seq_") and
                                      os.path.isdir(os.path.join(config.data_root, d)))
                    self.val_seq_names = all_seqs[-n_val:] if all_seqs else []

            dataset = TorebaWanDataset(
                data_root=config.data_root,
                num_frames=config.video_num_training_frames,
                resolution=config.resolution,
                samples_per_epoch=getattr(config, "samples_per_epoch", 100000),
                frame_skip=getattr(config, "frame_skip", [4]),
                sequences_whitelist=getattr(config, "sequences_whitelist", None),
                sequences_blacklist=self.val_seq_names,    # hold out for val viz
                source_eq_target_only=getattr(config, "source_eq_target_only", False),
            )
        # AR-long opt-in: wrap dataset with MultiShotStitchedDataset so each
        # __getitem__ concatenates `shots_per_sample` independent clips into
        # one multi-shot pseudo-long-video (the trainer for AR-long sees
        # chunk-boundary cuts during teacher-forcing). Default off → existing
        # single-clip behaviour preserved bit-identical.
        if bool(getattr(config, "use_ar_long", False)) and \
                int(getattr(config, "shots_per_sample", 1)) > 1 and \
                isinstance(dataset, MultiSourceWanDataset):
            shots = int(getattr(config, "shots_per_sample", 4))
            dataset = MultiShotStitchedDataset(dataset, shots_per_sample=shots)
            if dist.get_rank() == 0:
                print(f"[AR-long] MultiShotStitchedDataset wrapping enabled, "
                      f"shots_per_sample={shots}")

        sampler = torch.utils.data.distributed.DistributedSampler(
            dataset, shuffle=True, drop_last=True)
        # numpy collate + uint8 returns: multi-worker parallelism without /dev/shm.
        _nw = getattr(config, "num_workers", 4)
        # MultiSourceWanDataset is heavier per __getitem__ than LAM dataset
        # (81 frames vs 16, multi-source pick, inflate logic, bridge retries).
        # pin_memory + prefetch_factor=4 keep the GPU fed; same combo brought
        # LAM training from "GPU 0% sometimes" to >90% util.
        dataloader = torch.utils.data.DataLoader(
            dataset,
            batch_size=config.batch_size,
            sampler=sampler,
            num_workers=_nw,
            collate_fn=numpy_collate,
            pin_memory=True,
            prefetch_factor=4 if _nw > 0 else None,
            persistent_workers=(_nw > 0),
        )

        if dist.get_rank() == 0:
            print("DATASET SIZE %d" % len(dataset))
        self.steps_per_epoch = len(dataloader)       # for tqdm epoch progress
        self.dataloader = cycle(dataloader)

        # Viz config — run periodic inference during training; rank-0 writes mp4 side-by-side (gt | gen)
        self.viz_every = int(getattr(config, "viz_every", 500))
        self.viz_num_inference_steps = int(getattr(config, "viz_num_inference_steps", 30))
        self.viz_dir = getattr(config, "viz_dir", None) or os.path.join(self.output_path or ".", "viz")
        # viz batch = [train_sample, val_sample] — checks train-set reconstruction AND
        # held-out generalization in one forward. Both cached after first viz call.
        self._viz_batch = None     # lazy-init (batch of 2: train + val)
        self._train_dataset = dataset   # for lazy viz sampling
        # `self._val_datasets` is a list of (tag, dataset) pairs — one viz
        # mp4 written per pair, each named `sbs_val_<tag>_step*.mp4`.
        self._val_datasets = []
        self._val_dataset = None    # back-compat: legacy code may still reference it
        if sources_cfg:
            # Three viz val streams so each domain is visible separately:
            #   "robot"  → robotic paired sources (maniskill, …)
            #   "human"  → human paired sources (smplx, mixamo, aist, tiktok, …)
            #   "single" → all single-mode sources (openx mix)
            _HUMAN_KEYWORDS = ("smplx", "mixamo", "aist", "tiktok", "human")

            def _is_human(s):
                n = s.get("name", "").lower()
                return any(k in n for k in _HUMAN_KEYWORDS)

            common_kwargs = dict(
                split="val",
                val_ratio=getattr(config, "val_ratio", 0.02),
                val_max_per_source=getattr(config, "val_max_per_source", 100),
                samples_per_epoch=1,
                num_frames=config.video_num_training_frames,
                resolution=config.resolution,
                frame_skip=getattr(config, "frame_skip", 1),
                min_real_frames=getattr(config, "min_real_frames", 60),
                prompt=getattr(config, "prompt", "a robot arm manipulating objects on a table"),
                source_eq_target_only=getattr(config, "source_eq_target_only", True),
                dynamic_min_frames=getattr(config, "dynamic_min_frames", False),
                dynamic_floor_frames=getattr(config, "dynamic_floor_frames", 81),
            )

            robot_paired  = [s for s in sources_cfg if s.get("mode") == "paired" and not _is_human(s)]
            human_sources = [s for s in sources_cfg if _is_human(s)]
            single_other  = [s for s in sources_cfg if s.get("mode") != "paired" and not _is_human(s)]

            if robot_paired:
                self._val_datasets.append(("robot", MultiSourceWanDataset(sources=robot_paired, **common_kwargs)))
            if human_sources:
                self._val_datasets.append(("human", MultiSourceWanDataset(sources=human_sources, **common_kwargs)))
            if single_other:
                self._val_datasets.append(("single", MultiSourceWanDataset(sources=single_other, **common_kwargs)))

            # Fallback if everything matched nothing
            if not self._val_datasets:
                self._val_datasets.append(("val", MultiSourceWanDataset(sources=sources_cfg, **common_kwargs)))

            self._val_dataset = self._val_datasets[0][1]   # legacy alias

            if dist.get_rank() == 0:
                for tag, ds in self._val_datasets:
                    n = sum(len(p["items"]) for p in ds.pools)
                    src_names = [p["name"] for p in ds.pools]
                    print(f"[val] viz '{tag}' pool: {n} items from {src_names}",
                          flush=True)
        elif self.val_seq_names:
            self._val_dataset = TorebaWanDataset(
                data_root=config.data_root,
                num_frames=config.video_num_training_frames,
                resolution=config.resolution,
                samples_per_epoch=1,
                frame_skip=getattr(config, "frame_skip", [4]),
                sequences_whitelist=self.val_seq_names,
                source_eq_target_only=getattr(config, "source_eq_target_only", False),
            )
            if dist.get_rank() == 0:
                print(f"[val] {len(self._val_dataset.sequences)} held-out sequences "
                      f"({self.val_seq_names[0]} .. {self.val_seq_names[-1]})", flush=True)

        ##############################################################################################################
        # 6. Set up EMA parameter containers
        rename_param = (
            lambda name: name.replace("_fsdp_wrapped_module.", "")
            .replace("_checkpoint_wrapped_module.", "")
            .replace("_orig_mod.", "")
        )
        self.name_to_trainable_params = {}
        for n, p in self.model.generator.named_parameters():
            if not p.requires_grad:
                continue

            renamed_n = rename_param(n)
            self.name_to_trainable_params[renamed_n] = p
        ema_weight = config.ema_weight
        self.generator_ema = None
        if (ema_weight is not None) and (ema_weight > 0.0):
            print(f"Setting up EMA with weight {ema_weight}")
            self.generator_ema = EMA_FSDP(self.model.generator, decay=ema_weight)

        ##############################################################################################################
        # 7. (If resuming) Load the model and optimizer, lr_scheduler, ema's statedicts
        if getattr(config, "generator_ckpt", False):
            print(f"Loading pretrained generator from {config.generator_ckpt}", flush=True)
            state_dict = torch.load(config.generator_ckpt, map_location="cpu")
            if "generator" in state_dict:
                state_dict = state_dict["generator"]
            elif "model" in state_dict:
                state_dict = state_dict["model"]
            # FSDP-wrapped load: must use FULL_STATE_DICT context so each rank
            # scatters its shard of the full state dict. Without context, FSDP
            # may hang or load incorrectly. rank0_only=False so all ranks see
            # the full dict (broadcast inside FSDP).
            from torch.distributed.fsdp import (
                FullyShardedDataParallel as _FSDP, StateDictType, FullStateDictConfig)
            cfg = FullStateDictConfig(offload_to_cpu=False, rank0_only=False)
            # Phase 2: if the ckpt has a 36-ch patch_embedding but the model
            # expects 56ch (use_source_cond=True), zero-pad the weight so that
            # strict=True still passes and the source channels start at zero.
            use_source_cond = getattr(config, "use_source_cond", False)
            _pe_key = "model.patch_embedding.weight"
            if use_source_cond and _pe_key in state_dict:
                ckpt_w  = state_dict[_pe_key]          # [dim, 36, 1, 2, 2]
                # NOTE: read in_channels from the Conv3d attribute, NOT
                # `.weight.shape[1]` — by here the generator is already
                # FSDP-wrapped (line ~102), so `.weight` is a flattened 1-D
                # FlatParameter and `.shape[1]` would IndexError. `.in_channels`
                # is a plain int set at construction, unaffected by sharding.
                model_in = self.model.generator.model.patch_embedding.in_channels   # 56
                if ckpt_w.shape[1] < model_in:
                    pad = torch.zeros(ckpt_w.shape[0], model_in - ckpt_w.shape[1],
                                      *ckpt_w.shape[2:], dtype=ckpt_w.dtype)
                    state_dict[_pe_key] = torch.cat([ckpt_w, pad], dim=1)
                    print(f"[load] patch_embedding: padded {ckpt_w.shape[1]}ch "
                          f"→ {model_in}ch (source_cond zero-init)", flush=True)

            # Strict mode: False when use_siglip=True (new siglip params missing
            # from old ckpt is fine — they keep their zero init).
            use_siglip = getattr(config, "use_siglip", False)
            strict = not use_siglip
            with _FSDP.state_dict_type(self.model.generator, StateDictType.FULL_STATE_DICT, cfg):
                missing, unexpected = self.model.generator.load_state_dict(state_dict, strict=strict)
            if missing or unexpected:
                print(f"[load] generator_ckpt: missing={len(missing)} unexpected={len(unexpected)}", flush=True)
                if missing:
                    print(f"[load]   first missing: {missing[:3]}", flush=True)
                if unexpected:
                    print(f"[load]   first unexpected: {unexpected[:3]}", flush=True)

        ##############################################################################################################

        # Let's delete EMA params for early steps to save some computes at training and inference
        if self.step < config.ema_start_step:
            self.generator_ema = None

        self.max_grad_norm = 10.0
        self.previous_time = None

    def save(self):
        print("Start gathering distributed model states...")
        generator_state_dict = fsdp_state_dict(
            self.model.generator)

        # EMA may be None (disabled, pre-start-step, or sticky-disabled after a
        # prior failure). Wrap state_dict() in try/except so a broken EMA doesn't
        # kill ckpt saves — training and the generator ckpt always go through.
        ema_sd = None
        if self.generator_ema is not None and self.config.ema_start_step < self.step:
            try:
                ema_sd = self.generator_ema.state_dict()
            except Exception as _e:
                if self.is_main_process:
                    print(f"[ema] state_dict failed at step {self.step}: "
                          f"{type(_e).__name__}: {_e} — saving generator only, "
                          f"disabling EMA", flush=True)
                self.generator_ema = None
                self._ema_disabled = True
        if ema_sd is not None:
            state_dict = {"generator": generator_state_dict, "generator_ema": ema_sd}
        else:
            state_dict = {"generator": generator_state_dict}

        if self.is_main_process:
            os.makedirs(os.path.join(self.output_path,
                        f"checkpoint_model_{self.step:06d}"), exist_ok=True)
            torch.save(state_dict, os.path.join(self.output_path,
                       f"checkpoint_model_{self.step:06d}", "model.pt"))
            print("Model saved to", os.path.join(self.output_path,
                  f"checkpoint_model_{self.step:06d}", "model.pt"))

    def _verify_save_integrity(self):
        """At step 3, reload just-saved ckpt and step-0 ckpt and confirm that
        the 960 transformer block params actually differ — i.e. that
        fsdp_state_dict captured the trained weights, not the init weights.

        Background: with use_orig_params=True + mixed_precision=True + the
        size-based auto-wrap policy that doesn't wrap inner blocks (each Wan
        block ~43M < default 5e7 threshold, so the entire 1.3B body becomes
        one outer flat_param), both `state_dict_type(FULL_STATE_DICT) +
        state_dict()` and `get_model_state_dict` silently return stale init
        weights for params not behind a nested FSDP unit. Empirically: only
        26/986 keys move between step 0 and step 300 ckpts. The fix in
        distributed.py:fsdp_state_dict uses summon_full_params. This sanity
        check guarantees the fix works on this run before we burn 8 GPUs for
        hours producing more broken ckpts.
        """
        ck0_path = os.path.join(self.output_path, "checkpoint_model_000000", "model.pt")
        ckN_path = os.path.join(self.output_path, f"checkpoint_model_{self.step:06d}", "model.pt")
        if not os.path.exists(ck0_path):
            print(f"[save-sanity] step-0 ckpt missing at {ck0_path} — cannot verify, skipping", flush=True)
            return
        sd0 = torch.load(ck0_path, map_location="cpu", weights_only=False)
        sdN = torch.load(ckN_path, map_location="cpu", weights_only=False)
        g0 = sd0.get("generator", sd0) if isinstance(sd0, dict) else sd0
        gN = sdN.get("generator", sdN) if isinstance(sdN, dict) else sdN
        common = set(g0) & set(gN)
        # Fail loudly if the two ckpts disagree on key-name structure (e.g.
        # one saved with `_fsdp_wrapped_module` prefix and the other without)
        # — otherwise an empty-overlap comparison would silently "pass".
        if len(common) < 900:
            only0 = sorted(set(g0) - set(gN))[:5]
            onlyN = sorted(set(gN) - set(g0))[:5]
            raise RuntimeError(
                f"[save-sanity FAIL step {self.step}] step-0 has {len(g0)} keys, "
                f"step-{self.step} has {len(gN)} keys, only {len(common)} overlap "
                f"— save format changed between runs, comparison meaningless. "
                f"Delete the old checkpoint_model_000000/ and restart fresh. "
                f"only-in-step0 sample: {only0}; only-in-stepN sample: {onlyN}"
            )
        moved = same = 0
        for k in common:
            a, b = g0[k], gN[k]
            if a.shape != b.shape:
                continue
            if torch.equal(a, b):
                same += 1
            else:
                moved += 1
        # Probe several transformer block params explicitly — these MUST move.
        suspect = [k for k in common if k.startswith("model.blocks.") and k.endswith(".weight")]
        suspect = sorted(suspect)[:5]
        print(f"[save-sanity step {self.step}] moved={moved}/{len(common)} same={same}/{len(common)}", flush=True)
        for k in suspect:
            m = not torch.equal(g0[k], gN[k])
            print(f"[save-sanity step {self.step}]   {k}: moved={m}", flush=True)
        if moved < int(0.9 * len(common)):
            raise RuntimeError(
                f"[save-sanity FAIL step {self.step}] only {moved}/{len(common)} keys "
                f"differ from step-0 ckpt — fsdp_state_dict is producing stale init "
                f"weights. The fix in utils/distributed.py:fsdp_state_dict (summon_full_params "
                f"+ inner.named_parameters().clone()) did NOT take effect, or there is "
                f"another save-path bug. Aborting to avoid wasting GPU-hours."
            )
        print(f"[save-sanity step {self.step}] PASS — save path is healthy", flush=True)

    def train_one_step(self, batch):
        self.log_iters = 1

        if self.step % 20 == 0:
            torch.cuda.empty_cache()

        # GPU-side timing via cuda events. Single sync per step (~1ms overhead).
        # Phases: data → vae_tgt → lam → clip → siglip → vae_src → vae_y → t5 → gen.
        _e_start   = torch.cuda.Event(enable_timing=True)
        _e_vae_tgt = torch.cuda.Event(enable_timing=True)
        _e_lam     = torch.cuda.Event(enable_timing=True)
        _e_clip    = torch.cuda.Event(enable_timing=True)
        _e_siglip  = torch.cuda.Event(enable_timing=True)
        _e_vae_src = torch.cuda.Event(enable_timing=True)
        _e_vae_y   = torch.cuda.Event(enable_timing=True)
        _e_t5      = torch.cuda.Event(enable_timing=True)
        _e_gen_end = torch.cuda.Event(enable_timing=True)
        _e_start.record()

        # Dataset returns numpy uint8 — convert + normalize here on GPU.
        batch = batch_to_device_float(batch, self.device, dtype=self.dtype,
                                      zero_one_keys=("source_video",))
        # is_distinct arrives as a list of Python bools from numpy_collate — convert once
        if "is_distinct" in batch and not isinstance(batch["is_distinct"], torch.Tensor):
            batch["is_distinct"] = torch.tensor(batch["is_distinct"],
                                                dtype=torch.bool, device=self.device)
        # Step 1: Raw batch from dataset — encode on GPU here.
        text_prompts = batch["prompts"]                                     # [B] strings (already list of str)
        frames = batch["frames"]                                            # [B, F_vid, 3, H, W] [-1,1]
        source_video = batch["source_video"]                                        # [B, F_vid, 3, H, W] [0,1]
        first_frame = batch["first_frame"]                                          # [B, 3, H, W]    [-1,1]

        # dynamic_min_frames: dataset gave each rank a variable-length clip. Crop
        # the whole (cross-rank) batch to the GLOBAL-MIN latent length so every
        # rank runs an IDENTICAL sequence length → identical compute graph → no
        # FSDP all-gather hang. Aligned down to num_frame_per_block. Everything
        # downstream (VAE→F_lat, LAM, siglip, image_or_video_shape) derives from
        # the cropped `frames`, so no other code needs to know the length changed.
        if getattr(self.config, "dynamic_min_frames", False):
            _nfpb = int(getattr(self.config, "num_frame_per_block", 1))
            _F_local = frames.shape[1]
            _L_local = (_F_local - 1) // 4 + 1                       # video frames → latent frames
            _L = torch.tensor([_L_local], device=self.device, dtype=torch.long)
            if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
                dist.all_reduce(_L, op=dist.ReduceOp.MIN)
            _L_min = int(_L.item())
            _L_min -= _L_min % _nfpb                                 # align down to block multiple
            _L_min = max(_L_min, _nfpb)                              # at least one block
            _F_crop = (_L_min - 1) * 4 + 1
            if _F_crop < frames.shape[1]:
                frames = frames[:, :_F_crop].contiguous()
                source_video = source_video[:, :_F_crop].contiguous()
            if self.step % 20 == 0 and self.is_main_process:
                print(f"[dyn-frames] rank-local F={_F_local}({_L_local}lat) → "
                      f"batch-min crop F={_F_crop}({_L_min}lat, {_L_min//_nfpb} blocks)", flush=True)

        with torch.no_grad():
            # VAE encode target video → (B, F_lat, 16, H/8, W/8)
            # encode_to_latent expects (B, C, F, H, W) so permute from (B, F, C, H, W)
            clean_latent = self.model.vae.encode_to_latent(
                frames.permute(0, 2, 1, 3, 4)
            ).to(device=self.device, dtype=self.dtype)
            F_lat = clean_latent.shape[1]
            _e_vae_tgt.record()

            # LAM encode full source video → per-pair actions grouped (B, F_lat, r=4, 32)
            # mask_cam/mask_dyn route per-sample to the right LAM head (cam / dyn / full).
            # Dataset emits them as (B,) float32 in {0,1}; absent only on legacy datasets.
            mask_cam = batch.get("mask_cam")
            mask_dyn = batch.get("mask_dyn")
            if mask_cam is not None:
                mask_cam = mask_cam.to(device=self.device, dtype=torch.float32)
            if mask_dyn is not None:
                mask_dyn = mask_dyn.to(device=self.device, dtype=torch.float32)
            actions = self.model.encode_actions(
                source_video, num_latent_frames=F_lat, compression_ratio=4,
                mask_cam=mask_cam, mask_dyn=mask_dyn,
            ).to(dtype=self.dtype)
            _e_lam.record()

            # CLIP encode first frame → (B, 257, 1280). Skip when no CLIP arm
            # (e.g. wan5b ti2v uses action z + source_cond, no CLIP first-frame).
            if getattr(self.model, "clip", None) is not None:
                clip_fea = self.model.encode_clip(first_frame).to(dtype=self.dtype)
            else:
                clip_fea = None
            _e_clip.record()

            # SigLIP encode source video → [B, 21, 64, model_dim] or None
            # SigLIP and LAM both consume the source video — no separate ref_video.
            is_distinct = batch.get("is_distinct")       # [B] bool or None
            context_siglip = None
            if self.model.use_siglip and is_distinct is not None:
                context_siglip = self.model.encode_siglip(
                    source_video, is_distinct, training=self.model.training
                )
                if context_siglip is not None:
                    context_siglip = context_siglip.to(dtype=self.dtype)
            _e_siglip.record()

            # Phase 2: source channel concat — VAE-encode source_video, apply drop
            # Optimization: when src==tgt at the dataset level, source_video * 2 - 1
            # is bit-identical to `frames` (same uint8 origin, same /255*2-1 mapping),
            # so its VAE latent equals clean_latent — reuse instead of re-encoding.
            # Only re-encode the src!=tgt samples. Saves ~50-100% of vae_src cost
            # depending on batch composition.
            source_cond = None
            if self.model.use_source_cond and is_distinct is not None:
                src_latent = clean_latent.clone()                        # [B, F_lat, 16, H', W']
                if is_distinct.any():
                    distinct_idx = is_distinct.nonzero(as_tuple=True)[0]
                    src_for_vae = (source_video[distinct_idx]
                                   .permute(0, 2, 1, 3, 4) * 2.0 - 1.0)  # [B', 3, F, H, W]
                    src_lat_distinct = self.model.vae.encode_to_latent(src_for_vae).to(
                        device=self.device, dtype=self.dtype)            # [B', F_lat, 16, H', W']
                    src_latent[distinct_idx] = src_lat_distinct
                source_cond = self.model.build_source_cond(
                    src_latent, is_distinct, training=self.model.training
                )                                                        # [B, F_lat, 20, H', W'] or None
            _e_vae_src.record()

            # Build y following SkyReels-V2 recipe (SkyReels-V2/skyreels_v2_infer/pipelines/image2video_pipeline.py):
            #   img_cond = vae.encode(cat([first_frame, zeros(F-1)], dim=F))
            #   mask = ones_like(img_cond); mask[:, :, 1:] = 0
            #   y = cat([mask[:, :4], img_cond], dim=C)
            B = frames.shape[0]
            F_vid = frames.shape[1]                                                    # 81
            H, W = frames.shape[-2], frames.shape[-1]
            zero_pad = torch.zeros(B, 3, F_vid - 1, H, W,
                                   device=self.device, dtype=self.dtype)
            y_video = torch.cat([first_frame.unsqueeze(2), zero_pad], dim=2)           # (B, 3, F_vid, H, W)
            y_lat = self.model.vae.encode_to_latent(y_video).to(
                device=self.device, dtype=self.dtype)                                   # (B, F_lat, 16, H8, W8)
            y_lat = y_lat.permute(0, 2, 1, 3, 4)                                        # (B, 16, F_lat, H8, W8)
            F_lat = y_lat.shape[2]
            mask = torch.ones_like(y_lat)
            mask[:, :, 1:] = 0
            y = torch.cat([mask[:, :4], y_lat], dim=1)                                  # (B, 20, F_lat, H8, W8)
            y = y.permute(0, 2, 1, 3, 4)                                                # (B, F_lat, 20, H8, W8)
            H8, W8 = y_lat.shape[-2], y_lat.shape[-1]
        _e_vae_y.record()

        batch_size = len(text_prompts)
        image_or_video_shape = [batch_size, F_lat, 16, H8, W8]

        # Step 2: Text conditioning (frozen T5)
        with torch.no_grad():
            conditional_dict = self.model.text_encoder(
                text_prompts=text_prompts)

            if not getattr(self, "unconditional_dict", None):
                unconditional_dict = self.model.text_encoder(
                    text_prompts=[self.config.negative_prompt] * batch_size)
                unconditional_dict = {k: v.detach()
                                      for k, v in unconditional_dict.items()}
                self.unconditional_dict = unconditional_dict
            else:
                unconditional_dict = self.unconditional_dict
        _e_t5.record()

        # Step 3: Flow matching loss with action + I2V conditioning.
        # wan5b (ti2v) does NOT use the SkyReels 20-ch first-frame `y` concat
        # (image conditioning is the clean first latent / source_cond), and its
        # CLIP arm differs — pass y=None/clip_fea=None so only action z +
        # source_cond drive the 5B patch_embedding (in_dim + source_cond_dim).
        if getattr(self.config, "backbone", "ar_1p3b") == "wan5b":
            y = None
            clip_fea = None
        generator_loss, log_dict = self.model.generator_loss(
            image_or_video_shape=image_or_video_shape,
            conditional_dict=conditional_dict,
            unconditional_dict=unconditional_dict,
            clean_latent=clean_latent,
            initial_latent=clean_latent[:, 0:1, ],
            clip_fea=clip_fea,
            y=y,
            actions=actions,
            context_siglip=context_siglip,
            source_cond=source_cond,
        )
        self.generator_optimizer.zero_grad()
        generator_loss.backward()
        generator_grad_norm = self.model.generator.clip_grad_norm_(
            self.max_grad_norm)
        self.generator_optimizer.step()
        _e_gen_end.record()

        # Increment the step since we finished gradient update
        self.step += 1

        # Per-step phase timing — every 10 steps on rank-0. One sync per print.
        if self.step % 10 == 0 and self.is_main_process:
            torch.cuda.synchronize()
            _ms = lambda a, b: a.elapsed_time(b)
            t_vae_tgt = _ms(_e_start,   _e_vae_tgt)
            t_lam     = _ms(_e_vae_tgt, _e_lam)
            t_clip    = _ms(_e_lam,     _e_clip)
            t_siglip  = _ms(_e_clip,    _e_siglip)
            t_vae_src = _ms(_e_siglip,  _e_vae_src)
            t_vae_y   = _ms(_e_vae_src, _e_vae_y)
            t_t5      = _ms(_e_vae_y,   _e_t5)
            t_gen     = _ms(_e_t5,      _e_gen_end)
            t_total   = _ms(_e_start,   _e_gen_end)
            print(
                f"[step {self.step:5d}] "
                f"vae_tgt={t_vae_tgt:5.0f}  lam={t_lam:5.0f}  clip={t_clip:5.0f}  "
                f"siglip={t_siglip:5.0f}  vae_src={t_vae_src:5.0f}  vae_y={t_vae_y:5.0f}  "
                f"t5={t_t5:5.0f}  gen={t_gen:5.0f}  TOTAL={t_total:5.0f}ms",
                flush=True,
            )

        # EMA update (after each optimizer step). Wrapped in try/except so any
        # EMA failure (init or update) demotes EMA to None and never re-tries —
        # training continues without EMA rather than crashing the whole run.
        # `_ema_disabled` latches a sticky failure so we don't keep retrying.
        if not getattr(self, "_ema_disabled", False):
            if self.generator_ema is not None:
                # Throttle: full all-gather + CPU fp32 EMA costs ~5s on 1.3B FSDP.
                # `ema_update_freq` (default 10) amortises to ~0.5s/step; window
                # stays comparable since decay is constant.
                _freq = max(1, int(getattr(self.config, "ema_update_freq", 10)))
                if self.step % _freq == 0:
                    try:
                        self.generator_ema.update(self.model.generator)
                    except Exception as _e:
                        if self.is_main_process:
                            print(f"[ema] update failed at step {self.step}: "
                                  f"{type(_e).__name__}: {_e} — disabling EMA, "
                                  f"training continues", flush=True)
                        self.generator_ema = None
                        self._ema_disabled = True
            elif (self.step >= self.config.ema_start_step) and (getattr(self.config, "ema_weight", 0) or 0) > 0:
                try:
                    self.generator_ema = EMA_FSDP(self.model.generator, decay=self.config.ema_weight)
                except Exception as _e:
                    if self.is_main_process:
                        print(f"[ema] init failed at step {self.step}: "
                              f"{type(_e).__name__}: {_e} — disabling EMA, "
                              f"training continues", flush=True)
                    self.generator_ema = None
                    self._ema_disabled = True

        self.last_loss = generator_loss.item()       # for tqdm postfix
        wandb_loss_dict = {
            "generator_loss": generator_loss.item(),
            "generator_grad_norm": generator_grad_norm.item(),
        }

        # Step 4: Logging
        if self.is_main_process:
            if not self.disable_wandb:
                wandb.log(wandb_loss_dict, step=self.step)

        if self.step % self.config.gc_interval == 0:
            if dist.get_rank() == 0:
                logging.info("DistGarbageCollector: Running GC.")
            gc.collect()

        # Step 5. Create EMA params
        # TODO: Implement EMA

    @torch.no_grad()
    def do_inference_and_save(self, step_n: int):
        """FSDP-safe viz: all ranks gather weights + run forward, only rank-0 writes mp4.

        Uses the same pattern that fixed the overfit's NCCL bugs:
        (a) summon_full_params collective (not rank-0-only),
        (b) all ranks run forward (FSDP hooks need symmetric collectives),
        (c) barrier INSIDE the with block so no rank exits summon early.
        """
        from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

        # Build viz batch FRESH every call so each viz step shows different
        # samples — diversity matters more than cross-step comparability when
        # paired data has many seqs and val sources draw randomly.
        #   slot 0     → train sample (mixed-source random)
        #   slot 1..N  → one sample per (tag, val_dataset) in self._val_datasets
        #                (typically: "maniskill", "other")
        # Each slot saved as `sbs_<slot_tag>_step*.mp4`.
        train_item = self._train_dataset[0]
        samples = [train_item]
        self._viz_tags = ["train"]
        # Overfit diagnostic: only the single train sample matters; val datasets
        # draw DIFFERENT random samples (they don't share overfit_single), which
        # is confusing in a single-sample overfit. Skip them entirely.
        _overfit = bool(getattr(self.config, "overfit_single", False))
        if not _overfit:
            for tag, ds in (getattr(self, "_val_datasets", None) or []):
                samples.append(ds[0])
                self._viz_tags.append(f"val_{tag}")
        # Legacy fallback (no multi-source path): keep old behaviour.
        if len(samples) == 1 and self._val_dataset is not None and not getattr(self, "_val_datasets", None):
            samples.append(self._val_dataset[0])
            self._viz_tags.append("val")
        # dynamic_min_frames: viz collates MULTIPLE variable-length samples into one
        # batch (np.stack needs identical shapes) AND all ranks run this forward under
        # FSDP (needs identical seq len across ranks or it hangs). So crop every viz
        # sample — on every rank — to the CROSS-RANK global-min frame count, aligned
        # to num_frame_per_block. Same pattern as the training-path crop.
        if getattr(self.config, "dynamic_min_frames", False):
            _nfpb = int(getattr(self.config, "num_frame_per_block", 1))
            _F_local = min(int(s["frames"].shape[0]) for s in samples)
            _L = torch.tensor([(_F_local - 1) // 4 + 1], device=self.device, dtype=torch.long)
            if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
                dist.all_reduce(_L, op=dist.ReduceOp.MIN)
            _L_min = max(int(_L.item()) - int(_L.item()) % _nfpb, _nfpb)
            _F_crop = (_L_min - 1) * 4 + 1
            for s in samples:
                if int(s["frames"].shape[0]) > _F_crop:
                    s["frames"] = s["frames"][:_F_crop]
                if "source_video" in s and int(s["source_video"].shape[0]) > _F_crop:
                    s["source_video"] = s["source_video"][:_F_crop]
            if self.is_main_process:
                print(f"[dyn-frames viz] cropped {len(samples)} viz samples → "
                      f"F={_F_crop} ({_L_min}lat, {_L_min//_nfpb} blocks)", flush=True)
        raw = numpy_collate(samples)
        self._viz_batch = batch_to_device_float(raw, self.device, dtype=self.dtype,
                                                zero_one_keys=("source_video",))
        if self.is_main_process:
            print(f"[viz-batch] tags = {self._viz_tags}", flush=True)
            print(f"[viz-batch] target_path = {raw.get('target_path')}", flush=True)
            print(f"[viz-batch] source_path = {raw.get('source_path')}", flush=True)

        is_dist = dist.is_initialized() and dist.get_world_size() > 1
        ctx = FSDP.summon_full_params(self.model.generator.model, writeback=False) if is_dist else nullcontext()
        with ctx:
            if self.is_main_process:
                t0 = time.time()
                print(f"[viz] step {step_n} running inference...", flush=True)
            gen_frames, gt_frames = run_inference(
                self.model, self._viz_batch, self.dtype,
                num_steps=self.viz_num_inference_steps,
            )
            if self.is_main_process:
                os.makedirs(self.viz_dir, exist_ok=True)
                B_viz = gen_frames.shape[0]
                tags = list(getattr(self, "_viz_tags", []))[:B_viz]
                if not tags:                                    # legacy fallback
                    tags = (["train", "val"] if B_viz == 2 else ["train"])[:B_viz]
                # source_video is in [0, 1] (per batch_to_device_float zero_one_keys).
                # gt_frames / gen_frames are in [-1, 1] (handled by tensor_to_uint8).
                # Convert source manually to uint8 HWC list.
                src_v = self._viz_batch["source_video"]                  # (B, F, 3, H, W) [0, 1]
                saved_paths = []
                for i, tag in enumerate(tags):
                    s = src_v[i].clamp(0, 1).permute(0, 2, 3, 1).float().cpu().numpy()
                    s_u8 = [(f * 255).clip(0, 255).astype(np.uint8) for f in s]
                    g_u8 = tensor_to_uint8(gen_frames[i].cpu())
                    t_u8 = tensor_to_uint8(gt_frames[i].cpu())
                    # Equalise frame counts (source might be longer than target/gen).
                    F_min = min(len(s_u8), len(t_u8), len(g_u8))
                    sbs = [np.concatenate([s_u8[k], t_u8[k], g_u8[k]], axis=1)
                           for k in range(F_min)]                         # source | target | gen
                    stamped = os.path.join(self.viz_dir, f"sbs_{tag}_step{step_n:06d}.mp4")
                    save_h264(sbs, stamped, fps=10)
                    save_h264(sbs, os.path.join(self.viz_dir, f"sbs_{tag}_latest.mp4"), fps=10)
                    saved_paths.append(stamped)
                print(f"[viz] step {step_n} saved {saved_paths} ({time.time()-t0:.1f}s)", flush=True)
            # (removed 2026-07-06) the '_s16' 16-step diagnostic pass — it ran a
            # whole extra inference every viz (step-count-drift cross-check, no
            # longer needed) and doubled viz wall-time. Main viz uses
            # viz_num_inference_steps only.
            if is_dist:
                dist.barrier()

    def generate_video(self, pipeline, prompts, image=None):
        batch_size = len(prompts)
        sampled_noise = torch.randn(
            [batch_size, 21, 16, 60, 104], device="cuda", dtype=self.dtype
        )
        video, _ = pipeline.inference(
            noise=sampled_noise,
            text_prompts=prompts,
            return_latents=True
        )
        current_video = video.permute(0, 1, 3, 4, 2).cpu().numpy() * 255.0
        return current_video

    def train(self):
        # --- STEP-0 SMOKE TESTS: validate viz + ckpt paths before training burns hours ---
        if self.is_main_process:
            print("[smoke] step-0 ckpt save test...", flush=True)
        if not self.config.no_save:
            torch.cuda.empty_cache()
            self.save()              # writes {logdir}/checkpoint_model_000000/model.pt
            torch.cuda.empty_cache()
        barrier()
        if self.is_main_process:
            print("[smoke] step-0 ckpt OK", flush=True)

        if self.is_main_process:
            print("[smoke] step-0 viz test...", flush=True)
        if self.viz_every > 0:
            torch.cuda.empty_cache()
            self.do_inference_and_save(0)    # writes {viz_dir}/sbs_step000000.mp4
            torch.cuda.empty_cache()
        barrier()
        if self.is_main_process:
            print("[smoke] step-0 viz OK — entering training loop", flush=True)

        epoch = 0
        while True:
            pbar = tqdm(
                range(self.steps_per_epoch),
                desc=f"epoch {epoch}",
                dynamic_ncols=True,
                mininterval=2.0,
                disable=not self.is_main_process,
            )
            for _ in pbar:
                batch = next(self.dataloader)
                self.train_one_step(batch)
                if (not self.config.no_save) and self.step % self.config.log_iters == 0:
                    torch.cuda.empty_cache()
                    self.save()
                    torch.cuda.empty_cache()
                # Step-3 save-integrity check. Forces an extra save at step 3
                # and verifies that transformer block params (model.blocks.X.*)
                # actually moved away from init — guards against the FSDP
                # save bug where the entire 1.3B body silently saves as
                # init weights (see utils/distributed.py:fsdp_state_dict).
                # Raises RuntimeError on failure to abort training rather
                # than wasting GPU-hours producing more broken ckpts.
                if (not self.config.no_save) and self.step == 3:
                    torch.cuda.empty_cache()
                    self.save()
                    torch.cuda.empty_cache()
                    barrier()
                    if self.is_main_process:
                        self._verify_save_integrity()
                    barrier()
                if self.viz_every > 0 and self.step > 0 and self.step % self.viz_every == 0:
                    torch.cuda.empty_cache()
                    self.do_inference_and_save(self.step)
                    torch.cuda.empty_cache()

                barrier()
                if self.is_main_process:
                    current_time = time.time()
                    if self.previous_time is None:
                        self.previous_time = current_time
                    else:
                        if not self.disable_wandb:
                            wandb.log({"per iteration time": current_time - self.previous_time}, step=self.step)
                        self.previous_time = current_time
                    pbar.set_postfix(step=self.step, loss=f"{getattr(self, 'last_loss', 0.0):.4f}")
            epoch += 1
