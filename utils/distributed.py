from datetime import timedelta
from functools import partial
import os
import torch
import torch.distributed as dist
from torch.distributed.fsdp import FullStateDictConfig, FullyShardedDataParallel as FSDP, MixedPrecision, ShardingStrategy, StateDictType
from torch.distributed.fsdp.api import CPUOffload
from torch.distributed.fsdp.wrap import size_based_auto_wrap_policy, transformer_auto_wrap_policy


def fsdp_state_dict(model):
    """Gather an FSDP-wrapped module's full state dict on rank 0, robust to
    NESTED FSDP units (which the size_based_auto_wrap policy creates here:
    each Wan transformer block is ~77M params and gets its own FSDP unit
    under the default 5e7 threshold).

    Both PyTorch "official" save paths fail on this config:
      - `state_dict_type(FULL_STATE_DICT) + state_dict()` →
        26/986 keys differ from init  (i.e. 960 transformer block params
        silently saved as init)
      - `get_model_state_dict(model, full_state_dict=True, cpu_offload=True)` →
        same 26/986
      - `summon_full_params(outer, recurse=True, writeback=False)` alone →
        ALSO 26/986 (recurse=True does NOT actually re-point inner FSDP
        units' params to gathered data when use_orig_params=True +
        mixed_precision=True; verified on PyTorch 2.5.1)

    Working approach: walk the module tree, find every FSDP unit (root +
    nested), and summon them ALL simultaneously with recurse=False via
    ExitStack — each `summon_full_params(unit, recurse=False)` correctly
    re-points its own unit's params. Strip `_fsdp_wrapped_module.` /
    `_checkpoint_wrapped_module.` / `_orig_mod.` prefixes so saved keys
    match a non-FSDP-wrapped module's load_state_dict expectations.
    """
    import contextlib
    out = {}
    # Find every FSDP-wrapped module (root + every nested unit).
    fsdp_units = [m for _, m in model.named_modules() if isinstance(m, FSDP)]
    inner = model.module if hasattr(model, "module") else model

    def _strip(n):
        return (n.replace("_fsdp_wrapped_module.", "")
                 .replace("_checkpoint_wrapped_module.", "")
                 .replace("_orig_mod.", ""))

    with contextlib.ExitStack() as stack:
        for u in fsdp_units:
            stack.enter_context(
                FSDP.summon_full_params(u, recurse=False, writeback=False)
            )
        if (not dist.is_initialized()) or dist.get_rank() == 0:
            for n, p in inner.named_parameters():
                # Defensive: catch silent shard-not-gathered failure mode.
                # `p.shape` is the original full shape (FSDP knows it), but
                # `p.data.numel()` should also equal full numel after summon.
                # A mismatch means this param's flat_param did NOT all-gather.
                if p.data.numel() != p.numel():
                    raise RuntimeError(
                        f"[fsdp_state_dict] param {_strip(n)!r} has data.numel="
                        f"{p.data.numel()} but logical numel={p.numel()} after "
                        f"summon — its FSDP unit was not actually gathered. "
                        f"Likely nested-FSDP issue; check fsdp_wrap min_num_params."
                    )
                out[_strip(n)] = p.detach().clone().float().cpu()
            for n, b in inner.named_buffers():
                out[_strip(n)] = b.detach().clone().cpu()
    return out


def fsdp_wrap(module, sharding_strategy="full", mixed_precision=False, wrap_strategy="size", min_num_params=int(5e7), transformer_module=None, cpu_offload=False):
    if mixed_precision:
        mixed_precision_policy = MixedPrecision(
            param_dtype=torch.bfloat16,
            reduce_dtype=torch.float32,
            buffer_dtype=torch.float32,
            cast_forward_inputs=False
        )
    else:
        mixed_precision_policy = None

    if wrap_strategy == "transformer":
        auto_wrap_policy = partial(
            transformer_auto_wrap_policy,
            transformer_layer_cls=transformer_module
        )
    elif wrap_strategy == "size":
        auto_wrap_policy = partial(
            size_based_auto_wrap_policy,
            min_num_params=min_num_params
        )
    else:
        raise ValueError(f"Invalid wrap strategy: {wrap_strategy}")

    os.environ["NCCL_CROSS_NIC"] = "1"

    sharding_strategy = {
        "full": ShardingStrategy.FULL_SHARD,
        "hybrid_full": ShardingStrategy.HYBRID_SHARD,
        "hybrid_zero2": ShardingStrategy._HYBRID_SHARD_ZERO2,
        "no_shard": ShardingStrategy.NO_SHARD,
    }[sharding_strategy]

    module = FSDP(
        module,
        auto_wrap_policy=auto_wrap_policy,
        sharding_strategy=sharding_strategy,
        mixed_precision=mixed_precision_policy,
        device_id=torch.cuda.current_device(),
        limit_all_gathers=True,
        use_orig_params=True,
        cpu_offload=CPUOffload(offload_params=cpu_offload),
        sync_module_states=False  # Load ckpt on rank 0 and sync to other ranks
    )
    return module


def barrier():
    if dist.is_initialized():
        dist.barrier()


def launch_distributed_job(backend: str = "nccl"):
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    host = os.environ["MASTER_ADDR"]
    port = int(os.environ["MASTER_PORT"])

    if ":" in host:  # IPv6
        init_method = f"tcp://[{host}]:{port}"
    else:  # IPv4
        init_method = f"tcp://{host}:{port}"
    dist.init_process_group(rank=rank, world_size=world_size, backend=backend,
                            init_method=init_method, timeout=timedelta(minutes=30))
    torch.cuda.set_device(local_rank)


class EMA_FSDP:
    """Shard-local fp32 EMA over an FSDP-wrapped module.

    Shadow is a plain dict {param_name: fp32 GPU tensor} where each tensor's
    shape matches the live module's per-rank shard view of that param. This
    sidesteps the parallel-FSDP-shadow approach (which hit shard padding
    discrepancies between live mp=True wrap and shadow mp=None wrap) — by
    construction the shapes are identical to live's, so update() is a
    straightforward zip + mul_+add_ on local shards with **zero comm**.

    Compared to the original summon-full-params impl (~5 s/step on 1.3B
    FSDP+mixed-precision because every step gathered all params + bounced
    through CPU fp32), this update is ~10 ms/step.

    Precision: per-step EMA accumulation is in fp32 (lossless). The save
    path goes through one bf16 round-trip — fp32 shadow is installed into
    the live FSDP module's bf16 storage, FSDP's native FULL_STATE_DICT
    gather runs (gathers in bf16 due to mixed_precision policy), then the
    live module's params are restored. So the saved EMA ckpt has bf16
    precision (mantissa 7 bits, ~0.4% relative error) while the running
    accumulator stays fp32. Training itself is unaffected (it never reads
    the EMA params; EMA is read only at inference / final ckpt).
    """

    def __init__(self, fsdp_module: torch.nn.Module, decay: float = 0.999,
                 model_factory=None):
        """`model_factory` is accepted for API compatibility but unused —
        the shard-local plain-dict shadow doesn't need a fresh module."""
        self.decay = decay
        # Keep a reference so save/load can install shadow into live for gather.
        self._fsdp_module = fsdp_module
        # Allocate sharded fp32 shadow tensors matching live's per-rank shapes.
        self.shadow = {}
        for n, p in fsdp_module.named_parameters():
            self.shadow[n] = p.detach().float().clone()


    @torch.no_grad()
    def update(self, fsdp_module):
        """Per-rank fp32 EMA on local shards. Zero comm. Shapes match by
        construction (shadow allocated from fsdp_module.named_parameters())."""
        d = self.decay
        for n, p in fsdp_module.named_parameters():
            sp = self.shadow.get(n)
            if sp is not None and sp.shape == p.shape:
                sp.mul_(d).add_(p.data.to(torch.float32), alpha=1. - d)

    @torch.no_grad()
    def state_dict(self):
        """Gather full unsharded EMA dict on rank 0 by temporarily installing
        shadow shards into the live FSDP module's params, running its native
        FULL_STATE_DICT gather, then restoring the live params. The gather
        path is bf16 (live module's mp policy) → one bf16 round at save."""
        backup = []
        try:
            for n, p in self._fsdp_module.named_parameters():
                sp = self.shadow.get(n)
                if sp is not None and sp.shape == p.shape:
                    backup.append((p, p.data.detach().clone()))
                    p.data.copy_(sp.to(p.dtype))
            return fsdp_state_dict(self._fsdp_module)
        finally:
            for p, orig in backup:
                p.data.copy_(orig)

    @torch.no_grad()
    def load_state_dict(self, sd):
        """Inverse: install full state dict into live module via FSDP scatter,
        read back per-rank shards into shadow, restore live."""
        backup = []
        try:
            for p in self._fsdp_module.parameters():
                backup.append((p, p.data.detach().clone()))
            cfg = FullStateDictConfig(offload_to_cpu=False, rank0_only=False)
            with FSDP.state_dict_type(self._fsdp_module, StateDictType.FULL_STATE_DICT, cfg):
                self._fsdp_module.load_state_dict(sd, strict=False)
            # Read scattered shards into shadow (cast bf16 → fp32, lossless).
            for n, p in self._fsdp_module.named_parameters():
                if n in self.shadow and self.shadow[n].shape == p.shape:
                    self.shadow[n].copy_(p.data.float())
        finally:
            for p, orig in backup:
                p.data.copy_(orig)

    @torch.no_grad()
    def copy_to(self, fsdp_module):
        """Write EMA shards into target FSDP module's shards (cast at copy)."""
        for n, p in fsdp_module.named_parameters():
            sp = self.shadow.get(n)
            if sp is not None and sp.shape == p.shape:
                p.data.copy_(sp.to(p.dtype))
