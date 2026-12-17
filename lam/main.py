"""LAM training / test entry point (PyTorch Lightning CLI).

DDP-safe: --model-type is captured via env var so the type survives
``DDPStrategy``'s subprocess spawn (which rebuilds sys.argv from the parent's,
and otherwise rank>0 would default back to baseline LAM and misparse the yaml).
"""
import argparse
import os
import sys
import torch
from lightning.pytorch.cli import LightningCLI

from lam.model import LAM
from lam.vq_model import VQLAM
from lam.model_align import LAMAlign


MODEL_REGISTRY = {
    "lam": LAM,
    "vq_lam": VQLAM,
    "lam_align": LAMAlign,
}

ENV_KEY = "TOREWAN_MODEL_TYPE"


def main():
    """Usage:
        python -m lam.main fit --model-type lam --config configs/lam/lam.yaml
        python -m lam.main test --model-type lam_align --config ...
    """
    try:
        torch.set_float32_matmul_precision("high")
    except Exception:
        pass

    # Pop --model-type from argv (so LightningCLI doesn't choke on it)
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--model-type", "--model_type",
                        choices=list(MODEL_REGISTRY.keys()), default=None)
    known, remaining = parser.parse_known_args()
    sys.argv = [sys.argv[0]] + remaining

    # Persist into env so DDP-spawned children pick the same model class.
    if known.model_type is not None:
        os.environ[ENV_KEY] = known.model_type
    model_type = os.environ.get(ENV_KEY, "lam").lower()
    model_class = MODEL_REGISTRY[model_type]
    print(f"[lam.main] model: {model_class.__name__} (rank ?)")
    LightningCLI(model_class, seed_everything_default=32)


if __name__ == "__main__":
    main()
