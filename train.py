"""ShadowDancer Stage 2: Bidirectional Action-Conditioned Video World Model training."""
import argparse
import os

from omegaconf import OmegaConf
import wandb

from trainer import ActionDiffusionTrainer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config_path", type=str, required=True)
    parser.add_argument("--no_save", action="store_true")
    parser.add_argument("--no_visualize", action="store_true")
    parser.add_argument("--logdir", type=str, default="", help="Path to save checkpoints and logs")
    parser.add_argument("--wandb-save-dir", type=str, default="", help="Path to save wandb logs")
    parser.add_argument("--disable-wandb", action="store_true")
    parser.add_argument("overrides", nargs="*", help="Config overrides in key=value form")
    args = parser.parse_args()

    config = OmegaConf.load(args.config_path)
    default_config = OmegaConf.load("configs/default_config.yaml")
    config = OmegaConf.merge(default_config, config)
    if args.overrides:
        config = OmegaConf.merge(config, OmegaConf.from_dotlist(args.overrides))
        print(f"[train] applied overrides: {args.overrides}", flush=True)

    config.no_save = args.no_save
    config.no_visualize = args.no_visualize
    config.config_name = os.path.splitext(os.path.basename(args.config_path))[0]
    config.logdir = args.logdir
    config.wandb_save_dir = args.wandb_save_dir
    config.disable_wandb = args.disable_wandb

    if config.trainer != "action_diffusion":
        raise ValueError(f"Unsupported trainer: {config.trainer} (expected action_diffusion)")

    trainer = ActionDiffusionTrainer(config)
    trainer.train()

    if not config.disable_wandb:
        wandb.finish()


if __name__ == "__main__":
    main()
