import argparse
import datetime
import os
from pathlib import Path

import torch
import yaml
from torch import distributed as dist
from accelerate import Accelerator, DistributedDataParallelKwargs, InitProcessGroupKwargs

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from denoising_diffusion_pytorch import Unet3D, GaussianDiffusion, Trainer


def _maybe_init_dist() -> None:
    if not dist.is_available() or dist.is_initialized():
        return
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size > 1:
        dist.init_process_group(backend="gloo")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train 3D diffusion model (VideoMetamaterials-aligned).")
    parser.add_argument("--config", type=str, default="configs/video.yaml")
    parser.add_argument("--run_name", type=str, default=None)
    parser.add_argument("--load_step", type=int, default=None)
    parser.add_argument("--train_steps", type=int, default=None)
    parser.add_argument("--no_eval", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--cpu", action="store_true", help="Force CPU execution")
    parser.add_argument("--no_fp16", action="store_true", help="Disable fp16 mixed precision")
    args = parser.parse_args()

    config = yaml.safe_load(Path(args.config).read_text())
    run_cfg = config["run"]
    data_cfg = config["data"]
    model_cfg = config["model"]

    run_name = args.run_name or run_cfg["name"]
    load_step = args.load_step if args.load_step is not None else run_cfg.get("load_step")
    train_steps = args.train_steps if args.train_steps is not None else run_cfg["train_steps"]

    _maybe_init_dist()
    ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)
    ip_kwargs = InitProcessGroupKwargs(timeout=datetime.timedelta(seconds=60 * 10))
    mixed_precision = None if args.no_fp16 or args.cpu else "fp16"
    accelerator = Accelerator(
        mixed_precision=mixed_precision,
        cpu=args.cpu,
        kwargs_handlers=[ddp_kwargs, ip_kwargs]
    )

    data_root = Path(data_cfg.get("data_root", "./data"))
    reference_frame = data_cfg.get("reference_frame", "eulerian")
    data_dir = data_root / reference_frame / "training"
    data_dir_validation = data_root / reference_frame / "validation"

    results_dir = Path(run_cfg.get("results_dir", "./runs")) / run_name
    if results_dir.exists() and load_step is None and not args.force:
        accelerator.print(
            f"Run dir {results_dir} already exists. Use --load_step or --force."
        )
        return

    results_dir.mkdir(parents=True, exist_ok=True)

    model = Unet3D(
        dim=model_cfg["unet_dim"],
        dim_mults=(1, 2, 4, 8),
        channels=len(model_cfg["selected_channels"]),
        attn_heads=model_cfg["unet_attn_heads"],
        attn_dim_head=model_cfg["unet_attn_dim_head"],
        init_dim=None,
        init_kernel_size=7,
        use_sparse_linear_attn=model_cfg["unet_use_sparse_linear_attn"],
        resnet_groups=model_cfg["unet_resnet_groups"],
        cond_bias=True,
        cond_attention=model_cfg["unet_cond_attention"],
        cond_attention_tokens=model_cfg["unet_cond_attention_tokens"],
        cond_att_GRU=model_cfg["unet_cond_att_GRU"],
        use_temporal_attention_cond=model_cfg["unet_temporal_att_cond"],
        cond_to_time=model_cfg["unet_cond_to_time"],
        per_frame_cond=model_cfg["per_frame_cond"],
        padding_mode=model_cfg["padding_mode"],
    )

    diffusion = GaussianDiffusion(
        model,
        image_size=data_cfg["image_size"],
        channels=len(model_cfg["selected_channels"]),
        num_frames=data_cfg["num_frames"],
        timesteps=model_cfg["train_timesteps"],
        loss_type="l1",
        use_dynamic_thres=model_cfg["use_dynamic_thres"],
        sampling_timesteps=model_cfg["sampling_timesteps"],
    )

    trainer = Trainer(
        diffusion,
        folder=str(data_dir) + "/",
        validation_folder=str(data_dir_validation) + "/",
        results_folder=str(results_dir),
        selected_channels=model_cfg["selected_channels"],
        train_batch_size=model_cfg["batch_size"],
        test_batch_size=model_cfg["batch_size"],
        train_lr=model_cfg["learning_rate"],
        save_and_sample_every=run_cfg["save_every"],
        train_num_steps=train_steps,
        ema_decay=0.995,
        log=run_cfg.get("log", False),
        null_cond_prob=model_cfg.get("null_cond_prob", 0.0),
        per_frame_cond=model_cfg["per_frame_cond"],
        reference_frame=reference_frame,
        run_name=run_name,
        accelerator=accelerator,
        wandb_username=run_cfg.get("wandb_username"),
    )

    trainer.train(load_model_step=load_step, num_samples=3, num_preds=run_cfg["num_preds"])

    if not args.no_eval:
        targets = run_cfg.get("eval_targets")
        if targets and Path(targets).exists():
            trainer.eval_target(targets, guidance_scale=run_cfg["guidance_scale"], num_preds=run_cfg["num_preds"])
        else:
            accelerator.print("No eval targets found; skipping eval_target.")


if __name__ == "__main__":
    main()
