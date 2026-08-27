"""Standalone LIBERO-Long checkpoint evaluation.

The historical 92% result was recorded by periodic ``LiberoRunner.run`` calls
inside ``TrainDiffusionTransformerHybridWorkspace`` during training. This
script is a post-training convenience entrypoint that invokes the same runner;
it is not presented as the original command used to produce the historical run.
"""

import json
import os
from pathlib import Path

import click
import dill
import hydra
import numpy as np
import torch
from omegaconf import open_dict

from diffusion_policy.workspace.base_workspace import BaseWorkspace


def _jsonable(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    # W&B Video objects expose a local path. Avoid importing wandb-specific
    # internals here so the evaluator can serialize normal numeric results.
    if hasattr(value, "_path"):
        return value._path
    return value


@click.command()
@click.option("--checkpoint", "checkpoint_path", required=True, type=click.Path(exists=True, dir_okay=False))
@click.option("--output-dir", required=True, type=click.Path(file_okay=False))
@click.option("--device", default="cuda:0", show_default=True)
@click.option("--episodes-per-task", default=10, type=int, show_default=True)
@click.option("--max-steps", default=600, type=int, show_default=True)
@click.option("--task-emb-path", default="libero_10_text_embs.pt", show_default=True)
@click.option("--log-video/--no-log-video", default=False, show_default=True)
def main(checkpoint_path, output_dir, device, episodes_per_task, max_steps, task_emb_path, log_video):
    """Load a checkpoint and run the 10-task LIBERO-Long evaluation protocol."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    with open(checkpoint_path, "rb") as f:
        payload = torch.load(f, pickle_module=dill, map_location="cpu", weights_only=False)

    cfg = payload["cfg"]
    workspace_cls = hydra.utils.get_class(cfg._target_)
    workspace = workspace_cls(cfg, output_dir=str(output_path))
    workspace: BaseWorkspace
    workspace.load_payload(payload, exclude_keys=None, include_keys=None)

    policy = workspace.ema_model if cfg.training.use_ema else workspace.model
    torch_device = torch.device(device)
    policy.to(torch_device)
    policy.eval()

    with open_dict(cfg.task.env_runner):
        cfg.task.env_runner.eval_episodes = episodes_per_task
        cfg.task.env_runner.max_steps = max_steps
        cfg.task.env_runner.task_emb_path = task_emb_path
        cfg.task.env_runner.log_video = log_video
        cfg.task.env_runner.log_wandb_video = False

    runner = hydra.utils.instantiate(cfg.task.env_runner, output_dir=str(output_path))
    result = runner.run(policy)

    json_result = {key: _jsonable(value) for key, value in result.items()}
    result_path = output_path / "eval_log.json"
    result_path.write_text(json.dumps(json_result, indent=2, ensure_ascii=False, sort_keys=True), encoding="utf-8")

    mean_success = float(json_result.get("test_mean_score", json_result.get("eval/mean_success_rate", 0.0)))
    click.echo(f"LIBERO-Long mean success rate: {mean_success:.4f}")
    click.echo(f"Results written to: {result_path}")


if __name__ == "__main__":
    main()
