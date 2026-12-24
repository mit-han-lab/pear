"""Train PEAR episodes through Tinker Cookbook."""

from __future__ import annotations

import asyncio
import os
import sys
from contextlib import closing
from pathlib import Path

from omegaconf import OmegaConf
from tinker_cookbook.rl import train as cookbook

from pear.utils.file_lock import FileLock
from pear.utils.file_utils import write_text_atomically

from .rollout import PearRollout
from .runtime import PearDatasetBuilder, SimulatorRuntime


def load_config(overrides: list[str]):
    root = Path(__file__).resolve().parents[2]
    layers = [OmegaConf.load(root / "configs" / f"{name}.yaml") for name in ("base", "training")]
    options = OmegaConf.from_dotlist([arg.lstrip("+") for arg in overrides])
    for layer in layers:
        layer.pop("defaults", None)
        layer.pop("hydra", None)
    config = OmegaConf.merge(*layers, options)
    config.tinker = OmegaConf.merge(
        {"rank": 32, "max_sessions": 64, "sampling_steps_ahead": 1},
        config.tinker,
    )
    if config.trainer.v1.sampler.max_inflight_sessions is not None:
        config.tinker.max_sessions = config.trainer.v1.sampler.max_inflight_sessions
    if not config.tinker.get("model_revision") or not config.tinker.get("renderer"):
        raise ValueError("the model recipe must supply Tinker's model revision and renderer")
    rollout = config.actor_rollout_ref.rollout
    if rollout.max_model_len < config.data.max_prompt_length + config.data.max_response_length:
        raise ValueError("max_model_len must accommodate the prompt and response budgets")
    if min(config.tinker.rank, config.tinker.max_sessions) < 1:
        raise ValueError("Tinker rank and session capacity must be positive")
    if rollout.n < 2:
        raise ValueError("Tinker training requires at least two rollouts per group")
    if config.data.train_batch_size < 1:
        raise ValueError("train_batch_size must be positive")
    if config.algorithm.get("adv_estimator", "grpo") != "grpo":
        raise ValueError("Tinker training requires algorithm.adv_estimator=grpo")
    actor = config.actor_rollout_ref.actor
    if actor.entropy_coeff != 0:
        raise ValueError("Tinker training requires actor.entropy_coeff=0")
    if actor.use_kl_loss:
        raise ValueError("Tinker training requires actor.use_kl_loss=false")
    if actor.get("ppo_mini_batch_size", config.data.train_batch_size) != config.data.train_batch_size:
        raise ValueError("Tinker training requires actor.ppo_mini_batch_size to equal data.train_batch_size")
    if config.trainer.val_only:
        raise ValueError("The Tinker training entry point does not support trainer.val_only=true")
    if config.trainer.val_before_train:
        raise ValueError("The Tinker training entry point does not support trainer.val_before_train=true")
    if config.trainer.test_freq > 0:
        raise ValueError("The Tinker training entry point does not support a positive trainer.test_freq")
    if config.trainer.get("resume_mode", "auto") != "auto":
        raise ValueError("Tinker training requires trainer.resume_mode=auto. Start in a fresh directory for a new run.")
    if config.trainer.get("resume_from_path") is not None:
        raise ValueError(
            "Tinker training does not support trainer.resume_from_path. "
            "To start from weights, set MODEL and use a fresh checkpoint directory."
        )
    os.environ.update(OmegaConf.to_container(config.ray_kwargs.ray_init.runtime_env.env_vars, resolve=True))
    return config


async def train(config, tool_configs):
    actor = config.actor_rollout_ref.actor
    optim = actor.optim
    betas = optim.get("betas", [0.9, 0.999])
    await cookbook.main(
        cookbook.Config(
            dataset_builder=PearDatasetBuilder(
                config=OmegaConf.to_container(config, resolve=False),
                tool_configs=tool_configs,
            ),
            model_name=config.tinker.base_model,
            renderer_name=config.tinker.renderer,
            recipe_name="pear",
            log_path=config.trainer.default_local_dir,
            learning_rate=optim.lr,
            adam_kwargs={
                "beta1": betas[0],
                "beta2": betas[1],
                "eps": optim.get("eps", 1e-8),
                "weight_decay": optim.get("weight_decay", 0.01),
                "grad_clip_norm": optim.get("clip_grad", 1.0),
            },
            normalize_advantages=config.algorithm.get("norm_adv_by_std_in_grpo", True),
            loss_reduction={"token-mean": "token_mean", "token-sum": "sum"}[actor.get("loss_agg_mode", "token-mean")],
            lora_rank=config.tinker.rank,
            load_checkpoint_path=config.tinker.get("load_checkpoint_path"),
            max_tokens=config.data.max_response_length,
            temperature=config.actor_rollout_ref.rollout.temperature,
            max_steps=config.trainer.total_training_steps,
            num_epochs=config.trainer.total_epochs,
            save_every=config.trainer.save_freq,
            eval_every=0,
            remove_constant_reward_groups=config.algorithm.filter_groups.enable,
            loss_fn_config={"kl_coeff": 0.0},
            rollout_error_tolerance=PearRollout(),
            async_config=cookbook.AsyncConfig(
                groups_per_batch=config.data.train_batch_size,
                sampling_steps_ahead=config.tinker.sampling_steps_ahead,
                require_full_batches=True,
            ),
            wandb_project=config.trainer.project_name if "wandb" in config.trainer.logger else None,
            wandb_name=config.trainer.experiment_name,
        )
    )


def main():
    config = load_config(sys.argv[1:])
    run_dir = Path(config.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    with closing(FileLock(run_dir / "run.lock")):
        write_text_atomically(run_dir / "training.yaml", OmegaConf.to_yaml(config))
        with SimulatorRuntime(config) as runtime:
            asyncio.run(train(config, runtime.tool_configs))


if __name__ == "__main__":
    main()
