from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from omegaconf import OmegaConf


def load_config(mode: str, overrides: list[str]):
    """Read the same PEAR settings and shell-recipe overrides without importing verl's GPU stack."""
    if mode not in ("training", "embodied"):
        raise ValueError("select Tinker through an existing training or evaluation recipe with BACKEND=tinker")
    root = Path(__file__).resolve().parents[2]
    layers = [OmegaConf.load(root / "configs" / f"{name}.yaml") for name in ("base", mode)]
    options = OmegaConf.from_dotlist([arg.lstrip("+") for arg in overrides])
    layers.append(OmegaConf.load(options.tinker.model_config))
    for layer in layers:
        layer.pop("defaults", None)
        layer.pop("hydra", None)
    config = OmegaConf.merge(*layers, options)
    # Backend settings only; tasks, budgets and optimizer settings come from the shared recipe.
    config.tinker = OmegaConf.merge(
        {
            "objective": "stable_reinforce",
            "rank": 32,
            "max_sessions": 64,
            "train_request_tokens": 262144,
            "train_inflight_requests": 2,
        },
        config.get("tinker", {}),
    )
    if config.tinker.objective not in ("stable_reinforce", "pear"):
        raise ValueError("tinker.objective must be stable_reinforce or pear")
    if config.trainer.v1.sampler.max_inflight_sessions is not None:
        config.tinker.max_sessions = config.trainer.v1.sampler.max_inflight_sessions
    if not config.tinker.get("model_revision") or not config.tinker.get("renderer"):
        raise ValueError("the model recipe must supply Tinker's model revision and renderer")
    rollout = config.actor_rollout_ref.rollout
    if rollout.max_model_len < config.data.max_prompt_length + config.data.max_response_length:
        raise ValueError("max_model_len must accommodate the prompt and response budgets")
    if min(config.tinker.rank, config.tinker.max_sessions, config.tinker.train_inflight_requests) < 1:
        raise ValueError("Tinker rank, session capacity and request concurrency must be positive")
    if config.tinker.train_request_tokens < rollout.max_model_len:
        raise ValueError("tinker.train_request_tokens must accommodate a full context")
    if mode == "training":
        actor = config.actor_rollout_ref.actor
        correction = config.algorithm.rollout_correction
        if (
            config.algorithm.adv_estimator != "grpo"
            or not correction.bypass_mode
            or correction.loss_type != "reinforce"
            or not correction.score_centering
            or actor.loss_agg_mode != "token-mean"
            or actor.entropy_coeff
            or actor.use_kl_loss
            or config.algorithm.use_kl_in_reward
        ):
            raise ValueError("the Tinker adapter expects PEAR's group-relative, token-mean REINFORCE recipe")
        if rollout.n < 2 or rollout.temperature != 1 or rollout.top_p != 1 or rollout.top_k != -1:
            raise ValueError("PEAR training requires groups of at least two and untruncated unit-temperature sampling")
        if actor.ppo_epochs != 1 or actor.ppo_mini_batch_size != config.data.train_batch_size:
            raise ValueError("Tinker requires the recipe's single full-batch optimizer update")
        if (
            actor.optim.optimizer != "AdamW"
            or actor.optim.lr_scheduler_type != "constant"
            or actor.optim.lr_warmup_steps > 0
            or actor.optim.lr_warmup_steps_ratio
        ):
            raise ValueError("Tinker supports the recipe's constant-rate AdamW optimizer without warmup")
        if actor.optim.get("override_optimizer_config"):
            raise ValueError("Tinker uses the shared AdamW settings without optimizer-specific overrides")
        if actor.policy_loss.rollout_correction != correction:
            raise ValueError("the actor and driver must use the same score-centering settings")
        if config.trainer.val_before_train or config.trainer.test_freq != -1:
            raise ValueError("use the existing evaluation recipes for Tinker checkpoint evaluation")
        if config.algorithm.filter_groups.max_num_gen_batches:
            raise ValueError("Tinker uses the recipe's unbounded replacement of constant-reward groups")
        if (
            min(
                config.trainer.save_freq,
                config.trainer.max_actor_ckpt_to_keep,
                config.trainer.total_training_steps,
                config.trainer.total_epochs,
                config.data.train_batch_size,
            )
            < 1
        ):
            raise ValueError("training, epoch, batch and checkpoint limits must be positive")
        if config.trainer.v1.separate_async.parameter_sync_step != 1:
            raise ValueError("Tinker publishes weights after each optimizer update")
        if config.trainer.v1.sampler.max_off_policy_strategy != "drop":
            raise ValueError("Tinker requires PEAR's drop strategy for stale groups")
        if config.algorithm.filter_groups.metric != "reward":
            raise ValueError("Tinker filters groups by reward")
        if config.tinker.objective == "pear":
            k = rollout.topk_log_probs
            if k < 1:
                raise ValueError("the explicit PEAR loss requires sampler head probabilities")
            if k > 20 and config.data.max_response_length * k > 1000:
                raise ValueError(
                    f"The explicit PEAR loss needs top-{k} sampling, which Tinker limits to "
                    f"{1000 // k} generated tokens per request. Use the default tinker.objective=stable_reinforce "
                    "for full-length generation, or explicitly reduce the reference objective's head width."
                )
    # The existing simulator configs resolve their variables on the coordinator as well as on Ray workers.
    os.environ.update(OmegaConf.to_container(config.ray_kwargs.ray_init.runtime_env.env_vars, resolve=True))
    return config


def signature(config) -> str:
    """Reject a resume with different tasks, observations or optimization settings."""
    settings = {
        "data": OmegaConf.to_container(config.data, resolve=True),
        "algorithm": OmegaConf.to_container(config.algorithm, resolve=True),
        "actor": OmegaConf.to_container(config.actor_rollout_ref.actor, resolve=True),
        "rollout": OmegaConf.to_container(config.actor_rollout_ref.rollout, resolve=False),
        "model": dict(config.tinker),
    }
    for key in ("max_sessions", "train_request_tokens", "train_inflight_requests"):
        settings["model"].pop(key)
    settings["data"].pop("val_files", None)
    settings["files"] = {
        path: hashlib.sha256(Path(path).read_bytes()).hexdigest()
        for path in [*config.data.train_files, config.actor_rollout_ref.rollout.multi_turn.tool_config_path]
    }
    return hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()
