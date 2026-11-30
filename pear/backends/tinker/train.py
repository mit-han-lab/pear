from __future__ import annotations

from omegaconf import OmegaConf
from tinker_cookbook.rl import train as cookbook

from .rollout import PearRollout
from .runtime import PearDatasetBuilder


async def train(config, tool_configs):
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
            learning_rate=config.actor_rollout_ref.actor.optim.lr,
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
            ),
            wandb_project=config.trainer.project_name if "wandb" in config.trainer.logger else None,
            wandb_name=config.trainer.experiment_name,
        )
    )
