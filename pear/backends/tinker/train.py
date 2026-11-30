from __future__ import annotations

import asyncio
import json
from pathlib import Path

import tinker
from omegaconf import OmegaConf
from tinker_cookbook.completers import TinkerTokenCompleter
from tinker_cookbook.rl import train as cookbook

from pear.eval.records import EvaluationRecords
from pear.utils.file_utils import append_line, write_text_atomically

from .rollout import PearRollout
from .runtime import PearDatasetBuilder


async def train(config, tool_configs, initial_model=None):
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
            load_checkpoint_path=initial_model,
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


async def evaluate(config, dataset, service, model_path=None):
    if model_path and tinker.ParsedCheckpointTinkerPath.from_tinker_path(model_path).checkpoint_type == "training":
        client = await service.create_training_client_from_state(model_path, base_model=config.tinker.base_model)
        sampler = await client.save_weights_and_get_sampling_client(kind="snapshot")
    else:
        sampler = await service.create_sampling_client(
            model_path=model_path, base_model=None if model_path else config.tinker.base_model
        )
    policy = TinkerTokenCompleter(
        sampler,
        max_tokens=config.data.max_response_length,
        temperature=config.actor_rollout_ref.rollout.temperature,
    )
    step = config.trainer.eval_step
    directory = Path(config.trainer.validation_data_dir)
    directory.mkdir(parents=True, exist_ok=True)
    records_path, summary_path = directory / f"eval_{step}.jsonl", directory / f"eval_{step}_summary.json"
    summary_path.unlink(missing_ok=True)
    records_path.write_text("")

    async def run(task):
        result = await PearRollout().execute(dataset.group(task, size=1), policy)
        [trajectory], [env] = result.trajectories, result.envs
        reward = float(env.episode.success)
        [record] = EvaluationRecords.assemble(
            step,
            [f"eval_{task.index}"],
            [reward],
            [len(trajectory.transitions)],
            [task.data_source],
            [
                {
                    "episode": env.episode.record(),
                    "end_reason": env.end_reason.value,
                    "reward_extra_info": {"success": reward, "done": float(env.episode.done)},
                }
            ],
            [env.initial_text],
            ["\n".join(dataset.renderer.tokenizer.decode(t.ac.tokens) for t in trajectory.transitions)],
        )
        append_line(records_path, json.dumps(record))
        return record

    async with asyncio.TaskGroup() as group:
        jobs = [
            group.create_task(run(task)) for task in dataset.tasks for _ in range(config.actor_rollout_ref.rollout.n)
        ]
    summary = EvaluationRecords.summarize(step, [job.result() for job in jobs])
    write_text_atomically(summary_path, json.dumps(summary, indent=2))
    print(json.dumps(summary), flush=True)
