from __future__ import annotations

import asyncio
import json
import time
from collections import deque
from pathlib import Path

import tinker

from pear.eval.records import EvaluationRecords
from pear.utils.file_utils import append_line, write_text_atomically

from .loss import PearLoss, training_batches
from .pool import RolloutPool
from .rollout import EpisodeRollout
from .state import Checkpoints, RunState


async def update_policy(client, batches, config, normalizer):
    """Submit bounded, ordered model work and one optimizer update for the whole statistical batch."""
    pending, metrics, optimizer = deque(), {"training_request_metrics": []}, None
    actor = config.actor_rollout_ref.actor
    adam = tinker.AdamParams(
        learning_rate=actor.optim.lr,
        beta1=actor.optim.betas[0],
        beta2=actor.optim.betas[1],
        eps=1e-8,  # torch.optim.AdamW's default, also used by the verl recipe
        weight_decay=actor.optim.weight_decay,
        grad_clip_norm=actor.grad_clip,
    )

    async def collect(future):
        result = await asyncio.shield(future)
        metrics["training_request_metrics"].append(dict(result.metrics))
        for key, value in result.metrics.items():
            if (key.endswith(":sum") or key in {"loss", "score_correction"}) and type(value) in (int, float):
                metrics[key] = metrics.get(key, 0.0) + value

    try:
        for batch in batches:
            if len(pending) >= config.tinker.train_inflight_requests:
                await collect(pending.popleft())
            # The SDK orders forward/backward calls and optimizer requests on this client.
            if config.tinker.objective == "stable_reinforce":
                future = client.forward_backward(batch, "stable_reinforce", loss_fn_config={"kl_coeff": 0.0})
            else:
                future = PearLoss(normalizer).forward_backward(client, batch)
            pending.append(asyncio.ensure_future(future))
        optimizer = asyncio.ensure_future(client.optim_step(adam))
        while pending:
            await collect(pending.popleft())
        update = await asyncio.shield(optimizer)
        metrics.update({f"optimizer/{key}": value for key, value in update.metrics.items()})
        return metrics
    finally:
        remaining = [*pending, *([optimizer] if optimizer is not None else [])]
        if remaining:
            await asyncio.gather(*remaining, return_exceptions=True)


async def train(config, runtime, dataset, renderer, service, initial_model=None):
    checkpoints = Checkpoints(config)
    restored = checkpoints.load()
    state, model_path = restored if restored else (RunState(), initial_model)
    if restored and state.step >= config.trainer.total_training_steps:
        return
    if restored:
        client = await service.create_training_client_from_state_with_optimizer(
            model_path, base_model=config.tinker.base_model
        )
    elif model_path:
        client = await service.create_training_client_from_state(model_path, base_model=config.tinker.base_model)
    else:
        client = await service.create_lora_training_client(
            base_model=config.tinker.base_model,
            rank=config.tinker.rank,
            seed=state.seed if config.data.seed is None else config.data.seed,
            train_mlp=True,
            train_attn=True,
            train_unembed=True,
        )
    info = client.get_info()
    if not info.is_lora or info.lora_rank != config.tinker.rank:
        raise ValueError(f"the training checkpoint must use LoRA rank {config.tinker.rank}; received {info.lora_rank}")
    if not restored:
        await checkpoints.save(client, state)
    native = config.tinker.objective == "stable_reinforce"
    sampler = await client.save_weights_and_get_sampling_client(kind="inflight", record_stability_info=native)
    if restored and native:
        # Stability records belong to the previous service session. Restore the optimizer and task order,
        # then resample whole groups. Update only local state after the remote restore has succeeded.
        for suffix in ("episodes", "generated_tokens"):
            key = f"resume_discarded_{suffix}"
            state.counters[key] = state.counters.get(key, 0) + state.counters.pop(f"pending_{suffix}", 0)
        for group in state.groups:
            group.dispatch_step = state.step
    rollout = EpisodeRollout(config, renderer, runtime.sessions)
    pool = RolloutPool(config, dataset.tasks, rollout, sampler, runtime.caps, state)
    pool.start()
    try:
        while state.step < config.trainer.total_training_steps:
            started = time.monotonic()
            groups = await pool.take_batch(final=state.step + 1 == config.trainer.total_training_steps)
            if groups is None:
                break
            checkpoints.save_pending(state, groups)
            normalizer, batches = training_batches(groups, config)
            loss_metrics = await update_policy(client, batches, config, normalizer)
            # Publish before stamping newly dispatched groups with this version.
            pool.sampler = await client.save_weights_and_get_sampling_client(
                kind="inflight", record_stability_info=native
            )
            state.step += 1
            pool.update_completed()
            if state.step % config.trainer.save_freq == 0 or state.step == config.trainer.total_training_steps:
                await checkpoints.save(client, state)
            trajectories = [t for group in groups for t in group.trajectories]
            metrics = {
                "step": state.step,
                "seconds": time.monotonic() - started,
                "generated_tokens": normalizer,
                "sampling_requests": sum(len(t.turns) for t in trajectories),
                "prompt_tokens": sum(turn.prompt_tokens for t in trajectories for turn in t.turns),
                "cached_prompt_tokens": sum(turn.cached_prompt_tokens for t in trajectories for turn in t.turns),
                "train_batch_success": sum(t.reward for t in trajectories) / len(trajectories),
                "max_sample_age": max(state.step - 1 - g.dispatch_step for g in groups),
                **state.counters,
                **loss_metrics,
            }
            append_line(Path(config.run_dir) / "metrics.jsonl", json.dumps(metrics))
            print(json.dumps(metrics), flush=True)
        if checkpoints.reference()["step"] != state.step:
            await checkpoints.save(client, state)
    finally:
        await pool.close()


async def evaluate(config, runtime, dataset, renderer, service, model_path=None):
    if model_path and tinker.ParsedCheckpointTinkerPath.from_tinker_path(model_path).checkpoint_type == "training":
        client = await service.create_training_client_from_state(model_path, base_model=config.tinker.base_model)
        sampler = await client.save_weights_and_get_sampling_client(kind="snapshot")
    else:
        sampler = await service.create_sampling_client(
            model_path=model_path, base_model=None if model_path else config.tinker.base_model
        )
    rollout = EpisodeRollout(config, renderer, runtime.sessions)
    slots = asyncio.Semaphore(config.tinker.max_sessions)
    family_slots = {name: asyncio.Semaphore(cap) for name, cap in runtime.caps.items()}
    step = config.trainer.eval_step
    directory = Path(config.trainer.validation_data_dir)
    directory.mkdir(parents=True, exist_ok=True)
    records_path, summary_path = directory / f"eval_{step}.jsonl", directory / f"eval_{step}_summary.json"
    summary_path.unlink(missing_ok=True)
    records_path.write_text("")

    async def run(task, member):
        async with slots, family_slots[task.env_class]:
            uid = f"eval_{task.index}"
            trajectory = await rollout.run(task, sampler, uid, member, evaluation=True)
            [record] = EvaluationRecords.assemble(
                step,
                [uid],
                [trajectory.reward],
                [len(trajectory.turns)],
                [task.data_source],
                [
                    {
                        "episode": trajectory.episode.record(),
                        "end_reason": trajectory.end_reason.value,
                        "reward_extra_info": {"success": trajectory.reward, "done": float(trajectory.episode.done)},
                    }
                ],
                [trajectory.initial_text],
                ["\n".join(t.text for t in trajectory.turns)],
            )
            append_line(records_path, json.dumps(record))
            return record

    jobs = [
        asyncio.create_task(run(task, member))
        for task in dataset.tasks
        for member in range(config.actor_rollout_ref.rollout.n)
    ]
    try:
        records = await asyncio.gather(*jobs)
    finally:
        for job in jobs:
            job.cancel()
        await asyncio.gather(*jobs, return_exceptions=True)
    summary = EvaluationRecords.summarize(step, records)
    write_text_atomically(summary_path, json.dumps(summary, indent=2))
    print(json.dumps(summary), flush=True)
