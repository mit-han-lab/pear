from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from pathlib import Path

import tinker
from tinker_cookbook.completers import TinkerTokenCompleter
from tinker_cookbook.renderers.base import RenderContext
from tinker_cookbook.rl.rollout_strategy import RolloutResult, RolloutStrategy
from tinker_cookbook.rl.rollouts import do_single_rollout
from tinker_cookbook.rl.types import Env, EnvGroupBuilder, InitialObservationOverflow, StepResult

from pear.agent_loop.episode import EndReason, Episode
from pear.agent_loop.protocol import InvalidAction, JsonBlockProtocol
from pear.sim.env import EpisodeLost
from pear.utils.file_utils import append_line


class Conversation:
    """Append observations to the actual sampled prefix without retokenizing earlier answers."""

    def __init__(self, renderer, system: str, observation: list[dict]) -> None:
        self.renderer = renderer
        self.messages = [{"role": "system", "content": system}, {"role": "user", "content": observation}]
        self.prompt = renderer.build_generation_prompt(self.messages)
        self.initial_length = self.prompt.length

    def append_answer(self, tokens: list[int], text: str) -> None:
        self.prompt = self.prompt.append(tinker.EncodedTextChunk(tokens=tokens))
        self.messages.append({"role": "assistant", "content": text})

    def next_prompt(self, content: list[dict]) -> tinker.ModelInput:
        message = {"role": "user", "content": content}
        index = len(self.messages)
        # Native Qwen appends the standalone user header (no leading newline) after <|endoftext|>.
        after_endoftext = self.prompt.chunks[-1].tokens[-1] == getattr(self.renderer, "qwen_endoftext_id", None)
        rendered = self.renderer.render_message(
            message,
            RenderContext(
                idx=0 if after_endoftext else index, is_last=True, prev_message=self.messages[-1], last_user_index=index
            ),
        )
        if rendered.stop_overlap is not None:
            raise ValueError("overlapping stop sequences are unsupported for incremental observations")
        chunks = ([rendered.header] if rendered.header else []) + list(rendered.output)
        # The pinned cookbook exposes generation headers through this renderer method. Calling it avoids
        # re-rendering an assistant's empty thinking block into different token IDs.
        suffix = self.renderer._get_generation_suffix(
            "assistant",
            RenderContext(
                idx=index + 1, is_last=True, prev_message=message, last_user_index=index, in_last_assistant_turn=True
            ),
        )
        if suffix:
            chunks.append(tinker.EncodedTextChunk(tokens=suffix))
        chunks = [c for c in chunks if not isinstance(c, tinker.EncodedTextChunk) or c.tokens]
        return tinker.ModelInput(chunks=[*self.prompt.chunks, *chunks])

    def accept_observation(self, content: list[dict], prompt: tinker.ModelInput) -> None:
        self.messages.append({"role": "user", "content": content})
        self.prompt = prompt


class PearEnv(Env):
    """A PEAR episode exposed through the Cookbook's environment interface."""

    def __init__(self, config, task, session, renderer) -> None:
        self.config, self.task, self.session, self.renderer = config, task, session, renderer
        self.episode = Episode(dict(task.env_args))
        self.end_reason = EndReason.ENV
        self.conversation = None
        self.budget = int(session.config.get("response_budget") or config.data.max_response_length)
        if not 0 < self.budget <= config.data.max_response_length:
            raise ValueError("a family's response_budget must be positive and within the run's response_budget")

    @property
    def remaining(self) -> int:
        return self.budget - (self.conversation.prompt.length - self.conversation.initial_length)

    async def initial_observation(self):
        content, result = await self.session.open(self.episode)
        if result["done"]:
            self.episode.done, self.episode.success = True, Episode.is_success(result)
            return InitialObservationOverflow(reward=float(self.episode.success), metrics={"stop/tool_stopped": 1.0})
        system = self.session.system_prompt(result)
        self.conversation = await asyncio.to_thread(Conversation, self.renderer, system, content)
        if self.conversation.initial_length > self.config.data.max_prompt_length:
            raise ValueError(f"initial prompt needs {self.conversation.initial_length} tokens, above max_prompt_tokens")
        return self.conversation.prompt, self.renderer.get_stop_sequences()

    async def step(self, action, *, extra=None) -> StepResult:
        text = self.renderer.tokenizer.decode(action)
        remaining = self.remaining
        if not action or len(action) > remaining:
            raise ValueError("sampler returned an empty answer or exceeded the response budget")
        self.conversation.append_answer(action, text)
        append_line(
            Path(self.config.run_dir) / "turns.jsonl",
            json.dumps(
                {
                    "uid": self.episode.uid,
                    "env": self.task.env_args,
                    "turn": self.episode.num_chunks,
                    "text": text,
                }
            ),
        )
        # Budget exhaustion precedes parsing and execution, including a valid action at the final token.
        if len(action) == remaining:
            return self._finish(EndReason.BUDGET)
        think_end = self.config.tinker.think_end
        answer = text.rpartition(think_end)[2] if think_end else text
        blocks = JsonBlockProtocol.JSON_BLOCK_PATTERN.findall(answer)
        if not blocks:
            return self._finish(EndReason.PARSE)
        try:
            parsed = json.loads(blocks[-1])
        except json.JSONDecodeError:
            return self._finish(EndReason.PARSE)
        try:
            content, result = await self.session.step(self.episode, parsed)
        except InvalidAction:
            return self._finish(EndReason.PARSE)
        self.episode.update(result)
        if self.episode.done:
            return self._finish(EndReason.ENV)
        prompt = await asyncio.to_thread(self.conversation.next_prompt, content)
        if prompt.length - self.conversation.initial_length >= self.budget:
            return self._finish(EndReason.BUDGET)
        self.conversation.accept_observation(content, prompt)
        return StepResult(0.0, False, prompt, self.renderer.get_stop_sequences())

    def _finish(self, reason: EndReason) -> StepResult:
        self.end_reason = reason
        stop = {EndReason.ENV: "tool_stopped", EndReason.PARSE: "parse_error", EndReason.BUDGET: "max_tokens"}[reason]
        return StepResult(
            float(self.episode.success), True, self.conversation.prompt, [], metrics={f"stop/{stop}": 1.0}
        )

    async def close(self) -> None:
        await self.session.close(self.episode)


class PearEnvGroupBuilder(EnvGroupBuilder):
    """One task's group, sharing the dataset's simulator slots."""

    def __init__(self, config, task, session, renderer, slots, family_slots):
        self.config, self.task, self.session, self.renderer = config, task, session, renderer
        self.slots, self.family_slots = slots, family_slots

    async def make_envs(self):
        return [
            PearEnv(self.config, self.task, self.session, self.renderer)
            for _ in range(self.config.actor_rollout_ref.rollout.n)
        ]

    def logging_tags(self):
        return [self.task.data_source]


class PearSamplingClient:
    """Apply PEAR's remaining episode budget and sampling parameters."""

    def __init__(self, client, env):
        self.client, self.env = client, env

    async def sample(self, *, prompt, num_samples, sampling_params):
        rollout = self.env.config.actor_rollout_ref.rollout
        params = sampling_params.model_copy(
            update={
                "max_tokens": min(sampling_params.max_tokens, self.env.remaining),
                "top_p": rollout.top_p,
                "top_k": rollout.top_k,
            }
        )
        return await self.client.sample(prompt=prompt, num_samples=num_samples, sampling_params=params)


@dataclass(frozen=True)
class PearRollout(RolloutStrategy):
    """Collect Cookbook trajectories within PEAR's simulator limits."""

    async def execute(self, builder, policy):
        envs = await builder.make_envs()

        async def run(member):
            async with builder.family_slots, builder.slots:
                for attempt in range(3):
                    env = envs[member]
                    completer = TinkerTokenCompleter(
                        PearSamplingClient(policy.sampling_client, env),
                        max_tokens=env.budget,
                        temperature=policy.temperature,
                        context_window=env.config.actor_rollout_ref.rollout.max_model_len,
                    )
                    try:
                        trajectory = await do_single_rollout(completer, env)
                        append_line(
                            Path(env.config.run_dir) / "episodes.jsonl",
                            json.dumps(
                                {
                                    "episode": env.episode.record(),
                                    "end_reason": env.end_reason.value,
                                }
                            ),
                        )
                        return trajectory
                    except EpisodeLost:
                        if attempt == 2:
                            raise
                        envs[member] = PearEnv(env.config, env.task, env.session, env.renderer)
                    finally:
                        await env.close()

        async with asyncio.TaskGroup() as group:
            jobs = [group.create_task(run(member)) for member in range(len(envs))]
        return RolloutResult(trajectories=[job.result() for job in jobs], envs=envs, errors=[])
