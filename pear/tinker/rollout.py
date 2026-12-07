from __future__ import annotations

import asyncio
import functools
import json
import pkgutil
import time
from dataclasses import dataclass, field
from typing import Any
from uuid import uuid4

import tinker
from omegaconf import DictConfig, OmegaConf
from tinker_cookbook.completers import TokensWithLogprobs
from tinker_cookbook.renderers import Message, ParseTermination, Renderer
from tinker_cookbook.rl.types import Trajectory, Transition

from pear.agent_loop.episode import EndReason, Episode
from pear.agent_loop.protocol import InvalidAction, JsonBlockProtocol, NoAction
from pear.agent_loop.trajectory import TrajectoryShell
from pear.envs.conversation import EnvironmentConversation
from pear.sim.server import ServerPool
from pear.tinker.context import TokenContext
from pear.tinker.sampling_workers import SamplingWorkers
from pear.utils.logging_utils import get_logger

logger = get_logger(__name__, default_level="INFO")  # the run's session caps belong to its log


@dataclass
class TokenUsage:
    """The tokens the sampling calls of a rollout were billed for, by kind."""

    sampled: int = 0  # generated
    prefill: int = 0  # read as a prompt, the cached ones included
    cached_prefill: int = 0  # of them, the ones the prompt cache held

    def add(self, usage: TokenUsage) -> None:
        """Adds another rollout's tokens to these."""
        self.sampled += usage.sampled
        self.prefill += usage.prefill
        self.cached_prefill += usage.cached_prefill


@dataclass
class SampledTrajectory:
    """A trajectory as its rollout leaves it: the turns an update trains on, the episode's record and how it ended."""

    uid: str  # the prompt's id, shared by the n trajectories of a group
    data_source: str  # what the episode's metrics are filed under
    trajectory: Trajectory  # each turn's prompt and the answer sampled after it
    episode: Episode
    end_reason: EndReason
    response_token_n: int  # the tokens after the initial prompt
    usage: TokenUsage = field(default_factory=TokenUsage)  # of every run of the trajectory, the lost ones included
    task: str = ""  # the episode's task, as its family names it: what rollout/by_task files its progress under
    # when its first turn's sampling request was sent (this process's monotonic clock): the service keeps a
    # sequence's record only so long; None for one with no sampled turn
    sampled_at: float | None = None

    def record(self) -> TrajectoryRecord:
        """What a step's metrics read of the trajectory, without its turns (their tokens and frames)."""
        return TrajectoryRecord(
            uid=self.uid,
            data_source=self.data_source,
            task=self.task,
            success=bool(self.episode.success),
            end_reason=self.end_reason,
            response_token_n=self.response_token_n,
            turn_n=len(self.trajectory.transitions),
            usage=self.usage,
        )

    @staticmethod
    def group_age_s(group: list[SampledTrajectory]) -> float | None:
        """How long ago a group's earliest turn was sampled, None when none of its trajectories sampled one."""
        first_sampled_at = min((t.sampled_at for t in group if t.sampled_at is not None), default=None)
        return None if first_sampled_at is None else time.monotonic() - first_sampled_at

    @staticmethod
    def expired(group: list[SampledTrajectory], max_age_s: float | None) -> bool:
        """Whether a group's earliest turn was sampled more than ``max_age_s`` ago, never without a limit."""
        age = SampledTrajectory.group_age_s(group)
        return max_age_s is not None and age is not None and age > max_age_s


@dataclass
class TrajectoryRecord:
    """A judged trajectory as the step's metrics keep it: a group without signal is kept as these alone."""

    uid: str
    data_source: str
    task: str
    success: bool
    end_reason: EndReason
    response_token_n: int
    turn_n: int
    usage: TokenUsage


class SamplingWeights:
    """The weights every turn of a group samples on: its issue version's, whatever is published meanwhile."""

    def __init__(self, sampler: tinker.SamplingClient | SamplingWorkers, version: int) -> None:
        # one version for the whole group: no turn's prompt loses its prefill cache to a change of weights
        self.sampler, self.version = sampler, version

    @classmethod
    def of(cls, sampler: tinker.SamplingClient | SamplingWorkers | SamplingWeights, version: int) -> SamplingWeights:
        """Returns ``sampler`` as weights: itself if it is, else weights of ``version``."""
        return sampler if isinstance(sampler, SamplingWeights) else cls(sampler, version)

    def retire(self, oldest: int) -> None:
        """No group samples on a version before ``oldest`` any more: sampling workers let go of them."""
        if isinstance(self.sampler, SamplingWorkers):
            self.sampler.retire(oldest)

    def acquire_lane(self) -> int:
        """A new group's lane: of workers, the one with the fewest groups now; a single client's only one."""
        # every turn of the group on one worker: a worker's loss fails its own groups alone
        return self.sampler.acquire_lane() if isinstance(self.sampler, SamplingWorkers) else 0

    def release_lane(self, lane: int) -> None:
        """The group of ``lane`` has ended."""
        if isinstance(self.sampler, SamplingWorkers):
            self.sampler.release_lane(lane)

    def at(self, lane: int) -> Any:
        """The client a turn of ``lane`` samples on: of workers, its worker's, on these weights."""
        if isinstance(self.sampler, SamplingWorkers):
            return self.sampler.lane(lane, self.version)
        return self.sampler


class TrajectoryRollout:
    """One trajectory of an episode, every turn on its group's sampling weights."""

    # the least room a turn is sampled with: the service refuses a prompt that leaves the context almost no room
    MIN_TURN_TOKENS = 64
    SHELL = TrajectoryShell(logger)  # restarts, the turn log, PARSE_FAILURE and EPISODE_END, as every backend's

    def __init__(
        self,
        config: DictConfig,
        conversation: EnvironmentConversation,
        renderer: Renderer,
        weights: SamplingWeights,
        env_args: dict[str, Any],
        lane: int,
        group_usage: TokenUsage | None,
    ) -> None:
        self.config = config
        self.conversation = conversation  # the episode's environment family
        self.renderer = renderer
        self.weights = weights  # the group's, of the version it was issued on
        self.lane = lane  # of sampling workers, the one every turn of the trajectory samples on
        self.env_args = env_args
        self.usage = TokenUsage()
        # the group's tokens, each sampling request's added once its answer is back: of a group cancelled under way
        # (an async restart), what it had received by then, the requests in flight not counted
        self.group_usage = group_usage
        self.sampled_at: float | None = None  # when the run under way sent its first sampling request
        # a family may stop its episodes before the run's response length (its tool config's response_budget)
        self.response_budget = int(conversation.config.get("response_budget") or config.rollout.max_response_tokens)

    async def run(self, uid: str, data_source: str, step: int) -> SampledTrajectory:
        """Runs the trajectory to its end and returns it, recorded under the group's ``uid`` and issue ``step``."""
        # each run of the trajectory is an episode of its own, which the conversation closes however the run ends
        episode, (transitions, end_reason, response_token_n) = await self.SHELL.play(
            self.env_args, self._play, self.conversation.close
        )
        record = self.SHELL.end(episode, end_reason, self.conversation.env_class.task_name(episode.env_args), uid, step)

        return SampledTrajectory(
            uid=uid,
            data_source=data_source,
            trajectory=Trajectory(transitions=transitions, final_ob=tinker.ModelInput.empty()),
            episode=episode,
            end_reason=end_reason,
            response_token_n=response_token_n,
            usage=self.usage,
            task=record["task"],
            sampled_at=self.sampled_at,
        )

    async def _play(self, episode: Episode) -> tuple[list[Transition], EndReason, int]:
        """Plays one episode from its open to its end and returns its turns, how it ended and its response tokens."""
        self.sampled_at = None
        # the initial observation: the task instruction and the first frames
        content, result = await self.conversation.open(episode)
        context = TokenContext(self.renderer, OmegaConf.to_container(self.config.model.render_kwargs))
        prompt = await asyncio.to_thread(context.open, self.conversation.system_prompt(result), content)
        # the episode's response tokens, within what the model's training takes of one sequence
        budget = min(self.response_budget, self.config.model.max_context - context.prompt_token_n)
        transitions: list[Transition] = []

        while True:
            # a turn may use all of the episode's remaining budget: there is no cap per turn
            answer = await self._sample(prompt, budget - context.response_token_n)
            transitions.append(Transition(ob=prompt, ac=answer, reward=0.0, episode_done=False))
            context.add_answer(answer.tokens)
            if self.SHELL.logs_turns():
                text = functools.partial(self.renderer.tokenizer.decode, answer.tokens)
                await asyncio.to_thread(self.SHELL.log_turn, episode, text)
            if context.response_token_n >= budget:  # this turn used up the episode's token budget
                end_reason = EndReason.BUDGET
                break

            message, termination = await asyncio.to_thread(self.renderer.parse_response, answer.tokens)
            action = self._action(episode, message, termination)
            if action is None:
                end_reason = EndReason.PARSE
                break

            try:
                content, result = await self.conversation.step(episode, action)
            except InvalidAction as exc:  # the block is not a valid action: the family's reason
                self.SHELL.parse_failure(episode, str(exc))
                end_reason = EndReason.PARSE
                break
            episode.update(result)
            if episode.done:
                end_reason = EndReason.ENV
                break

            prompt = await asyncio.to_thread(context.resume, message, content)
            # the next user turn leaves the budget too little room for an answer: no turn reads it
            if budget - context.response_token_n < self.MIN_TURN_TOKENS:
                end_reason = EndReason.BUDGET
                break

        # the reward is the environment's success
        transitions[-1].reward, transitions[-1].episode_done = float(episode.success), True

        return transitions, end_reason, context.response_token_n

    async def _sample(self, prompt: tinker.ModelInput, max_tokens: int) -> TokensWithLogprobs:
        """Returns the model's answer to ``prompt``, at most ``max_tokens`` tokens, on the group's weights."""
        sampling_client = self.weights.at(self.lane)
        if self.sampled_at is None:
            self.sampled_at = time.monotonic()
        response = await sampling_client.sample(
            prompt=prompt,
            num_samples=1,
            sampling_params=tinker.SamplingParams(
                max_tokens=max_tokens,
                stop=self.renderer.get_stop_sequences(),
                **OmegaConf.to_container(self.config.rollout.sampling),
            ),
        )
        [sequence] = response.sequences

        billed_usage = TokenUsage(len(sequence.tokens), prompt.length, response.prompt_cache_hit_tokens)
        self.usage.add(billed_usage)
        if self.group_usage is not None:
            self.group_usage.add(billed_usage)

        return TokensWithLogprobs(
            tokens=sequence.tokens,
            maybe_logprobs=sequence.logprobs,
            stop_reason=sequence.stop_reason,
            sequence_id=sequence.sequence_id,
        )

    def _action(self, episode: Episode, message: Message, termination: ParseTermination) -> Any | None:
        """Returns the action of an answer's last json block, or None, its reason logged, for an answer without one."""
        answer = self._answer(message)

        if not termination.is_clean:
            reason = "the answer does not end its turn"
        else:
            try:
                return json.loads(JsonBlockProtocol.action_block(answer))
            except NoAction as exc:
                reason = str(exc)

        self.SHELL.parse_failure(episode, reason, answer)

        return None

    @staticmethod
    def _answer(message: Message) -> str:
        """Returns what a parsed message says after its thinking: the text that follows its last thinking part."""
        content = message["content"]
        if isinstance(content, str):  # no part of it is thinking
            return content

        texts: list[str] = []
        for part in content:
            if part["type"] == "thinking":
                texts = []
            elif part["type"] == "text":
                texts.append(part["text"])

        return "".join(texts)


class Rollout:
    """A run's rollout: its environment families' servers, held for the run, and each episode's group."""

    def __init__(self, config: DictConfig, renderer: Renderer) -> None:
        self.config = config
        self.renderer = renderer
        self.tool_configs = EnvironmentConversation.configs(config.rollout.tool_config_path)
        # a server pool for the env class of each tool, started before the conversations, whose clients find the pools
        # by name, and held for the run: Ray ends an actor nobody holds a handle of
        self.server_pools = [
            ServerPool.start(pkgutil.resolve_name(tool_config["env_class"]), tool_config)
            for tool_config in self.tool_configs
        ]
        # by env class, as an episode file names its family
        self.conversations = {
            tool_config["env_class"]: EnvironmentConversation(tool_config) for tool_config in self.tool_configs
        }
        self.session_slots = asyncio.Semaphore(config.rollout.max_inflight_sessions)

    def session_caps(self) -> dict[str, int]:
        """The session cap of every family of the run that sets one (BaseEnv.session_cap), by its env class."""
        session_caps = {
            tool_config["env_class"]: pkgutil.resolve_name(tool_config["env_class"]).session_cap(tool_config)
            for tool_config in self.tool_configs
        }
        session_caps = {env_class: cap for env_class, cap in session_caps.items() if cap is not None}
        logger.info("Session caps by tool: %s", session_caps)
        # a group's rollout.n sessions start together: a cap under them would never start one
        rollout_n = self.config.rollout.n
        for env_class, cap in session_caps.items():
            if cap < rollout_n:
                raise ValueError(f"the session cap {cap} of {env_class} is under rollout.n={rollout_n}: no group fits")

        return session_caps

    def group_caps(self) -> dict[str, int]:
        """The groups of every capped family that may run at once, by its env class: its session cap over rollout.n."""
        return {env_class: cap // self.config.rollout.n for env_class, cap in self.session_caps().items()}

    async def group(
        self,
        sampler: tinker.SamplingClient | SamplingWorkers | SamplingWeights,
        env_class: str,
        env_args: dict[str, Any],
        data_source: str,
        step: int,
        usage: TokenUsage | None = None,
    ) -> list[SampledTrajectory]:
        """Returns the rollout.n trajectories of one episode on one lane, the first that fails ending the others."""
        # ``usage`` adds up the group's tokens as each sampling request's answer comes back, so that a cancelled
        # group's are known up to its cancellation
        uid = uuid4().hex
        weights = SamplingWeights.of(sampler, step)
        lane = weights.acquire_lane()

        try:
            async with asyncio.TaskGroup() as task_group:
                tasks = [
                    task_group.create_task(
                        self._trajectory(weights, env_class, env_args, uid, data_source, step, usage, lane)
                    )
                    for _ in range(self.config.rollout.n)
                ]
        finally:
            weights.release_lane(lane)

        return [task.result() for task in tasks]

    async def _trajectory(
        self,
        weights: SamplingWeights,
        env_class: str,
        env_args: dict[str, Any],
        uid: str,
        data_source: str,
        step: int,
        usage: TokenUsage | None,
        lane: int,
    ) -> SampledTrajectory:
        """Returns one trajectory of an episode on its group's lane, run once a session is free."""
        async with self.session_slots:
            trajectory_rollout = TrajectoryRollout(
                self.config,
                self.conversations[env_class],
                self.renderer,
                weights,
                env_args,
                lane=lane,
                group_usage=usage,
            )

            return await trajectory_rollout.run(uid, data_source, step)
