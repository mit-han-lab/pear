from __future__ import annotations

import asyncio
import json
import time
import types
import weakref
from typing import Any

import tinker
import torch
from omegaconf import DictConfig, OmegaConf
from PIL import Image
from tinker_cookbook.renderers import Message, Renderer
from tinker_cookbook.rl.types import Trajectory

from fake_sampling import FakeSampler
from pear.agent_loop.episode import EndReason, Episode
from pear.sim.env import EpisodeLost, StatelessEnv
from pear.tinker.context import TokenContext
from pear.tinker.rollout import SampledTrajectory, TokenUsage
from pear.utils.system_utils import BYTES_PER_MIB

MODEL = "thinkingmachines/Inkling-2-Mini"  # a model whose renderer's prompts extend each other
FRAME_SIZE = (64, 48)  # of the toy env's frames: small, so that a prompt is short
ZERO_ACTION = {"arm": {"x": 0.0}, "gripper": {"width": 0.0}}  # an action of the toy env that moves nothing
THINKING = "The cube is ahead; the arm moves toward it."
SELF_CANCEL = "a group that cancels its own task"  # a ScriptedRollout outcome
SESSION_ID = "session-1"  # the recording clients' session
PLAY_TIMEOUT_S = 10.0  # for a test's run that should end at once
# sampling workers that are not started: their lanes alone, any valid settings
WORKER_SETTINGS = {
    "max_restarts": 0,
    "heartbeat_s": 1.0,
    "stall_s": 10.0,
    "request_timeout_s": 10.0,
    "send_budget_bytes": BYTES_PER_MIB,
}


class ToyEnv(StatelessEnv):
    """An env class with a conversation and no simulator: its client is scripted."""

    CLIENT_CLASS_PATH = "tinker_rigs.ScriptedEnvClient"
    SCHEMA = {"arm": ("x",), "gripper": ("width",)}
    CAMERAS = ("front", "wrist")
    ENVIRONMENT_PROMPT = "- front: a fixed camera."

    @classmethod
    def task_name(cls, env_args: dict[str, Any]) -> str:
        return env_args["task"]


class ScriptedEnvClient:
    """ToyEnv's client as a conversation sees it: every step executes one native action, the episode ends at the
    ``done_at``-th step, with the task done when ``succeeds``; the first ``lost_step_n`` steps of the client lose
    their episodes, as a simulator process that crashed does."""

    DEFAULTS = {"done_at": 2, "succeeds": True, "lost_step_n": 0}
    GRIPPER_WIDTH = 8.0  # of every state it reports
    done_at = DEFAULTS["done_at"]
    succeeds = DEFAULTS["succeeds"]
    lost_step_n = DEFAULTS["lost_step_n"]

    def __init__(self, env_class: type[StatelessEnv]) -> None:
        self.cameras = env_class.CAMERAS
        self.calls: list[tuple[str, str]] = []  # (the call, the episode's uid)
        self.steps_by_uid: dict[str, int] = {}
        self.open_uids: set[str] = set()
        self.max_open_n = 0  # the most episodes open at once

    async def open(self, uid: str, env_args: dict[str, Any]) -> dict[str, Any]:
        self.calls.append(("open", uid))
        self.steps_by_uid[uid] = 0
        self.open_uids.add(uid)
        self.max_open_n = max(self.max_open_n, len(self.open_uids))

        return self._result(uid, None)

    async def step(self, uid: str, action: Any) -> dict[str, Any]:
        self.calls.append(("step", uid))
        if sum(call == "step" for call, _ in self.calls) <= self.lost_step_n:
            raise EpisodeLost("the simulator process crashed")
        self.steps_by_uid[uid] += 1

        return self._result(uid, action)

    async def close(self, uid: str) -> None:
        self.calls.append(("close", uid))
        self.open_uids.discard(uid)

    def _result(self, uid: str, action: Any) -> dict[str, Any]:
        is_done = self.steps_by_uid[uid] >= self.done_at
        actions = [] if action is None else [action]
        frame = Image.new("RGB", FRAME_SIZE, color=(self.steps_by_uid[uid], 0, 0))

        return {
            "images": None if is_done else [frame] * len(self.cameras),
            "state": {"arm": {"x": float(self.steps_by_uid[uid])}, "gripper": {"width": self.GRIPPER_WIDTH}},
            "actions": actions,
            "rewards": [float(is_done and self.succeeds)] * len(actions),
            "done": is_done,
            "executed": len(actions),
            "outcome": None if action is None else "reached",
            "instruction": "push the cube",
        }


class Answers:
    """The tokens of the answers a test scripts: a complete model turn as the renderer writes one."""

    def __init__(self, renderer: Renderer) -> None:
        self.renderer = renderer

    def of(self, text: str, thinking: str | None = THINKING) -> list[int]:
        """Returns the tokens of an answer that says ``text`` after its thinking, through the end of its turn."""
        content = ([] if thinking is None else [{"type": "thinking", "thinking": thinking}]) + [
            {"type": "text", "text": text}
        ]
        user_turn: list[Message] = [{"role": "user", "content": "."}]
        prompt = TokenContext._flat(self.renderer.build_generation_prompt(user_turn))
        answered_turn, _ = self.renderer.build_supervised_example(
            [*user_turn, {"role": "assistant", "content": content}]
        )

        return TokenContext._flat(answered_turn)[len(prompt) :]

    def action(self, action: Any = ZERO_ACTION) -> list[int]:
        """Returns the tokens of an answer that ends with the json block of ``action``."""
        return self.of(f"Moving.\n\n```json\n{json.dumps(action)}\n```")


class ScriptedSampler:
    """A sampling client that gives each call the next answer of its script, cut at the call's max_tokens as the
    service cuts one, and records the calls."""

    CACHE_HIT_TOKENS = 7  # the prompt tokens it reports as read from the prompt cache, every call
    LOGPROB = -0.25  # of every sampled token

    def __init__(self, answers: list[list[int]], after_call: Any = None) -> None:
        self.answers = answers
        self.prompts: list[tinker.ModelInput] = []
        self.sampling_params: list[tinker.SamplingParams] = []
        self.after_call = after_call  # called with the call's index once it answered: a test's update in between

    async def sample(
        self, prompt: tinker.ModelInput, num_samples: int, sampling_params: tinker.SamplingParams
    ) -> types.SimpleNamespace:
        call = len(self.prompts)
        answer = self.answers[call]
        self.prompts.append(prompt)
        self.sampling_params.append(sampling_params)
        tokens = answer[: sampling_params.max_tokens]
        sequence = types.SimpleNamespace(
            tokens=tokens,
            logprobs=[self.LOGPROB] * len(tokens),
            stop_reason="stop" if len(tokens) == len(answer) else "length",
            sequence_id=f"sequence-{len(self.prompts)}",
        )
        if self.after_call is not None:
            self.after_call(call)

        return types.SimpleNamespace(sequences=[sequence] * num_samples, prompt_cache_hit_tokens=self.CACHE_HIT_TOKENS)


class StandIns:
    """Finished trajectories with no turns: what a step reads of a group before its update."""

    USAGE = (30, 200, 150)  # the tokens every stand-in trajectory's sampling took: sampled, prefill, cached
    RESPONSE_TOKEN_N = 100  # of every stand-in trajectory

    @classmethod
    def group(
        cls,
        successes: list[bool],
        uid: str,
        data_source: str = "push_cube",
        task: str = "push_cube/task_0",
        sampled_at: float | None = None,
    ) -> list[SampledTrajectory]:
        """Returns a group of ``task`` whose trajectories ended with ``successes``, in the environment's own end, their
        first turns sampled at ``sampled_at`` (monotonic)."""
        trajectories = []
        for success in successes:
            episode = Episode({"task": "push_cube"})
            episode.done, episode.success = True, success
            trajectories.append(
                SampledTrajectory(
                    uid=uid,
                    data_source=data_source,
                    trajectory=Trajectory(transitions=[], final_ob=tinker.ModelInput.empty()),
                    episode=episode,
                    end_reason=EndReason.ENV,
                    response_token_n=cls.RESPONSE_TOKEN_N,
                    usage=TokenUsage(*cls.USAGE),
                    task=task,
                    sampled_at=sampled_at,
                )
            )

        return trajectories


class UpdateConfig:
    """The config a ReinforceUpdate reads, every key the shipped YAML gives it: a test's ``algorithm`` and ``model``
    over the rest."""

    MAX_CONTEXT = 65536  # longer than any test's sequence
    ALGORITHM = {
        "loss_agg_mode": "token-mean",
        "max_sample_age_s": None,
        "adv_estimator": "grpo",
        "length_penalty_coeff": None,
    }

    @classmethod
    def of(cls, optim: dict, algorithm: dict | None = None, model: dict | None = None) -> DictConfig:
        return OmegaConf.create(
            {
                "optim": optim,
                "algorithm": {**cls.ALGORITHM, **(algorithm or {})},
                "model": {"max_context": cls.MAX_CONTEXT, **(model or {})},
            }
        )


class ScriptedRollout:
    """A rollout that gives each episode the next group of its script and records what it was asked."""

    TRAJECTORY_N = 2  # of a group, each billed StandIns.USAGE as it starts

    def __init__(
        self,
        script: list,
        fails_on_cancel: bool = False,
        wind_down_s: float | Any = 0.0,
        on_return: Any = None,
        caps: dict[str, int] | None = None,
    ) -> None:
        # an entry is an outcome or (outcome, seconds): a list of successes; an exception, raised (a class: a new one
        # each time); SELF_CANCEL, a group that cancels its own task. Past the script a group never ends
        self.script = script
        self.fails_on_cancel = fails_on_cancel  # a cancelled group ends with an error, as one whose close fails
        self.wind_down_s = wind_down_s  # a cancelled group's wind-down: seconds, or a function of its index
        self.on_return = on_return  # called with a group's index as it is about to be returned
        self.sampled_at: Any = None  # of a group's index, its first turn's time (monotonic); None: as it ends
        self.group_refs: dict[int, list[weakref.ref]] = {}  # by index, the trajectories of every group returned
        self.failure_refs: dict[int, weakref.ref] = {}  # by index, the exceptions made from a class of the script
        self.episodes: list[tuple[str, dict[str, Any], str, int]] = []
        self.weights: list[Any] = []  # what each group was handed to sample on
        self.cancelled_indices: list[int] = []  # of the groups cancelled under way
        self.ended_indices: list[int] = []  # of the groups whose call returned or raised, cancelled ones included
        self.inflight_n = 0
        self.max_inflight_n = 0
        self.caps = dict(caps or {})  # the groups of a family that may run at once, by env class
        self.inflight_by_env: dict[str, int] = {}  # the groups of each env class under way or winding down
        self.max_inflight_by_env: dict[str, int] = {}

    def group_caps(self) -> dict[str, int]:
        return dict(self.caps)

    async def group(
        self,
        sampling: Any,
        env_class: str,
        env_args: dict[str, Any],
        data_source: str,
        step: int,
        usage: TokenUsage | None = None,
    ) -> list[SampledTrajectory]:
        index = len(self.episodes)
        self.episodes.append((env_class, env_args, data_source, step))
        self.inflight_by_env[env_class] = self.inflight_by_env.get(env_class, 0) + 1
        self.max_inflight_by_env[env_class] = max(
            self.max_inflight_by_env.get(env_class, 0), self.inflight_by_env[env_class]
        )
        self.weights.append(sampling)
        if usage is not None:
            for _ in range(self.TRAJECTORY_N):
                usage.add(TokenUsage(*StandIns.USAGE))

        try:
            if index >= len(self.script):  # past the script: a group still sampling when the run ends
                await asyncio.Event().wait()
            outcome, seconds = self.script[index] if isinstance(self.script[index], tuple) else (self.script[index], 0)
            if outcome is SELF_CANCEL:
                asyncio.current_task().cancel()
            self.inflight_n += 1
            self.max_inflight_n = max(self.max_inflight_n, self.inflight_n)
            try:
                await asyncio.sleep(seconds)  # the groups of a round are all in flight before one finishes
            finally:
                self.inflight_n -= 1
        except asyncio.CancelledError:
            self.cancelled_indices.append(index)
            await asyncio.sleep(self.wind_down_s(index) if callable(self.wind_down_s) else self.wind_down_s)
            if self.fails_on_cancel:
                raise RuntimeError("an episode's close failed") from None
            raise
        finally:
            self.ended_indices.append(index)
            self.inflight_by_env[env_class] -= 1

        if isinstance(outcome, type):
            outcome = outcome("scripted")
            self.failure_refs[index] = weakref.ref(outcome)
        if isinstance(outcome, BaseException):
            raise outcome
        if self.on_return is not None:
            self.on_return(index)
        sampled_at = self.sampled_at(index) if self.sampled_at is not None else time.monotonic()
        group = StandIns.group(
            outcome, f"group-{index + 1}", data_source, task=f"{data_source}/task_0", sampled_at=sampled_at
        )
        self.group_refs[index] = [weakref.ref(trajectory) for trajectory in group]

        return group


class RecordingTrainingClient:
    """A training client that records what it is asked, in order, and answers with log-probs ``LOGPROB_SHIFT`` under
    the scripted sampler's."""

    LOGPROB_SHIFT = 0.125  # how far its log-prob of every target is under the scripted sampler's
    SAMPLED_LOGPROB = ScriptedSampler.LOGPROB - LOGPROB_SHIFT
    OPTIMIZER_METRICS = {"grad_norm": 0.75}
    LOSS_SUM = 1.5  # the loss:sum of every built-in loss's forward-backward

    def __init__(self, session_id: str = SESSION_ID, run_id: str = "run") -> None:
        self.session_id = session_id
        self.run_id = run_id  # the training run its checkpoints' paths name
        self.requests: list[tuple[str, Any]] = []
        self.sampling_client_n = 0
        self.forward_backward_refusal: Exception | None = None  # what a forward_backward raises, as a refused one

    def forward_backward(self, data: list[tinker.Datum], loss_fn: str, loss_fn_config: Any = None) -> Any:
        arguments = (data, loss_fn) if loss_fn_config is None else (data, loss_fn, loss_fn_config)
        self.requests.append(("forward_backward", arguments))
        if self.forward_backward_refusal is not None:
            return self._refuse(self.forward_backward_refusal)
        logprobs = [
            {"logprobs": tinker.TensorData.from_torch(torch.full((datum.model_input.length,), self.SAMPLED_LOGPROB))}
            for datum in data
        ]

        return self._answer(types.SimpleNamespace(loss_fn_outputs=logprobs, metrics={"loss:sum": self.LOSS_SUM}))

    def optim_step(self, adam_params: tinker.AdamParams) -> Any:
        self.requests.append(("optim_step", adam_params))

        return self._answer(types.SimpleNamespace(metrics=dict(self.OPTIMIZER_METRICS)))

    def save_state(self, name: str, ttl_seconds: int | None = None, overwrite: bool = False) -> Any:
        self.requests.append(("save_state", (name, ttl_seconds, overwrite)))

        return self._answer(types.SimpleNamespace(path=f"tinker://{self.run_id}/weights/{name}"))

    def save_weights_for_sampler(self, name: str, ttl_seconds: int | None = None) -> Any:
        self.requests.append(("save_weights_for_sampler", (name, ttl_seconds)))

        return self._answer(types.SimpleNamespace(path=f"tinker://{self.run_id}/sampler_weights/{name}"))

    def save_weights_and_get_sampling_client(self, record_stability_info: bool = False) -> Any:
        self.sampling_client_n += 1
        sampler = SamplerName(f"sampling client {self.sampling_client_n}")
        sampler.holder = types.SimpleNamespace(get_session_id=lambda: self.session_id)
        sampler._record_stability_info = record_stability_info

        return self._answer(sampler)

    def create_sampling_client(self, model_path: str, record_stability_info: bool = False) -> Any:
        """A sampler of saved weights in the client's session, whose handle (a fake one) names them: what the sampling
        workers make a client of (fake_sampling.FakeSampler)."""
        self.requests.append(("create_sampling_client", (model_path, record_stability_info)))
        handle = FakeSampler.handle(self.session_id, model_path.rsplit("/", 1)[-1], record_stability_info)

        return self._answer(types.SimpleNamespace(get_sampler_handle=lambda: handle))

    @staticmethod
    async def _answer(value: Any) -> Any:
        return value

    @staticmethod
    async def _refuse(failure: Exception) -> Any:
        raise failure


class SamplerName(str):
    """The training client's own sampling client: its name, with the session and the stability info it samples with."""

    holder: Any
    _record_stability_info: bool


class RecordingRestClient:
    """The service's checkpoint listing of a training client's saves: each one's path, with a size of its kind."""

    STATE_BYTES = 4_000_000_000  # a kept state's size, any
    SAMPLER_BYTES = 1_480_000_000  # of its weights for sampling

    def __init__(self, training_client: RecordingTrainingClient) -> None:
        self.training_client = training_client

    async def list_checkpoints_async(self, training_run_id: str) -> Any:
        kinds = {
            "save_state": ("weights", self.STATE_BYTES),
            "save_weights_for_sampler": ("sampler_weights", self.SAMPLER_BYTES),
        }
        checkpoints = [
            types.SimpleNamespace(
                tinker_path=f"tinker://{training_run_id}/{kinds[request][0]}/{arguments[0]}",
                size_bytes=kinds[request][1],
            )
            for request, arguments in self.training_client.requests
            if request in kinds
        ]

        return types.SimpleNamespace(checkpoints=checkpoints)


class RecordingServiceClient:
    """A service client of a session (``session_id``) that records which training and sampling clients it was asked
    for, and its close."""

    def __init__(self, session_id: str = SESSION_ID) -> None:
        self.requests: list[tuple[str, dict[str, Any]]] = []
        self.session_id = session_id
        self.holder = types.SimpleNamespace(get_session_id=lambda: self.session_id)
        self.training_client = RecordingTrainingClient(session_id)
        self.close_statuses: list[str] = []

    def close(self, status: str) -> Any:
        self.close_statuses.append(status)

        return RecordingTrainingClient._answer(None)

    def create_lora_training_client(self, **arguments: Any) -> Any:
        return self._client("create_lora_training_client", arguments)

    def create_rest_client(self) -> RecordingRestClient:
        return RecordingRestClient(self.training_client)

    def create_training_client_from_state(self, path: str, base_model: str | None = None) -> Any:
        return self._client("create_training_client_from_state", {"path": path, "base_model": base_model})

    def create_training_client_from_state_with_optimizer(self, path: str) -> Any:
        return self._client("create_training_client_from_state_with_optimizer", {"path": path})

    def create_sampling_client(self, **arguments: Any) -> Any:
        self.requests.append(("create_sampling_client", arguments))

        return RecordingTrainingClient._answer("a sampling client")

    def _client(self, request: str, arguments: dict[str, Any]) -> Any:
        self.requests.append((request, arguments))

        return RecordingTrainingClient._answer(self.training_client)
