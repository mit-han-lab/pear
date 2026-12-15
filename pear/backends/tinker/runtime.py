from __future__ import annotations

import asyncio
import io
import itertools
import json
import math
import os
import pkgutil
import random
from dataclasses import dataclass, replace
from pathlib import Path

import chz
from omegaconf import OmegaConf
from PIL import Image
from tinker_cookbook.rl.types import RLDataset, RLDatasetBuilder

from .session import EnvironmentSession


@dataclass(frozen=True)
class EpisodeTask:
    env_class: str
    env_args: dict
    data_source: str


def parse_range(ranges: str) -> list[int]:
    """Comma-separated numbers and inclusive ranges, in their original order."""
    numbers = []
    for part in ranges.split(","):
        if "-" in part:
            first, last = part.split("-")
            numbers.extend(range(int(first), int(last) + 1))
        elif part.strip():
            numbers.append(int(part))
    return numbers


def load_tasks(paths: list[str | Path]) -> list[EpisodeTask]:
    """Expand episode files in order; repeated files retain their curriculum weight."""
    tasks = []
    for path in paths:
        with open(path) as file:
            spec = json.load(file)
        for product in spec["env"] if isinstance(spec["env"], list) else [spec["env"]]:
            keys = list(product)
            values = [parse_range(v) if isinstance(v, str) else list(v) for v in product.values()]
            for combination in itertools.product(*values):
                env_args = dict(zip(keys, combination))
                tasks.append(EpisodeTask(spec["env_class"], env_args, str(env_args[spec["data_source"]])))
    return tasks


def make_renderer(config):
    from tinker_cookbook.renderers import get_renderer
    from transformers import AutoImageProcessor, AutoTokenizer

    model, revision = config.tinker.base_model, config.tinker.model_revision
    asset_model = model.split(":")[0]
    tokenizer = AutoTokenizer.from_pretrained(asset_model, revision=revision)
    processor = AutoImageProcessor.from_pretrained(asset_model, revision=revision)
    return LosslessRenderer(get_renderer(config.tinker.renderer, tokenizer, processor, model_name=model))


class LosslessRenderer:
    """Keep Cookbook rendering and token counts, but transport PEAR's original frames losslessly."""

    def __init__(self, renderer):
        from tinker_cookbook.renderers.qwen3_8 import Qwen3_8Renderer

        self.renderer = renderer
        self.qwen_endoftext_id = None
        if isinstance(renderer, Qwen3_8Renderer):
            # Qwen3.8's pinned generation_config stops on this token as well as <|im_end|>.
            (self.qwen_endoftext_id,) = renderer.tokenizer.encode("<|endoftext|>", add_special_tokens=False)

    def get_stop_sequences(self):
        stops = self.renderer.get_stop_sequences()
        return stops if self.qwen_endoftext_id is None else [*stops, self.qwen_endoftext_id]

    def __getattr__(self, name):
        return getattr(self.renderer, name)

    @staticmethod
    def _chunks(chunks, messages):
        from tinker.types import ImageChunk

        frames = [
            part["image"]
            for message in messages
            if not isinstance(message["content"], str)
            for part in message["content"]
            if part["type"] == "image"
        ]
        positions = [i for i, chunk in enumerate(chunks) if isinstance(chunk, ImageChunk)]
        if len(positions) != len(frames):
            raise ValueError("PEAR requires one image chunk per observation frame")
        chunks = list(chunks)
        for index, frame in zip(positions, frames, strict=True):
            if not isinstance(frame, Image.Image):
                raise TypeError("PEAR observation frames must be PIL images")
            data = io.BytesIO()
            frame.save(data, format="PNG")
            chunks[index] = ImageChunk(
                data=data.getvalue(), format="png", expected_tokens=chunks[index].expected_tokens
            )
        return chunks

    def build_generation_prompt(self, messages):
        from tinker import ModelInput

        prompt = self.renderer.build_generation_prompt(messages)
        return ModelInput(chunks=self._chunks(prompt.chunks, messages))

    def render_message(self, message, ctx):
        rendered = self.renderer.render_message(message, ctx)
        return replace(rendered, output=self._chunks(rendered.output, [message]))


@chz.chz
class PearDatasetBuilder(RLDatasetBuilder):
    config: dict
    tool_configs: dict

    async def __call__(self):
        config = OmegaConf.create(self.config)
        renderer = await asyncio.to_thread(make_renderer, config)
        return PearDataset(config, self.tool_configs, renderer), None


class PearDataset(RLDataset):
    """PEAR episode files as Cookbook environment groups."""

    def __init__(self, config, tool_configs, renderer):
        self.config, self.renderer = config, renderer
        self.tasks = load_tasks(config.data.train_files)
        if not self.tasks:
            raise ValueError("the episode files contain no tasks")
        for task in self.tasks:
            if task.env_class not in tool_configs:
                raise ValueError(f"no environment configuration for {task.env_class}")
        if config.data.get("shuffle", True):
            random.Random(config.data.get("seed") or 0).shuffle(self.tasks)
        self.batch_size = config.data.train_batch_size
        self.slots = asyncio.Semaphore(config.tinker.max_sessions)
        self.sessions = {name: EnvironmentSession(value) for name, value in tool_configs.items()}
        self.family_slots = {
            name: asyncio.Semaphore(session.env_class.session_cap(session.config) or config.tinker.max_sessions)
            for name, session in self.sessions.items()
        }

    def __len__(self):
        return math.ceil(len(self.tasks) / self.batch_size)

    def get_batch(self, index):
        from .rollout import PearEnvGroupBuilder

        return [
            PearEnvGroupBuilder(
                self.config,
                task,
                self.sessions[task.env_class],
                self.renderer,
                self.slots,
                self.family_slots[task.env_class],
            )
            for task in self.tasks[index * self.batch_size : (index + 1) * self.batch_size]
        ]


class SimulatorRuntime:
    """The existing PEAR simulator pools, with no trainer or local model workers."""

    def __init__(self, config) -> None:
        self.config = config
        self.pools = []
        self.connected = False
        log_dir = Path(config.run_dir).resolve() / "sim"
        log_dir.mkdir(parents=True, exist_ok=True)
        os.environ["PEAR_LOG_DIR"] = str(log_dir)
        self.tool_configs = {}
        path = config.actor_rollout_ref.rollout.multi_turn.tool_config_path
        for tool in OmegaConf.to_container(OmegaConf.load(path), resolve=True)["tools"]:
            entry = tool["config"]
            name = entry["env_class"]
            if name in self.tool_configs:
                raise ValueError(f"duplicate environment configuration: {name}")
            self.tool_configs[name] = entry

    def __enter__(self):
        import ray

        from pear.sim.server import ServerPool

        if ray.is_initialized():
            raise RuntimeError("start the Tinker coordinator in its own process")
        kwargs = {"address": os.environ.get("RAY_ADDRESS", "auto"), "namespace": ServerPool.NAMESPACE}
        if self.config.ray_kwargs.ray_init.runtime_env.env_vars:
            kwargs["runtime_env"] = {
                "env_vars": OmegaConf.to_container(self.config.ray_kwargs.ray_init.runtime_env.env_vars, resolve=True)
            }
        ray.init(**kwargs)
        self.connected = True
        try:
            for name, config in self.tool_configs.items():
                env_class = pkgutil.resolve_name(name)
                self.pools.append(ServerPool.start(env_class, config))
            return self
        except BaseException:
            self.__exit__(None, None, None)
            raise

    def __exit__(self, *exception):
        import ray

        for pool in self.pools:
            ray.kill(pool, no_restart=True)
        self.pools.clear()
        if self.connected:
            ray.shutdown()
            self.connected = False
