from __future__ import annotations

import asyncio
import io
import math
import os
import pkgutil
import random
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

import chz
from omegaconf import OmegaConf
from PIL import Image
from tinker_cookbook.rl.types import RLDataset, RLDatasetBuilder

from pear.agent_loop.tasks import load_tasks
from pear.envs.session import EnvironmentSession


def make_renderer(config):
    if not config.tinker.model_revision:
        raise ValueError("set model_revision to the Hugging Face commit for the service model's assets")
    return _renderer(
        config.tinker.base_model,
        config.tinker.model_revision,
        config.tinker.renderer,
    )


@lru_cache
def _renderer(model: str, revision: str, name: str):
    from tinker_cookbook.renderers import get_renderer
    from transformers import AutoImageProcessor, AutoTokenizer

    asset_model = model.split(":")[0]
    tokenizer = AutoTokenizer.from_pretrained(asset_model, revision=revision)
    processor = AutoImageProcessor.from_pretrained(asset_model, revision=revision)
    return LosslessRenderer(get_renderer(name, tokenizer, processor, model_name=model))


class LosslessRenderer:
    """Keep Cookbook rendering and token counts, but transport PEAR's original frames losslessly."""

    def __init__(self, renderer):
        self.renderer = renderer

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

    def __init__(self, config, tool_configs, renderer, evaluation=False):
        self.config, self.renderer = config, renderer
        paths = config.data.val_files if evaluation else config.data.train_files
        self.tasks = load_tasks(paths)
        if not self.tasks:
            raise ValueError("the episode files contain no tasks")
        for task in self.tasks:
            if task.env_class not in tool_configs:
                raise ValueError(f"no environment configuration for {task.env_class}")
        if not evaluation and config.data.get("shuffle", True):
            random.Random(config.data.get("seed") or 0).shuffle(self.tasks)
        self.batch_size = config.data.get("train_batch_size", 1)
        self.slots = asyncio.Semaphore(config.tinker.max_sessions)
        self.sessions = {name: EnvironmentSession(value) for name, value in tool_configs.items()}
        self.family_slots = {
            name: asyncio.Semaphore(session.env_class.session_cap(session.config) or config.tinker.max_sessions)
            for name, session in self.sessions.items()
        }

    def __len__(self):
        return math.ceil(len(self.tasks) / self.batch_size)

    def group(self, task, size=None):
        from .rollout import PearEnvGroupBuilder

        return PearEnvGroupBuilder(
            self.config,
            task,
            self.sessions[task.env_class],
            self.renderer,
            self.slots,
            self.family_slots[task.env_class],
            size,
        )

    def get_batch(self, index):
        return [self.group(task) for task in self.tasks[index * self.batch_size : (index + 1) * self.batch_size]]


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
        for path in [config.actor_rollout_ref.rollout.multi_turn.tool_config_path]:
            for tool in OmegaConf.to_container(OmegaConf.load(path), resolve=True)["tools"]:
                entry = dict(tool["config"])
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
