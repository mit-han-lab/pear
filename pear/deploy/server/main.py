from __future__ import annotations

import argparse
import json
import os
from typing import Any

import hydra
import uvloop
from omegaconf import DictConfig, OmegaConf
from vllm.utils.argparse_utils import FlexibleArgumentParser

from pear.models.kernels import DeployKernels, RolloutKernels

# vLLM's server and its arguments: under entrypoints.launchers and entrypoints.common in the training environment's
# vLLM, both under entrypoints.openai in the model server's older vLLM
try:
    from vllm.entrypoints.common.cli_args import make_arg_parser, validate_parsed_serve_args
    from vllm.entrypoints.launchers.api_server.entry import run_server
except ModuleNotFoundError as error:
    if error.name not in {"vllm.entrypoints.common", "vllm.entrypoints.common.cli_args"}:
        raise
    from vllm.entrypoints.openai.api_server import run_server
    from vllm.entrypoints.openai.cli_args import make_arg_parser, validate_parsed_serve_args


class DeployServer:
    """vLLM's OpenAI-compatible server of one checkpoint, from its composed config."""

    # the class vLLM extends every worker with, by its qualified name
    WORKER_EXTENSION = "pear.deploy.server.worker_extension.DeployWorkerExtension"

    def __init__(self, config: DictConfig) -> None:
        self.config = config

    def run(self) -> None:
        engine_args = self.engine_args()
        self.prepare(engine_args)
        uvloop.run(run_server(self.parse_args(engine_args)))

    def engine_args(self) -> dict[str, Any]:
        """The engine's arguments: the config's, with speculative decoding when it names a draft."""
        engine_args = OmegaConf.to_container(self.config.engine, resolve=True)
        if self.config.draft:
            speculative_config = OmegaConf.to_container(self.config.speculative, resolve=True)
            engine_args["speculative_config"] = {**speculative_config, "model": self.config.draft}

        return engine_args

    def prepare(self, engine_args: dict[str, Any]) -> None:
        """Set the environment the engine's processes inherit: the config's variables and the deploy kernels."""
        # rollout kernels inherited from the shell would register their model as the server loads vLLM's plugins
        os.environ.pop(RolloutKernels.ENV, None)
        env = OmegaConf.to_container(self.config.env, resolve=True) or {}
        os.environ.update({key: str(value) for key, value in env.items() if value is not None})
        if self.config.kernels:
            DeployKernels.export(self.config.kernels).configure_engine(engine_args)
        else:
            # a class path inherited from the shell would install kernels in the workers
            os.environ.pop(DeployKernels.ENV, None)

    def parse_args(self, engine_args: dict[str, Any]) -> argparse.Namespace:
        """vLLM's server arguments, parsed and checked by vLLM, of the prepared engine arguments and the config's server
        options."""
        server_args = OmegaConf.to_container(self.config.server, resolve=True) or {}
        options = ["--model", self.config.model, "--worker-extension-cls", self.WORKER_EXTENSION]
        options += self.command_line({**engine_args, **server_args})
        args = make_arg_parser(FlexibleArgumentParser()).parse_args(options)
        validate_parsed_serve_args(args)

        return args

    @staticmethod
    def command_line(options: dict[str, Any]) -> list[str]:
        """Options as vLLM's command line: --key value, --key or --no-key for a boolean, a list's items, a dict's JSON."""
        args = []
        for key, value in options.items():
            name = key.replace("_", "-")
            if isinstance(value, bool):
                args.append(f"--{name}" if value else f"--no-{name}")
            elif isinstance(value, list):
                args += [f"--{name}", *(json.dumps(item) if isinstance(item, dict) else str(item) for item in value)]
            elif value is not None:
                args += [f"--{name}", json.dumps(value) if isinstance(value, dict) else str(value)]

        return args


@hydra.main(config_path="../../configs", config_name="server", version_base=None)
def main(config: DictConfig) -> None:
    DeployServer(config).run()


if __name__ == "__main__":
    main()
