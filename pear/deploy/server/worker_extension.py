from __future__ import annotations

from typing import Any

from pear.models.kernels import DeployKernels


class DeployWorkerExtension:
    """vLLM's worker extension of a deploy server: the model family's deploy kernels installed in each worker, and the
    model the worker then loads checked against them."""

    def __new__(cls, **kwargs: Any) -> DeployWorkerExtension:
        instance = super().__new__(cls)

        # before the worker builds its model (the config's kernels, which DeployServer names)
        kernels = DeployKernels.from_env()
        if kernels is not None:
            vllm_config = kwargs["vllm_config"]
            kernels.install_worker(vllm_config)

            # and once it has built it: vLLM calls no extension then, so this worker's load is wrapped
            vllm_load_model = instance.load_model

            def load_model(**load_options: Any) -> None:
                vllm_load_model(**load_options)
                kernels.check_model(instance.model_runner.get_model(), vllm_config)

            instance.load_model = load_model

        return instance
