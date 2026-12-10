from __future__ import annotations

import os
from typing import Any

import torch
from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor
from vllm.v1.worker.gpu.model_runner import GPUModelRunner

from pear.utils.logging_utils import get_logger

logger = get_logger(__name__, default_level="INFO")  # the plan's placements belong to the server's log


class Qwen4MoeMemoryPlan:
    """Where an engine's process places a Qwen4 MoE model's weights, as its environment names it: placement only, no
    value a kernel computes changes."""

    # comma-separated options, inherited by the engine's processes: embed (the embedding table in pinned host memory,
    # read through a UVA view), vision_host (the vision encoder there too)
    ENV = "PEAR_DEPLOY_MEMORY_PLAN"
    OPTIONS = ("embed", "vision_host")
    VISION_HOST_MIN_ELEMENTS = 1 << 16  # the vision encoder's parameters that move: the small ones stay
    GIB = 1 << 30  # bytes per GiB, for the log
    HOST_REGISTER_MAPPED = 2  # cudaHostRegisterMapped: the registered pages get a device address (UVA)
    host_tensors: list[torch.Tensor] = []  # the pinned host copies the UVA views read, kept alive

    @classmethod
    def install(cls) -> None:
        """Patch vLLM in this process with the plan's options."""
        options = cls.options()
        if not options:
            return

        cls.install_host_weights("embed" in options, "vision_host" in options)

    @classmethod
    def options(cls) -> set[str]:
        """The plan's options in this process's environment."""
        options = {option for option in os.environ.get(cls.ENV, "").split(",") if option}
        unknown_options = options - set(cls.OPTIONS)
        if unknown_options:
            raise ValueError(f"{cls.ENV}: {sorted(unknown_options)} are not of the memory plan's options {cls.OPTIONS}")

        return options

    @classmethod
    def install_host_weights(cls, is_embed_on_host: bool, is_vision_on_host: bool) -> None:
        """Move the target's embedding table or vision encoder into pinned host memory after loading."""
        vllm_load_model = GPUModelRunner.load_model

        def load_model(self: Any, *args: Any, **kwargs: Any) -> None:
            vllm_load_model(self, *args, **kwargs)
            allocated_bytes = torch.cuda.memory_allocated()

            language_model = (
                self.model.get_language_model() if hasattr(self.model, "get_language_model") else self.model
            )
            if is_embed_on_host:
                cls.to_host(language_model.model.embed_tokens.weight)
            vision_encoder = getattr(self.model, "visual", None)
            if is_vision_on_host and vision_encoder is not None:
                for parameter in vision_encoder.parameters():
                    if parameter.numel() >= cls.VISION_HOST_MIN_ELEMENTS:
                        cls.to_host(parameter)

            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            freed_bytes = allocated_bytes - torch.cuda.memory_allocated()
            logger.info("memory plan: %.2f GiB moved to pinned host memory", freed_bytes / cls.GIB)
            self.model_memory_usage -= freed_bytes

        GPUModelRunner.load_model = load_model

    @classmethod
    def to_host(cls, parameter: torch.nn.Parameter) -> None:
        """Move a parameter's storage into host memory page-locked at its exact size, read through its UVA view."""
        # cudaHostRegister page-locks the tensor's own pages and maps them into UVA at their exact size, where
        # pin_memory's caching allocator rounds a block up to a power of two
        host_tensor = torch.empty(parameter.shape, dtype=parameter.dtype, device="cpu")
        host_tensor.copy_(parameter.data)
        cudart = torch.cuda.cudart()
        result = cudart.cudaHostRegister(
            host_tensor.data_ptr(), host_tensor.numel() * host_tensor.element_size(), cls.HOST_REGISTER_MAPPED
        )
        assert result == cudart.cudaError.success, ("cudaHostRegister", result)
        cls.host_tensors.append(host_tensor)
        parameter.data = get_accelerator_view_from_cpu_tensor(host_tensor)
