from __future__ import annotations

from typing import TYPE_CHECKING

from pear.models.kernels import DeployKernels
from pear.models.qwen4_moe.deploy.memory_plan import Qwen4MoeMemoryPlan
from pear.models.qwen4_moe.vllm_adapter import Qwen4MoeVllmAdapter
from pear.utils.logging_utils import get_logger

if TYPE_CHECKING:  # annotations only
    from vllm.config import VllmConfig

logger = get_logger(__name__, default_level="INFO")  # the kernels a worker serves on belong to the server's log


class Qwen4MoeVllmKernels(DeployKernels):
    """The vLLM classes and patches of a deploy of a Qwen4 MoE model on vLLM's own kernels, named by kernels: the
    model's registration with vLLM in every process, and in each engine process the memory plan."""

    @classmethod
    def configure_server(cls, compilation_config: dict, max_num_seqs: int, max_num_batched_tokens: int) -> None:
        Qwen4MoeVllmAdapter.install()

    @classmethod
    def install_worker(cls, vllm_config: VllmConfig) -> None:
        Qwen4MoeVllmAdapter.install()
        # where vLLM's tensors live, as the config's environment names it: before the worker loads the model
        Qwen4MoeMemoryPlan.install()
        logger.info("deploy kernels: the model is registered on vLLM's own Qwen4 kernels")
