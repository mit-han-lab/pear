from __future__ import annotations

from typing import TYPE_CHECKING

from pear.models.qwen4_moe.deploy.blackwell.gpu_backend import Gb300Nvfp4Bf16KvBackend, Gb300Nvfp4Fp8KvBackend
from pear.models.qwen4_moe.deploy.gpu_backend import DeployGpuBackend
from pear.models.qwen4_moe.deploy.rtx_blackwell.gpu_backend import (
    DgxSparkNvfp4Bf16KvBackend,
    DgxSparkNvfp4Fp8KvBackend,
    Rtx5090Nvfp4Fp8KvBackend,
    RtxPro6000Nvfp4Bf16KvBackend,
    RtxPro6000Nvfp4Fp8KvBackend,
)
from pear.models.qwen4_moe.deploy.vllm_kernels import Qwen4MoeVllmKernels
from pear.models.qwen4_moe.gpu_backend import VllmGpuBackend
from pear.utils.logging_utils import get_logger

if TYPE_CHECKING:  # annotations only
    from vllm.config import VllmConfig

logger = get_logger(__name__, default_level="INFO")  # the backend a worker installs belongs to the server's log


class Qwen4MoeDeployKernels(Qwen4MoeVllmKernels):
    """The vLLM classes and patches of a deploy of a Qwen4 MoE model on the decode megakernel, named by kernels: what
    Qwen4MoeVllmKernels installs, and in each engine process the megakernel backend of its GPU."""

    # the backends, in priority order: per GPU, its KV cache dtypes
    GPU_BACKENDS = (
        Gb300Nvfp4Bf16KvBackend,
        Gb300Nvfp4Fp8KvBackend,
        Rtx5090Nvfp4Fp8KvBackend,
        RtxPro6000Nvfp4Bf16KvBackend,
        RtxPro6000Nvfp4Fp8KvBackend,
        DgxSparkNvfp4Bf16KvBackend,
        DgxSparkNvfp4Fp8KvBackend,
    )

    @classmethod
    def configure_server(cls, compilation_config: dict, max_num_seqs: int, max_num_batched_tokens: int) -> None:
        super().configure_server(compilation_config, max_num_seqs, max_num_batched_tokens)
        cls.select_gpu_backend().configure(compilation_config, max_num_seqs, max_num_batched_tokens)

    @classmethod
    def install_worker(cls, vllm_config: VllmConfig) -> None:
        super().install_worker(vllm_config)

        gpu_backend = cls.select_gpu_backend(vllm_config)
        logger.info("deploy kernels: %s", gpu_backend.__name__)
        gpu_backend.install(vllm_config)

    @classmethod
    def select_gpu_backend(cls, vllm_config: VllmConfig | None = None) -> type[DeployGpuBackend]:
        """The first GPU backend that supports this process's GPU and, given one, the engine config."""
        return VllmGpuBackend.select(
            cls.GPU_BACKENDS, vllm_config, "no GPU backend of the Qwen4 MoE deploy kernels fits this server"
        )
