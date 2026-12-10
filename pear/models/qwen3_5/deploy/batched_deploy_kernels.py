from __future__ import annotations

import pkgutil
from typing import TYPE_CHECKING

from vllm.model_executor.models import ModelRegistry

from pear.models.kernels import DeployKernels
from pear.models.qwen3_5.gpu_backend import VllmGpuBackend
from pear.rollout.vllm_patches import Fp32Modules

if TYPE_CHECKING:  # annotations only
    import torch
    from vllm.config import VllmConfig


class Qwen3_5BatchedDeployKernels(DeployKernels):
    """The vLLM classes and patches of a deploy of one TP=1 replica of a Qwen3.5 model on datacenter Blackwell, with
    a DFlash2 drafter: in each process the backend of its checkpoint's format and its KV cache."""

    # the TP=1 backends, one per checkpoint format and KV cache dtype, as class paths: PEAR's vLLM plugin imports this
    # module in every vLLM process of an installation, the model server's older vLLM too, and only an engine with these
    # kernels on imports a backend
    GPU_BACKENDS = (
        "pear.models.qwen3_5.deploy.blackwell.batched.gpu_backend.BlackwellTp1Bf16GpuBackend",
        "pear.models.qwen3_5.deploy.blackwell.batched.gpu_backend.BlackwellTp1ModelOptFp8KvGpuBackend",
        "pear.models.qwen3_5.deploy.blackwell.batched.gpu_backend.BlackwellTp1ModelOptBf16KvGpuBackend",
    )
    # the replicas' speculative method: vLLM's DFlash2 drafting from the target's anchor buffer, its config by class
    # path like the GPU backends
    SPECULATIVE_METHOD = "pear_dflash2"
    SPECULATOR_CONFIG = "pear.models.qwen3_5.deploy.blackwell.batched.dflash_speculator.Tp1DFlash2SpeculatorConfig"

    @classmethod
    def register(cls) -> None:
        """PEAR's vLLM general plugin (pyproject.toml): register the TP=1 backend's model and speculative method in
        each process of an engine started with these deploy kernels."""
        if cls.is_enabled():
            gpu_backend = cls.select_gpu_backend()
            ModelRegistry.register_model(VllmGpuBackend.ARCHITECTURE, gpu_backend.model_cls)
            # vLLM's registry of speculative methods, which the model server's older vLLM lacks
            from vllm.v1.worker.gpu.spec_decode.speculator_config import register_speculative_method

            register_speculative_method(cls.SPECULATIVE_METHOD, cls.SPECULATOR_CONFIG)

    @classmethod
    def configure_engine(cls, engine_args: dict) -> None:
        super().configure_engine(engine_args)

        # a draft without a schedule of its own drafts up to the widest verify graph and not above it
        speculative_config = engine_args.get("speculative_config")
        if (
            speculative_config is not None
            and "num_speculative_tokens_per_batch_size" not in speculative_config
            and "num_speculative_tokens" in speculative_config
            and "max_num_seqs" in engine_args
        ):
            from pear.models.qwen3_5.deploy.blackwell.batched.dflash_speculator import DraftConcurrencyGate
            from pear.models.qwen3_5.deploy.blackwell.batched.pdl_cudagraph import Tp1GraphSizes

            gate = DraftConcurrencyGate(
                speculative_config["num_speculative_tokens"], Tp1GraphSizes.SPECULATIVE_REQUESTS[-1]
            )
            speculative_config["num_speculative_tokens_per_batch_size"] = gate.schedule(engine_args["max_num_seqs"])

    @classmethod
    def configure_server(cls, compilation_config: dict, max_num_seqs: int, max_num_batched_tokens: int) -> None:
        cls.select_gpu_backend().configure(compilation_config, max_num_seqs, max_num_batched_tokens)

    @classmethod
    def install_worker(cls, vllm_config: VllmConfig) -> None:
        # the weights the config's environment keeps in fp32, cast as the worker builds its model
        fp32_modules = Fp32Modules.from_env()
        if fp32_modules is not None:
            fp32_modules.install()

        cls.select_gpu_backend(vllm_config).install(vllm_config)

    @classmethod
    def check_model(cls, model: torch.nn.Module, vllm_config: VllmConfig) -> None:
        """Raise unless a worker built the GPU backend's model (PEAR installed without its vLLM plugin)."""
        gpu_backend = cls.select_gpu_backend(vllm_config)
        if type(model) is not gpu_backend.model_cls:
            raise RuntimeError(
                f"the worker built {type(model).__name__}, not {gpu_backend.model_cls.__name__}: PEAR's vLLM plugin "
                "(pyproject.toml, vllm.general_plugins) is missing from this environment; run scripts/install.sh verl"
            )

    @classmethod
    def select_gpu_backend(cls, vllm_config: VllmConfig | None = None) -> type[VllmGpuBackend]:
        """The first GPU backend that supports this process's GPU and, given one, the engine config."""
        return VllmGpuBackend.select(
            tuple(pkgutil.resolve_name(path) for path in cls.GPU_BACKENDS),
            vllm_config,
            "no GPU backend of the TP=1 deploy kernels fits this replica",
        )
