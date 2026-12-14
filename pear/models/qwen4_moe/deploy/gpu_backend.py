from __future__ import annotations

from abc import abstractmethod
from typing import TYPE_CHECKING, ClassVar

from vllm.utils.torch_utils import resolve_kv_cache_dtype_string

from pear.models.qwen4_moe.deploy.common.extension import Qwen4MegakernelExtension
from pear.models.qwen4_moe.deploy.common.runner import Qwen4DecodeLaunch
from pear.models.qwen4_moe.deploy.common.step import Q4
from pear.models.qwen4_moe.gpu_backend import VllmGpuBackend

if TYPE_CHECKING:  # annotations only
    from vllm.config import VllmConfig
    from vllm.platforms.interface import DeviceCapability


class DeployGpuBackend(VllmGpuBackend):
    """The vLLM classes and patches of one GPU and one checkpoint format for a deploy of a Qwen4 MoE model to one
    session; a process selects one backend."""

    tensor_parallel_size = 1
    # the draft's sampling the kernels implement: a sample of the draft's distribution, whose logits vLLM keeps
    DRAFT_SAMPLE_METHOD = "probabilistic"
    DRAFT_METHOD = "dflash"  # the speculative method of the draft the kernels propose for
    DRAFT_TOKENS = Q4.DF_NSTEP  # the draft's tokens per verify step the kernels are built for
    MAMBA_SSM_CACHE_DTYPES = ("auto", "float32")  # the Gated DeltaNet's recurrent states the kernels read: fp32
    KV_CACHE_DTYPES: ClassVar[tuple[str, ...]]  # the KV cache dtypes the kernels' attention reads, by vLLM's names

    @classmethod
    def can_implement(cls, vllm_config: VllmConfig) -> tuple[bool, str | None]:
        is_implementable, reason = super().can_implement(vllm_config)
        if not is_implementable:
            return is_implementable, reason

        max_num_seqs = vllm_config.scheduler_config.max_num_seqs
        if max_num_seqs != 1:
            return False, f"its decode step serves one session (max_num_seqs 1), not {max_num_seqs}"

        speculative_config = vllm_config.speculative_config
        if speculative_config is None or speculative_config.method != cls.DRAFT_METHOD:
            draft_method = speculative_config.method if speculative_config is not None else "none"
            return False, f"its verify steps take a {cls.DRAFT_METHOD} draft, not {draft_method}"
        if speculative_config.num_speculative_tokens != cls.DRAFT_TOKENS:
            return (
                False,
                f"its verify steps take {cls.DRAFT_TOKENS} draft tokens, not {speculative_config.num_speculative_tokens}",
            )
        if speculative_config.draft_sample_method != cls.DRAFT_SAMPLE_METHOD:
            return (
                False,
                f"its verify steps take a {cls.DRAFT_SAMPLE_METHOD} draft, not {speculative_config.draft_sample_method}",
            )
        if getattr(speculative_config, "sample_from_anchor", False):
            return False, "its fused draft implements the fill-in layout, not sample_from_anchor"

        max_model_len = getattr(vllm_config.model_config, "max_model_len", None)
        if max_model_len is not None and max_model_len + Q4.TMAX > Q4.MAX_POSITIONS:
            return (
                False,
                f"its QSA scratch holds at most {Q4.MAX_POSITIONS - Q4.TMAX} tokens, not {max_model_len}",
            )

        # with prefix caching vLLM keeps a Mamba state slot per block, where the decode step binds the states
        cache_config = vllm_config.cache_config
        if not cache_config.enable_prefix_caching:
            return False, "its decode step binds the Mamba states of prefix caching (enable_prefix_caching=True)"
        if cache_config.mamba_ssm_cache_dtype not in cls.MAMBA_SSM_CACHE_DTYPES:
            return False, f"its Gated DeltaNet reads fp32 recurrent states, not {cache_config.mamba_ssm_cache_dtype}"

        # "auto" as vLLM resolves it: the checkpoint's KV cache quantization, else the model's dtype
        model_config = vllm_config.model_config
        kv_cache_dtype = resolve_kv_cache_dtype_string(cache_config.cache_dtype, model_config)
        if kv_cache_dtype == "auto":
            kv_cache_dtype = str(model_config.dtype).removeprefix("torch.")
        if kv_cache_dtype not in cls.KV_CACHE_DTYPES:
            return False, f"its attention reads a KV cache of {cls.KV_CACHE_DTYPES}, not {kv_cache_dtype}"

        return cls.reads_checkpoint(vllm_config)

    @classmethod
    def configure(cls, compilation_config: dict, max_num_seqs: int, max_num_batched_tokens: int) -> None:
        # nothing to set: vLLM's V2 model runner is its only one, and the decode steps run outside vLLM's graphs. Its
        # compile cache stays on: only a process with the adapter serves the family's architecture, so every graph
        # the cache holds of it traces the adapter's forwards
        pass

    @classmethod
    @abstractmethod
    def reads_checkpoint(cls, vllm_config: VllmConfig) -> tuple[bool, str | None]:
        """Whether the kernels read the checkpoint's format (its config.json), and the reason when they do not."""


class Nvfp4CheckpointMixin:
    """The check of a backend whose kernels read ModelOpt's mixed-precision checkpoint: NVFP4 routed experts, an FP8
    PLE table, bf16 elsewhere."""

    QUANTIZATION = ("modelopt", "MIXED_PRECISION")  # the checkpoint's quant_method and quant_algo

    @classmethod
    def reads_checkpoint(cls, vllm_config: VllmConfig) -> tuple[bool, str | None]:
        quantization_config = getattr(vllm_config.model_config.hf_config, "quantization_config", None) or {}
        quantization = (quantization_config.get("quant_method"), quantization_config.get("quant_algo"))
        if quantization != cls.QUANTIZATION:
            return False, f"its kernels read the quantization {cls.QUANTIZATION}, not {quantization}"

        return True, None


class Bf16KvCacheMixin:
    """The KV cache of a megakernel build whose attention reads bf16 rows."""

    KV_CACHE_DTYPES = ("bfloat16",)


class Fp8KvCacheMixin:
    """The KV cache of a megakernel build whose attention reads FP8 e4m3 rows at scale 1."""

    KV_CACHE_DTYPES = ("fp8", "fp8_e4m3")

    @classmethod
    def can_implement(cls, vllm_config: VllmConfig) -> tuple[bool, str | None]:
        is_implementable, reason = super().can_implement(vllm_config)
        if not is_implementable:
            return is_implementable, reason

        if getattr(vllm_config.cache_config, "calculate_kv_scales", False):
            return False, "its attention reads the FP8 KV cache at scale 1, not with calculated KV scales"

        return True, None


class Qwen4Gpu:
    """The GPUs the megakernel's builds target, told apart by compute capability and, where it says too little, by
    the device's name."""

    GB300, RTX_5090, RTX_PRO_6000, DGX_SPARK = "gb300", "rtx5090", "rtxpro6000", "dgx_spark"
    # per GPU: its compute capability and the part of NVML's device name the builds' schedules are tuned for (None:
    # the capability alone names it)
    TARGETS = (
        (GB300, (10, 3), None),
        (RTX_5090, (12, 0), "NVIDIA GeForce RTX 5090"),
        (RTX_PRO_6000, (12, 0), "NVIDIA RTX PRO 6000 Blackwell"),  # its Server, Workstation and Max-Q editions
        (DGX_SPARK, (12, 1), "NVIDIA GB10"),
    )

    @classmethod
    def of(cls, capability: DeviceCapability | tuple[int, int], device_name: str) -> str | None:
        """The GPU of a compute capability (major, minor) and device name, None for one no build targets."""
        major_minor = (capability[0], capability[1])
        for gpu, gpu_capability, name_part in cls.TARGETS:
            if major_minor == gpu_capability and (name_part is None or name_part in device_name):
                return gpu

        return None


class Qwen4MegakernelBackend(Nvfp4CheckpointMixin, DeployGpuBackend):
    """One build of the decode megakernel for one GPU: its extension, the runner's patches that launch it, and what
    its generation's experts take of vLLM's at load. A subclass per GPU generation (blackwell/, rtx_blackwell/), then
    per GPU and KV cache dtype."""

    GPU: ClassVar[str]  # Qwen4Gpu's name of the GPU the build targets
    extension: ClassVar[type[Qwen4MegakernelExtension]]  # the build's library

    @classmethod
    def supports_gpu(cls, capability: DeviceCapability | None, device_name: str) -> bool:
        return capability is not None and Qwen4Gpu.of(capability, device_name) == cls.GPU

    @classmethod
    def install(cls, vllm_config: VllmConfig) -> None:
        cls.extension.load()
        cls.install_experts()
        Qwen4DecodeLaunch.install(cls.extension)

    @classmethod
    @abstractmethod
    def install_experts(cls) -> None:
        """Patch vLLM's NVFP4 MoE with what the generation's experts take of its weights at load, once the build's
        library is loaded."""
