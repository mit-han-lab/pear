from typing import ClassVar

import torch
import vllm.envs
from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import QwenGatedDeltaNetAttention
from vllm.v1.attention.backends.registry import AttentionBackendEnum, MambaAttentionBackendEnum, register_backend

from pear.models.qwen3_5.deploy.blackwell.batched.async_step_scheduler import AsyncStepScheduler
from pear.models.qwen3_5.deploy.blackwell.batched.attention import Tp1DecodeSplit, Tp1FlashInferBackend
from pear.models.qwen3_5.deploy.blackwell.batched.dflash_speculator import (
    BudgetedGraphCapture,
    DraftConcurrencyGate,
    PDLVerifyGraphs,
    Tp1DFlash2SpeculatorConfig,
)
from pear.models.qwen3_5.deploy.blackwell.batched.extension import BlackwellTp1Extension
from pear.models.qwen3_5.deploy.blackwell.batched.model import Tp1Qwen3_5ForConditionalGeneration
from pear.models.qwen3_5.deploy.blackwell.batched.norm_quant import Tp1GDNAttention, Tp1Qwen3_5Attention
from pear.models.qwen3_5.deploy.blackwell.batched.pdl_cudagraph import Tp1GraphSizes
from pear.models.qwen3_5.gpu_backend import VllmGpuBackend
from pear.models.qwen3_5.gpu_generation import GpuGeneration
from pear.models.qwen3_5.rollout.blackwell.gdn.layer import BlackwellGDNBackend


class BlackwellTp1DeployGpuBackend(VllmGpuBackend):
    """vLLM classes and patches for the replicas of a Qwen3.5 model on one datacenter Blackwell GPU each: the Gated
    DeltaNet's own kernels, the GEMM table, the fused samplers, FULL decode graphs on the TP=1 grid and a DFlash2
    drafter reading the target's anchors in place, every graph within one budget; a subclass per checkpoint format and
    KV cache dtype."""

    generation = GpuGeneration.DATACENTER_BLACKWELL
    tensor_parallel_size = 1  # one replica a GPU: no all-reduce, the TP=2 backend keeps its own model
    model_cls = Tp1Qwen3_5ForConditionalGeneration
    # the Gated DeltaNet states the kernels read and write: the conv states in bf16, the recurrent states in fp32
    STATE_DTYPES = (torch.bfloat16, torch.float32)
    # the KV cache the attention, the Gated DeltaNet's replay and the KV cache updates are validated on
    KV_CACHE_DTYPE = "bfloat16"
    KV_CACHE_DTYPES: ClassVar[tuple[str, ...]] = ("bfloat16",)
    MAX_SPECULATIVE_TOKENS = 7  # gdn_verify's kMaxT = 8: 1 target token + at most 7 draft tokens
    speculative_method: ClassVar[str] = Tp1DFlash2SpeculatorConfig.METHOD  # DFlash2, drafting from the target's anchors
    QUANTIZATION: ClassVar[tuple[str, str] | None]  # the checkpoint's (quant_method, quant_algo), None unquantized
    FLASHINFER_PAGED_BACKEND = "trtllm-gen"  # the FlashInfer paged backend whose kernels the attention launches itself

    @classmethod
    def can_implement(cls, vllm_config) -> tuple[bool, str | None]:
        is_implementable, reason = super().can_implement(vllm_config)
        if not is_implementable:
            return is_implementable, reason

        parallel_config = vllm_config.parallel_config
        if parallel_config.pipeline_parallel_size != 1:
            return False, f"its model runs on one pipeline stage, not {parallel_config.pipeline_parallel_size}"
        if vllm_config.lora_config is not None:
            return False, "its decoder layers run without LoRA adapters"
        if parallel_config.enable_batch_sharded_sampling:
            return False, "its sampling takes a step's whole batch on every rank, not batch-sharded sampling"

        # BlackwellGDNMetadataBuilder builds mixed-step metadata for the CUDA GDN core, not vLLM's Triton fallback
        gdn_decode_kernel = vllm.envs.VLLM_GDN_DECODE_KERNEL.strip().lower()
        if gdn_decode_kernel != "cuda":
            return False, (f"its Gated DeltaNet kernels require VLLM_GDN_DECODE_KERNEL=cuda, not {gdn_decode_kernel}")

        speculative_config = vllm_config.speculative_config
        if speculative_config is not None:
            drafter = speculative_config.custom_method or speculative_config.method
            if drafter != cls.speculative_method:
                return False, f"its kernels draft with the speculative method {cls.speculative_method}, not {drafter}"
            if speculative_config.num_speculative_tokens > cls.MAX_SPECULATIVE_TOKENS:
                return False, (
                    f"its Gated DeltaNet verify kernel supports at most {cls.MAX_SPECULATIVE_TOKENS} draft tokens, "
                    f"not {speculative_config.num_speculative_tokens}"
                )
            if not getattr(vllm_config.cache_config, "enable_prefix_caching", True):
                return False, "its Gated DeltaNet verify steps under replaySSM require prefix caching"
            if getattr(vllm_config.cache_config, "use_replayssm", False):
                return False, "its Gated DeltaNet verify steps manage replaySSM directly, not with use_replayssm=True"

        state_dtypes = cls.model_cls.get_mamba_state_dtype_from_config(vllm_config)
        if state_dtypes != cls.STATE_DTYPES:
            return False, f"its Gated DeltaNet kernels take states of {cls.STATE_DTYPES}, not {state_dtypes}"

        cache_dtype = vllm_config.cache_config.cache_dtype
        if cache_dtype == "auto":
            cache_dtype = str(vllm_config.model_config.dtype).removeprefix("torch.")
        if cache_dtype not in cls.KV_CACHE_DTYPES:
            return False, f"its attention kernels take a KV cache of {cls.KV_CACHE_DTYPE}, not {cache_dtype}"

        # --attention-backend CAKE moves vLLM's FlashInfer attention onto Cake's kernels, which the launchers bypass
        flashinfer_paged_backend = vllm_config.attention_config.flashinfer_paged_backend
        if flashinfer_paged_backend != cls.FLASHINFER_PAGED_BACKEND:
            return (
                False,
                f"its attention runs FlashInfer's {cls.FLASHINFER_PAGED_BACKEND}, not {flashinfer_paged_backend}",
            )

        if vllm_config.model_config.dtype != torch.bfloat16:
            return False, "the single-rank decoder takes BF16 hidden states"

        quantization_config = getattr(vllm_config.model_config.hf_config, "quantization_config", None)
        quantization = None
        if quantization_config:
            quantization = (quantization_config.get("quant_method"), quantization_config.get("quant_algo"))
        if quantization != cls.QUANTIZATION:
            return False, f"its kernels read a checkpoint of quantization {cls.QUANTIZATION}, not {quantization}"

        if speculative_config is None:
            return True, None

        return cls.drafts_with(speculative_config, vllm_config.scheduler_config.max_num_seqs)

    @classmethod
    def configure(cls, compilation_config: dict, max_num_seqs: int, max_num_batched_tokens: int) -> None:
        Tp1GraphSizes.configure(compilation_config, max_num_seqs, max_num_batched_tokens)

    @classmethod
    def install(cls, vllm_config) -> None:
        BlackwellTp1Extension.load()
        Tp1Qwen3_5Attention.install(vllm_config.compilation_config)
        cls.model_cls.linear_method_cls.load_table()
        BudgetedGraphCapture.install()
        if vllm_config.speculative_config is not None:
            PDLVerifyGraphs.install()

        # through vLLM's extension points (the model and its model state by PEAR's vLLM plugin): the GDN layer, its
        # metadata builder and the attention backend; the vision encoder keeps vLLM's attention
        QwenGatedDeltaNetAttention.register_oot(Tp1GDNAttention)
        register_backend(MambaAttentionBackendEnum.GDN_ATTN, is_mamba=True)(BlackwellGDNBackend)
        register_backend(AttentionBackendEnum.FLASHINFER)(Tp1FlashInferBackend)

        # what vLLM offers no extension point for: FlashInfer's SM count in vLLM's own decode attention, the step
        # output that raises on the NaN and +inf logits the samplers count and drains the host tasks of its shadow
        Tp1FlashInferBackend.get_impl_cls().decode_split = Tp1DecodeSplit.install(
            vllm_config.scheduler_config.max_num_seqs, cls.decode_sms(vllm_config)
        )
        AsyncStepScheduler.install()

    @classmethod
    def drafts_with(cls, speculative_config, max_num_seqs: int) -> tuple[bool, str | None]:
        """Whether the replica drafts on this speculative config's schedule, and the reason when it does not."""
        # past the widest speculative graph a batch decodes one token a request: the schedule must stop drafting there
        max_verify_requests = Tp1GraphSizes.SPECULATIVE_REQUESTS[-1]
        gate = DraftConcurrencyGate.of_config(speculative_config, max_num_seqs)
        schedule = speculative_config.num_speculative_tokens_per_batch_size
        is_gate_schedule = schedule is None or [tuple(entry) for entry in schedule] == gate.schedule(max_num_seqs)
        if not is_gate_schedule or gate.max_draft_concurrency > max_verify_requests:
            widest_gate = DraftConcurrencyGate(gate.num_speculative_tokens, max_verify_requests)
            return False, (
                f"its DFlash2 steps draft up to {max_verify_requests} requests and none above, as the "
                f"num_speculative_tokens_per_batch_size {widest_gate.schedule(max_num_seqs)}, not {schedule}"
            )

        return True, None

    @classmethod
    def decode_sms(cls, vllm_config) -> int:
        """The TRT-LLM decode grid budget of a single-token request, fixed by the engine config."""
        # a replica drafting through its widest speculative graph decodes one token a request only past it, where every
        # batch fills the device; below a lower draft cutoff, or without a drafter, a single-token batch may not
        speculative_config = vllm_config.speculative_config
        if speculative_config is None:
            return Tp1DecodeSplit.DECODE_SMS

        gate = DraftConcurrencyGate.of_config(speculative_config, vllm_config.scheduler_config.max_num_seqs)
        if gate.max_draft_concurrency < Tp1GraphSizes.SPECULATIVE_REQUESTS[-1]:
            return Tp1DecodeSplit.DECODE_SMS

        return Tp1DecodeSplit.DRAFTING_DECODE_SMS


class BlackwellTp1ModelOptBf16KvGpuBackend(BlackwellTp1DeployGpuBackend):
    """The TP=1 backend of ModelOpt's mixed NVFP4 / FP8 export on a bf16 KV cache."""

    # ModelOpt's mixed export by its config.json (quant_method, quant_algo): NVFP4 MLP and LM head, FP8 attention and
    # Gated DeltaNet projections
    QUANTIZATION = ("modelopt", "MIXED_PRECISION")
    PACKED_LINEAR = "nvfp4_w4a4"  # vLLM's selector of dynamic NVFP4 activations on packed NVFP4 weights
    PACKED_BACKEND = "flashinfer_cutedsl"  # FlashInfer's CuTe DSL NVFP4 GEMM, the packed kernel a replica serves with

    @classmethod
    def install(cls, vllm_config) -> None:
        # FlashInfer's kernel where vLLM would pick the packed weights' backend itself; one the engine config names stays
        kernel_config = vllm_config.kernel_config
        overrides = kernel_config.linear_backend_per_quant or {}
        if overrides.get(cls.PACKED_LINEAR, kernel_config.linear_backend) == "auto":
            kernel_config.linear_backend_per_quant = {**overrides, cls.PACKED_LINEAR: cls.PACKED_BACKEND}

        super().install(vllm_config)


class BlackwellTp1ModelOptFp8KvGpuBackend(BlackwellTp1ModelOptBf16KvGpuBackend):
    """The TP=1 backend of ModelOpt's mixed NVFP4 / FP8 export on an FP8 KV cache, e4m3 at scale 1."""

    KV_CACHE_DTYPE = "fp8_e4m3"
    KV_CACHE_DTYPES = ("fp8", "fp8_e4m3")


class BlackwellTp1Bf16GpuBackend(BlackwellTp1DeployGpuBackend):
    """The TP=1 backend of the unquantized bf16 checkpoint on a bf16 KV cache."""

    QUANTIZATION = None
