from __future__ import annotations

from pear.models.qwen4_moe.deploy.gpu_backend import Bf16KvCacheMixin, Fp8KvCacheMixin, Qwen4Gpu, Qwen4MegakernelBackend
from pear.models.qwen4_moe.deploy.rtx_blackwell.nvfp4.experts import Qwen4ExpertScales
from pear.models.qwen4_moe.deploy.rtx_blackwell.nvfp4.extension import (
    DgxSparkNvfp4Bf16KvExtension,
    DgxSparkNvfp4Fp8KvExtension,
    Rtx5090Nvfp4Fp8KvExtension,
    RtxPro6000Nvfp4Bf16KvExtension,
    RtxPro6000Nvfp4Fp8KvExtension,
)


class RtxBlackwellNvfp4Backend(Qwen4MegakernelBackend):
    """The megakernel builds of RTX Blackwell (rtx_blackwell/nvfp4/, sm_120a and sm_121a): their experts read vLLM's
    NVFP4 tensors in place, with the checkpoint's global scales kept at load."""

    @classmethod
    def install_experts(cls) -> None:
        Qwen4ExpertScales.install()


class Rtx5090Nvfp4Fp8KvBackend(Fp8KvCacheMixin, RtxBlackwellNvfp4Backend):
    """The RTX 5090 megakernel (sm_120a) on an FP8 e4m3 KV cache, its embedding and PLE table in pinned host memory."""

    GPU = Qwen4Gpu.RTX_5090
    extension = Rtx5090Nvfp4Fp8KvExtension


class RtxPro6000Nvfp4Bf16KvBackend(Bf16KvCacheMixin, RtxBlackwellNvfp4Backend):
    """The RTX PRO 6000 megakernel (sm_120a) on a bf16 KV cache."""

    GPU = Qwen4Gpu.RTX_PRO_6000
    extension = RtxPro6000Nvfp4Bf16KvExtension


class RtxPro6000Nvfp4Fp8KvBackend(Fp8KvCacheMixin, RtxBlackwellNvfp4Backend):
    """The RTX PRO 6000 megakernel (sm_120a) on an FP8 e4m3 KV cache."""

    GPU = Qwen4Gpu.RTX_PRO_6000
    extension = RtxPro6000Nvfp4Fp8KvExtension


class DgxSparkNvfp4Bf16KvBackend(Bf16KvCacheMixin, RtxBlackwellNvfp4Backend):
    """The DGX Spark megakernel (sm_121a) on a bf16 KV cache."""

    GPU = Qwen4Gpu.DGX_SPARK
    extension = DgxSparkNvfp4Bf16KvExtension


class DgxSparkNvfp4Fp8KvBackend(Fp8KvCacheMixin, RtxBlackwellNvfp4Backend):
    """The DGX Spark megakernel (sm_121a) on an FP8 e4m3 KV cache."""

    GPU = Qwen4Gpu.DGX_SPARK
    extension = DgxSparkNvfp4Fp8KvExtension
