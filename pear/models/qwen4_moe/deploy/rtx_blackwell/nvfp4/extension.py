from pear.models.qwen4_moe.deploy.common.extension import Qwen4MegakernelExtension


class Sm120Build:
    """The architecture of the RTX 5090 and RTX PRO 6000 builds: sm_120a."""

    ARCH_CODE = 1200
    IS_SM103 = False
    PACE_LEAD = 4


class Sm121Build:
    """The architecture of the DGX Spark builds: sm_121a."""

    ARCH_CODE = 1210
    IS_SM103 = False
    PACE_LEAD = 12


class Rtx5090Nvfp4Fp8KvExtension(Sm120Build, Qwen4MegakernelExtension):
    """The RTX 5090 build (sm_120a) on an FP8 e4m3 KV cache."""

    OP_NAMESPACE = "pear_q4_rtx5090_fp8kv"
    IS_KV_FP8 = True
    IS_DRAFT_NVFP4 = False  # its 32 GB: the NVFP4 copies would take their bytes from the KV pool
    IS_HOST_TABLES = True  # its 32 GB: the embedding and the PLE table leave the device for the KV pool


class RtxPro6000Nvfp4Bf16KvExtension(Sm120Build, Qwen4MegakernelExtension):
    """The RTX PRO 6000 build (sm_120a) on a bf16 KV cache."""

    OP_NAMESPACE = "pear_q4_rtxpro6000_bf16kv"
    IS_KV_FP8 = False
    IS_DRAFT_NVFP4 = True


class RtxPro6000Nvfp4Fp8KvExtension(Sm120Build, Qwen4MegakernelExtension):
    """The RTX PRO 6000 build (sm_120a) on an FP8 e4m3 KV cache."""

    OP_NAMESPACE = "pear_q4_rtxpro6000_fp8kv"
    IS_KV_FP8 = True
    IS_DRAFT_NVFP4 = True


class DgxSparkNvfp4Bf16KvExtension(Sm121Build, Qwen4MegakernelExtension):
    """The DGX Spark build (sm_121a) on a bf16 KV cache."""

    OP_NAMESPACE = "pear_q4_dgxspark_bf16kv"
    IS_KV_FP8 = False
    IS_DRAFT_NVFP4 = True


class DgxSparkNvfp4Fp8KvExtension(Sm121Build, Qwen4MegakernelExtension):
    """The DGX Spark build (sm_121a) on an FP8 e4m3 KV cache."""

    OP_NAMESPACE = "pear_q4_dgxspark_fp8kv"
    IS_KV_FP8 = True
    IS_DRAFT_NVFP4 = True
