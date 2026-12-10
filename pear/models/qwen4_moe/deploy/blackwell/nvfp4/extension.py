from pear.models.qwen4_moe.deploy.common.extension import Qwen4MegakernelExtension


class Sm103Build:
    """The architecture of the GB300 builds: sm_103a, on the code path of its own."""

    ARCH_CODE = 1030
    IS_SM103 = True
    PACE_LEAD = 0  # unread: the lead is of the mma_nvf4 experts' producers, which this code path has not


class Gb300Nvfp4Bf16KvExtension(Sm103Build, Qwen4MegakernelExtension):
    """The GB300 build (sm_103a) on a bf16 KV cache."""

    OP_NAMESPACE = "pear_q4_gb300_bf16kv"
    IS_KV_FP8 = False
    IS_DRAFT_NVFP4 = False


class Gb300Nvfp4Fp8KvExtension(Sm103Build, Qwen4MegakernelExtension):
    """The GB300 build (sm_103a) on an FP8 e4m3 KV cache."""

    OP_NAMESPACE = "pear_q4_gb300_fp8kv"
    IS_KV_FP8 = True
    IS_DRAFT_NVFP4 = False
