from __future__ import annotations

from pear.models.qwen4_moe.deploy.blackwell.nvfp4.experts import Qwen4ExpertPack
from pear.models.qwen4_moe.deploy.blackwell.nvfp4.extension import Gb300Nvfp4Bf16KvExtension, Gb300Nvfp4Fp8KvExtension
from pear.models.qwen4_moe.deploy.gpu_backend import Bf16KvCacheMixin, Fp8KvCacheMixin, Qwen4Gpu, Qwen4MegakernelBackend


class BlackwellNvfp4Backend(Qwen4MegakernelBackend):
    """The megakernel builds of datacenter Blackwell (blackwell/nvfp4/, sm_103a): their experts stream the tile arena
    packed at load."""

    @classmethod
    def install_experts(cls) -> None:
        Qwen4ExpertPack.install(cls.extension)


class Gb300Nvfp4Bf16KvBackend(Bf16KvCacheMixin, BlackwellNvfp4Backend):
    """The GB300 megakernel (sm_103a) on a bf16 KV cache."""

    GPU = Qwen4Gpu.GB300
    extension = Gb300Nvfp4Bf16KvExtension


class Gb300Nvfp4Fp8KvBackend(Fp8KvCacheMixin, BlackwellNvfp4Backend):
    """The GB300 megakernel (sm_103a) on an FP8 e4m3 KV cache."""

    GPU = Qwen4Gpu.GB300
    extension = Gb300Nvfp4Fp8KvExtension
