from __future__ import annotations

import os
from pathlib import Path
from typing import ClassVar

import torch

from pear.models.qwen4_moe.cuda_extension import CudaExtension


class Qwen4MegakernelExtension(CudaExtension):
    """One build of the Qwen4 MoE decode megakernel (its generation's csrc/ beside the subclass's module, over
    common/csrc/) as torch.ops.<OP_NAMESPACE>, built at first use."""

    # no fast math: the phases reproduce the lowerings of the kernels they replace; no -std: torch adds its own
    BASE_FLAGS = ("-O3", "-lineinfo", "--expt-relaxed-constexpr")
    LIBRARY_DIR_ENV = "PEAR_QWEN4_MEGAKERNEL_LIB_DIR"  # prebuilt <OP_NAMESPACE>.so libraries of this host
    # the architecture the build targets, as nvcc numbers it and build_config() reports it (megakernel_body.cuh
    # ARCH_CODE)
    ARCH_CODE: ClassVar[int]
    IS_SM103: ClassVar[bool]  # the GB300 code path (Q4_ARCH_SM103): bulk-copy experts, no mma_nvf4
    # the stages of an expert's down projection its producer warps prefetch into L2 ahead of their copies
    # (rtx_blackwell/nvfp4/csrc/moe.cuh Q4_PACE_LEAD)
    PACE_LEAD: ClassVar[int]
    IS_KV_FP8: ClassVar[bool]  # the attention reads an FP8 e4m3 KV cache at scale 1 (Q4_KV_FP8), else bf16
    # the draft's projections and its LM head copy in NVFP4 through mma_nvf4 (Q4_DRAFT_NVFP4), else their bf16 weights
    IS_DRAFT_NVFP4: ClassVar[bool]
    # the embedding and the PLE table are read from pinned host memory over UVA (Q4_HOST_TABLES), else on the device
    IS_HOST_TABLES: ClassVar[bool] = False
    # the draft formats build_config() reports (megakernel_body.cuh DRAFT_FORMAT)
    DRAFT_BF16, DRAFT_NVFP4 = 0, 1
    # the dtype of vLLM's KV cache tensor per build: FP8 e4m3 rows, which vLLM allocates as bytes, or bf16 rows
    FP8_KV_DTYPE = torch.uint8
    BF16_KV_DTYPE = torch.bfloat16

    def __init_subclass__(cls, **kwargs: object) -> None:
        super().__init_subclass__(**kwargs)
        if "OP_NAMESPACE" in cls.__dict__:
            cls.CUDA_FLAGS = (
                *cls.BASE_FLAGS,
                f"-DQ4_OP_NAMESPACE={cls.OP_NAMESPACE}",
                f"-DQ4_ARCH_SM103={int(cls.IS_SM103)}",
                f"-DQ4_KV_FP8={int(cls.IS_KV_FP8)}",
                f"-DQ4_DRAFT_NVFP4={int(cls.IS_DRAFT_NVFP4)}",
                f"-DQ4_HOST_TABLES={int(cls.IS_HOST_TABLES)}",
                f"-DQ4_PACE_LEAD={cls.PACE_LEAD}",
            )

    @classmethod
    def load(cls) -> None:
        """Load the build's library from LIBRARY_DIR_ENV's directory when it is set, else build it at first use."""
        library_dir = os.environ.get(cls.LIBRARY_DIR_ENV)
        if cls.is_loaded or not library_dir:
            super().load()
            return

        library = Path(library_dir) / f"{cls.OP_NAMESPACE}.so"
        if not library.is_file():
            raise RuntimeError(f"{cls.LIBRARY_DIR_ENV}={library_dir} holds no {library.name}")

        torch.ops.load_library(str(library))
        cls.register_fakes()
        cls.is_loaded = True

    @classmethod
    def ops(cls) -> torch._ops._OpNamespace:
        """The ops of the build, once this process has loaded it."""
        if not cls.is_loaded:
            raise RuntimeError(f"the decode megakernel's library {cls.OP_NAMESPACE} is not loaded")

        return getattr(torch.ops, cls.OP_NAMESPACE)

    @classmethod
    def draft_format(cls) -> int:
        """The draft's weight format the build compiles and its binder binds (build_config()'s third value)."""
        return cls.DRAFT_NVFP4 if cls.IS_DRAFT_NVFP4 else cls.DRAFT_BF16

    @classmethod
    def kv_dtype(cls) -> torch.dtype:
        """The dtype of vLLM's QSA and draft KV cache tensors this build reads."""
        return cls.FP8_KV_DTYPE if cls.IS_KV_FP8 else cls.BF16_KV_DTYPE
