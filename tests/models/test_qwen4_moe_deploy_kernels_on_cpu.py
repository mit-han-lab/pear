import inspect
import json
import os
import pkgutil
import re
import shutil
import struct
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from vllm.platforms import current_platform
from vllm.v1.worker import gpu_worker
from vllm.v1.worker.gpu.model_runner import GPUModelRunner

from pear.models.kernels import DeployKernels
from pear.models.qwen4_moe.deploy.blackwell.gpu_backend import Gb300Nvfp4Bf16KvBackend, Gb300Nvfp4Fp8KvBackend
from pear.models.qwen4_moe.deploy.blackwell.nvfp4.experts import Qwen4ExpertPack
from pear.models.qwen4_moe.deploy.blackwell.nvfp4.moe_pack import MoePack
from pear.models.qwen4_moe.deploy.common.extension import Qwen4MegakernelExtension
from pear.models.qwen4_moe.deploy.common.runner import Qwen4DecodeLaunch, Qwen4SpecSampler
from pear.models.qwen4_moe.deploy.common.step import (
    Q4,
    KvGroups,
    Phase,
    Qwen4Abi,
    Qwen4DecodeStep,
    Qwen4DraftBinder,
    Qwen4LayerBinder,
)
from pear.models.qwen4_moe.deploy.deploy_kernels import Qwen4MoeDeployKernels
from pear.models.qwen4_moe.deploy.gpu_backend import DeployGpuBackend, Qwen4Gpu, Qwen4MegakernelBackend
from pear.models.qwen4_moe.deploy.memory_plan import Qwen4MoeMemoryPlan
from pear.models.qwen4_moe.deploy.rtx_blackwell.gpu_backend import (
    DgxSparkNvfp4Bf16KvBackend,
    DgxSparkNvfp4Fp8KvBackend,
    Rtx5090Nvfp4Fp8KvBackend,
    RtxPro6000Nvfp4Bf16KvBackend,
    RtxPro6000Nvfp4Fp8KvBackend,
)
from pear.models.qwen4_moe.deploy.rtx_blackwell.nvfp4.experts import Qwen4ExpertScales
from pear.models.qwen4_moe.deploy.vllm_kernels import Qwen4MoeVllmKernels
from pear.models.qwen4_moe.vllm_adapter import Qwen4MoeVllmAdapter
from repository import REPO
from server_recipe import Qwen4ServerRecipeConfig

DEPLOY = REPO / "pear/models/qwen4_moe/deploy"
# the megakernel's sources: what the generations share, then each generation's own, which its builds compile
COMMON_CSRC = DEPLOY / "common/csrc"
BLACKWELL_CSRC, RTX_BLACKWELL_CSRC = DEPLOY / "blackwell/nvfp4/csrc", DEPLOY / "rtx_blackwell/nvfp4/csrc"
NVFP4 = {"quant_method": "modelopt", "quant_algo": "MIXED_PRECISION"}  # ModelOpt's mixed export's config.json
# the C sizes of the ABI structs (common/csrc/runtime.cuh) at x86-64 / CUDA alignment, worked out field by field
C_SIZES = {
    "HcW": 32, "GdnW": 104, "QsaW": 152, "MoeW": 120, "LayerTable": 448, "GlobalW": 144, "Nvfp4Mat": 32,
    "DraftLayerW": 232, "DraftTable": 1312, "Act": 88, "BookTable": 128, "StepIn": 560, "PhaseDesc": 8,
    "StepArgs": 1752,
}  # fmt: skip
# StepIn's C offsets of the fields the host writes
STEP_IN_OFFSETS = {
    "T": 0, "mamba_block_size": 12, "ids": 32, "positions": 64, "ngram_ctx": 256, "block_tables": 272,
    "mamba_slots": 336, "mamba_bt": 400, "committed_ptr": 464, "gdn_committed_ptr": 472, "temperature": 520,
    "top_k": 528, "book_on": 540, "prev_seq": 548,
}  # fmt: skip
RESIDENT_CTAS = 170  # a GPU's resident CTAs, build_config()'s last value
# NVML's names of the GPUs the builds target, and of GPUs of their compute capabilities that no build targets
GB300_NAME, RTX_5090_NAME, DGX_SPARK_NAME = "NVIDIA GB300", "NVIDIA GeForce RTX 5090", "NVIDIA GB10"
RTX_PRO_6000_NAMES = (
    "NVIDIA RTX PRO 6000 Blackwell Server Edition",
    "NVIDIA RTX PRO 6000 Blackwell Workstation Edition",
    "NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition",
)
B200_NAME, RTX_5080_NAME = "NVIDIA B200", "NVIDIA GeForce RTX 5080"
MAMBA_BLOCK_TOKENS = 1152  # a Mamba state block's tokens in a launch's fields
# vLLM's KV cache groups of a decoder's caches by name prefix, and a draft's cache layers in a group of their own
CACHE_GROUPS = {"kv": 2, "comp": 0, "ring": 1, "ple": 7}
GDN_GROUPS = (5, 6)  # the Gated DeltaNet layers' groups, alternating
DRAFT_GROUP, DRAFT_CACHE_NAMES = 4, ["draft0", "draft1"]
TILE_CHUNKS = (8, 32)  # an expert's tiles the C set_range is checked with (dims.cuh MOE_NCHUNK is 32)
TILE_EXPERTS, TILE_CTAS = 64, 512  # the experts of a step and the grid's CTAs it is checked up to


class EngineConfig:
    """A stand-in for vLLM's engine config with what the GPU backends read: one session, a DFlash draft, NVFP4, the
    Mamba states of prefix caching."""

    @staticmethod
    def of(
        cache_dtype: str,
        max_num_seqs: int = 1,
        draft_tokens: int = DeployGpuBackend.DRAFT_TOKENS,
        calculates_kv_scales: bool = False,
        has_prefix_caching: bool = True,
        mamba_ssm_cache_dtype: str = "auto",
        sample_from_anchor: bool = False,
        max_model_len: int | None = None,
    ) -> types.SimpleNamespace:
        speculative_config = types.SimpleNamespace(
            method=DeployGpuBackend.DRAFT_METHOD,
            num_speculative_tokens=draft_tokens,
            draft_sample_method=DeployGpuBackend.DRAFT_SAMPLE_METHOD,
            sample_from_anchor=sample_from_anchor,
        )

        return types.SimpleNamespace(
            model_config=types.SimpleNamespace(
                architectures=[DeployGpuBackend.ARCHITECTURE],
                hf_config=types.SimpleNamespace(quantization_config=NVFP4),
                dtype=torch.bfloat16,
                max_model_len=max_model_len,
            ),
            parallel_config=types.SimpleNamespace(tensor_parallel_size=1),
            scheduler_config=types.SimpleNamespace(max_num_seqs=max_num_seqs),
            speculative_config=speculative_config,
            cache_config=types.SimpleNamespace(
                cache_dtype=cache_dtype,
                calculate_kv_scales=calculates_kv_scales,
                enable_prefix_caching=has_prefix_caching,
                mamba_ssm_cache_dtype=mamba_ssm_cache_dtype,
            ),
        )


class TinyDraft(torch.nn.Module):
    """A DFlash2 draft's projections at one scale atom each (128 rows of 64), for the binder's NVFP4 copies."""

    ROWS, COLS = 128, 64
    PACKED_BYTES_PER_PROJECTION = 128 * 32 + 128 * 4  # packed FP4 codes and FP8 block scales

    def __init__(self, layers: int = 2) -> None:
        super().__init__()

        def linear() -> torch.nn.Linear:
            return torch.nn.Linear(self.COLS, self.ROWS, bias=False, dtype=torch.bfloat16).requires_grad_(False)

        def layer() -> torch.nn.Module:
            module = torch.nn.Module()
            module.self_attn, module.mlp = torch.nn.Module(), torch.nn.Module()
            module.self_attn.qkv_proj, module.self_attn.o_proj = linear(), linear()
            module.mlp.gate_up_proj, module.mlp.down_proj = linear(), linear()
            return module

        self.model, self.lm_head = torch.nn.Module(), linear()
        self.model.fc, self.model.layers = linear(), torch.nn.ModuleList(layer() for _ in range(layers))
        self.model._fused_kv_weight = torch.randn(self.ROWS, self.COLS, dtype=torch.bfloat16)

    def weights(self) -> list[torch.Tensor]:
        """The weights an NVFP4 draft copies: the FC, context K/V, each layer's four projections and the LM head."""
        tensors = [self.model.fc.weight, self.model._fused_kv_weight, self.lm_head.weight]
        for layer in self.model.layers:
            tensors += [layer.self_attn.qkv_proj.weight, layer.self_attn.o_proj.weight]
            tensors += [layer.mlp.gate_up_proj.weight, layer.mlp.down_proj.weight]
        return tensors


class FakeDecoder:
    """vLLM's Qwen4Exp decoder as KvGroups reads it: each layer's cache names, the PLE layer's state name."""

    @staticmethod
    def of() -> tuple[types.SimpleNamespace, dict[str, int]]:
        """The decoder and its cache names' groups, a draft's cache layers included."""
        layers, group_of = [], {name: DRAFT_GROUP for name in DRAFT_CACHE_NAMES}
        for index in range(Q4.NLAYER):
            if Q4.is_qsa(index):
                names = {kind: f"{kind}{index}" for kind in ("kv", "comp", "ring")}
                group_of.update({name: CACHE_GROUPS[kind] for kind, name in names.items()})
                indexer = types.SimpleNamespace(
                    compressed_key_cache=types.SimpleNamespace(prefix=names["comp"]),
                    raw_key_cache=types.SimpleNamespace(prefix=names["ring"]),
                )
                attention = types.SimpleNamespace(layer_name=names["kv"], indexer=indexer)
                layers.append(types.SimpleNamespace(self_attn=attention))
            else:
                group_of[f"gdn{index}"] = GDN_GROUPS[index % len(GDN_GROUPS)]
                layers.append(types.SimpleNamespace(linear_attn=types.SimpleNamespace(prefix=f"gdn{index}")))
        layers[Q4.PLE_LAYER].ple = types.SimpleNamespace(prefix="ple")
        group_of["ple"] = CACHE_GROUPS["ple"]

        return types.SimpleNamespace(layers=layers), group_of


class FakeRunner:
    """vLLM's V2 runner as the launch's decisions read it: one request row, its sampling states, a DFlash2 draft."""

    MAX_REQS = 2
    REQ_IDX = 1

    @classmethod
    def of(cls, temperature: float = 1.0, top_k: int = 20, top_p: float = 0.95, is_block: bool = True, **overrides):
        def states(value, dtype) -> types.SimpleNamespace:
            return types.SimpleNamespace(np=np.full(cls.MAX_REQS, value, dtype=dtype))

        sampling_states = types.SimpleNamespace(
            temperature=states(temperature, np.float32),
            top_k=states(top_k, np.int32),
            top_p=states(top_p, np.float32),
            min_p=states(overrides.get("min_p", 0.0), np.float32),
            seeds=types.SimpleNamespace(gpu=torch.arange(cls.MAX_REQS, dtype=torch.int64)),
            max_num_logprobs=lambda idx_mapping_np: overrides.get("logprobs", -1),
        )
        processors = [
            types.SimpleNamespace(use_logit_bias=np.zeros(cls.MAX_REQS, dtype=bool)),
            types.SimpleNamespace(use_penalty=np.full(cls.MAX_REQS, overrides.get("penalty", False))),
            types.SimpleNamespace(num_bad_words=types.SimpleNamespace(np=np.zeros(cls.MAX_REQS, dtype=np.int32))),
        ]
        sampler = types.SimpleNamespace(
            sampling_states=sampling_states,
            logits_processors=processors,
            thinking_budget_state=types.SimpleNamespace(enabled=False),
            trace_replay_state=None,
            compute_nans=False,
        )
        rejection_sampler = types.SimpleNamespace(
            sampler=sampler,
            use_block_verification=is_block,
            synthetic_conditional_rates=overrides.get("synthetic_rates"),
            fly_window_size=overrides.get("fly_window", 0),
        )
        draft_logits = types.SimpleNamespace(
            values=torch.zeros(cls.MAX_REQS, Q4.DF_NSTEP, Q4.VOCAB, dtype=torch.float32),
            row_mapping=overrides.get("row_mapping"),
        )
        speculator = types.SimpleNamespace(
            draft_logits=draft_logits,
            candidate_sampler=types.SimpleNamespace(
                cached_candidate_ids=torch.zeros(cls.MAX_REQS, Q4.DF_NSTEP, Q4.DF_TOPK, dtype=torch.int64),
                scores=torch.zeros(cls.MAX_REQS, Q4.DF_NSTEP, Q4.DF_TOPK, dtype=torch.float32),
            ),
            draft_tokens=torch.zeros(cls.MAX_REQS, Q4.DF_NSTEP, dtype=torch.int32),
        )

        return types.SimpleNamespace(
            rejection_sampler=rejection_sampler,
            speculator=speculator,
            adaptive_verification=overrides.get("adaptive"),
            num_speculative_steps=Q4.DF_NSTEP,
            req_states=types.SimpleNamespace(
                req_id_to_index={"r": cls.REQ_IDX},
                prefill_len=types.SimpleNamespace(np=np.array([0, 32])),
            ),
        )


class FakeScheduled:
    """A SchedulerOutput for Qwen4DecodeLaunch.request_to_launch."""

    @staticmethod
    def of(num_tokens: int = Q4.TMAX, num_drafts: int = Q4.DF_NSTEP, num_computed: int = 32, **overrides):
        return types.SimpleNamespace(
            num_scheduled_tokens=overrides.get("scheduled", {"r": num_tokens}),
            scheduled_spec_decode_tokens={"r": [10] * num_drafts},
            scheduled_new_reqs=overrides.get("new_reqs", []),
            scheduled_encoder_inputs=overrides.get("encoder", {}),
            kv_cache_block_copies=overrides.get("copies", []),
            kv_connector_metadata=overrides.get("connector"),
            has_structured_output_requests=overrides.get("structured", False),
            scheduled_cached_reqs=types.SimpleNamespace(
                req_ids=overrides.get("cached_ids", ["r"]),
                num_computed_tokens=[num_computed],
            ),
        )


@pytest.fixture
def gpu_of(monkeypatch):
    """Make this process's GPU one of a compute capability and name for the backends' selection."""

    def set_gpu(capability: tuple[int, int], device_name: str) -> None:
        monkeypatch.setattr(current_platform, "get_device_capability", lambda device_id=0: capability)
        monkeypatch.setattr(current_platform, "get_device_name", lambda device_id=0: device_name)
        monkeypatch.setattr(
            "pear.models.qwen4_moe.deploy.gpu_backend.resolve_kv_cache_dtype_string", lambda dtype, config: dtype
        )

    return set_gpu


@pytest.fixture
def installs(monkeypatch):
    """What the kernels install, in order, recorded instead of installed: the adapter, the memory plan, and a GPU
    backend's settings and patches."""
    calls = []
    monkeypatch.setattr(Qwen4MoeVllmAdapter, "install", classmethod(lambda cls: calls.append("adapter")))
    monkeypatch.setattr(Qwen4MoeMemoryPlan, "install", classmethod(lambda cls: calls.append("memory plan")))
    monkeypatch.setattr(
        DeployGpuBackend, "configure", classmethod(lambda cls, *settings: calls.append((cls, "configure", settings)))
    )
    monkeypatch.setattr(
        Qwen4MegakernelBackend,
        "install",
        classmethod(lambda cls, vllm_config: calls.append((cls, "install", vllm_config))),
    )

    return calls


@pytest.fixture
def vllm_restored(monkeypatch):
    """After the test, undo Qwen4DecodeLaunch.install: every function of vLLM's runner and worker it patches, and the
    ballast's code."""
    for patched_class in (GPUModelRunner, gpu_worker.Worker):
        for name, function in inspect.getmembers(patched_class, inspect.isfunction):
            monkeypatch.setattr(patched_class, name, function)
    monkeypatch.setattr(Qwen4DecodeLaunch, "extension", None)
    ballast_code = Qwen4DecodeLaunch.through_ballast.__code__

    try:
        yield
    finally:
        Qwen4DecodeLaunch.through_ballast.__code__ = ballast_code


def test_the_abi_packer_lays_out_the_structs_as_c_does():
    packed_sizes = {abi_struct.name: abi_struct.size for abi_struct in Qwen4Abi.STRUCTS}
    step_in_offsets = {name: Qwen4Abi.StepIn.fields[name][0] for name in STEP_IN_OFFSETS}

    assert packed_sizes == C_SIZES
    assert step_in_offsets == STEP_IN_OFFSETS
    assert Qwen4Abi.StepIn.align == 16


def test_a_step_record_packs_each_field_at_its_offset():
    buffer = bytearray(Qwen4Abi.StepIn.size)
    positions = [list(range(10 * axis, 10 * axis + Q4.TMAX)) for axis in range(3)]
    Qwen4Abi.StepIn.pack_into(
        buffer,
        0,
        dict(
            T=5,
            mamba_block_size=MAMBA_BLOCK_TOKENS,
            ids=list(range(Q4.TMAX)),
            positions=sum(positions, []),
            mamba_bt=list(range(100, 100 + Q4.MAX_MAMBA_GROUPS)),
            gdn_committed_ptr=9,
            temperature=0.5,
            top_k=20,
            prev_seq=7,
        ),
    )

    assert struct.unpack_from("<i", buffer, STEP_IN_OFFSETS["T"]) == (5,)
    assert struct.unpack_from("<i", buffer, STEP_IN_OFFSETS["mamba_block_size"]) == (MAMBA_BLOCK_TOKENS,)
    assert struct.unpack_from("<8Q", buffer, STEP_IN_OFFSETS["mamba_bt"])[-1] == 100 + Q4.MAX_MAMBA_GROUPS - 1
    assert struct.unpack_from("<QQ", buffer, STEP_IN_OFFSETS["committed_ptr"]) == (0, 9)
    assert struct.unpack_from("<8i", buffer, STEP_IN_OFFSETS["ids"]) == tuple(range(Q4.TMAX))
    assert struct.unpack_from("<24q", buffer, STEP_IN_OFFSETS["positions"])[Q4.TMAX] == positions[1][0]
    assert struct.unpack_from("<f", buffer, STEP_IN_OFFSETS["temperature"]) == (0.5,)
    assert struct.unpack_from("<i", buffer, STEP_IN_OFFSETS["top_k"]) == (20,)
    assert struct.unpack_from("<i", buffer, STEP_IN_OFFSETS["prev_seq"]) == (7,)


def test_the_check_refuses_a_layout_the_compiler_disagrees_with():
    layout = ";".join(f"{key}={value}" for abi_struct in Qwen4Abi.STRUCTS for key, value in abi_struct.layout().items())
    Qwen4Abi.check(layout)

    top_k = STEP_IN_OFFSETS["top_k"]
    with pytest.raises(RuntimeError, match="StepIn.top_k"):
        Qwen4Abi.check(layout.replace(f"StepIn.top_k={top_k}", f"StepIn.top_k={top_k + 4}"))


def test_a_gpu_is_told_apart_by_compute_capability_and_name():
    gpus = {
        "gb300": Qwen4Gpu.of((10, 3), GB300_NAME),
        "rtx5090": Qwen4Gpu.of((12, 0), RTX_5090_NAME),
        "rtxpro6000": {Qwen4Gpu.of((12, 0), name) for name in RTX_PRO_6000_NAMES},
        "dgx_spark": Qwen4Gpu.of((12, 1), DGX_SPARK_NAME),
    }
    other_gpus = [
        Qwen4Gpu.of((10, 0), B200_NAME),
        Qwen4Gpu.of((12, 0), RTX_5080_NAME),
        Qwen4Gpu.of((12, 1), RTX_5090_NAME),
        Qwen4Gpu.of((9, 0), "NVIDIA H100 80GB HBM3"),
    ]

    assert gpus == {
        "gb300": Qwen4Gpu.GB300,
        "rtx5090": Qwen4Gpu.RTX_5090,
        "rtxpro6000": {Qwen4Gpu.RTX_PRO_6000},
        "dgx_spark": Qwen4Gpu.DGX_SPARK,
    }
    assert other_gpus == [None] * len(other_gpus)


@pytest.mark.parametrize(
    ("capability", "device_name", "cache_dtype", "backend"),
    [
        ((10, 3), GB300_NAME, "bfloat16", Gb300Nvfp4Bf16KvBackend),
        ((10, 3), GB300_NAME, "fp8_e4m3", Gb300Nvfp4Fp8KvBackend),
        ((12, 0), RTX_5090_NAME, "fp8_e4m3", Rtx5090Nvfp4Fp8KvBackend),
        ((12, 0), RTX_PRO_6000_NAMES[0], "bfloat16", RtxPro6000Nvfp4Bf16KvBackend),
        ((12, 0), RTX_PRO_6000_NAMES[1], "fp8", RtxPro6000Nvfp4Fp8KvBackend),
        ((12, 1), DGX_SPARK_NAME, "bfloat16", DgxSparkNvfp4Bf16KvBackend),
        ((12, 1), DGX_SPARK_NAME, "fp8_e4m3", DgxSparkNvfp4Fp8KvBackend),
    ],
)
def test_each_of_the_seven_builds_serves_its_gpu_and_kv_cache_dtype(
    gpu_of, capability, device_name, cache_dtype, backend
):
    gpu_of(capability, device_name)

    assert Qwen4MoeDeployKernels.select_gpu_backend(EngineConfig.of(cache_dtype)) is backend


def test_no_build_serves_a_bf16_kv_cache_on_the_rtx_5090_or_calculated_fp8_scales_or_two_sessions(gpu_of):
    gpu_of((12, 0), RTX_5090_NAME)
    with pytest.raises(ValueError, match="bfloat16"):
        Qwen4MoeDeployKernels.select_gpu_backend(EngineConfig.of("bfloat16"))
    with pytest.raises(ValueError, match="scale 1"):
        Qwen4MoeDeployKernels.select_gpu_backend(EngineConfig.of("fp8_e4m3", calculates_kv_scales=True))

    gpu_of((12, 1), DGX_SPARK_NAME)
    with pytest.raises(ValueError, match="max_num_seqs"):
        Qwen4MoeDeployKernels.select_gpu_backend(EngineConfig.of("bfloat16", max_num_seqs=2))


def test_no_build_serves_mamba_states_without_prefix_caching_or_recurrent_states_that_are_not_fp32(gpu_of):
    gpu_of((10, 3), GB300_NAME)
    config_without_prefix_caching = EngineConfig.of("bfloat16", has_prefix_caching=False)
    assert Gb300Nvfp4Bf16KvBackend.can_implement(config_without_prefix_caching) == (
        False,
        "its decode step binds the Mamba states of prefix caching (enable_prefix_caching=True)",
    )
    with pytest.raises(ValueError, match=r"prefix caching \(enable_prefix_caching=True\)"):
        Qwen4MoeDeployKernels.select_gpu_backend(config_without_prefix_caching)
    with pytest.raises(ValueError, match="fp32 recurrent states, not bfloat16"):
        Qwen4MoeDeployKernels.select_gpu_backend(EngineConfig.of("bfloat16", mamba_ssm_cache_dtype="bfloat16"))

    fp32_config = EngineConfig.of("bfloat16", mamba_ssm_cache_dtype="float32")
    assert Qwen4MoeDeployKernels.select_gpu_backend(fp32_config) is Gb300Nvfp4Bf16KvBackend

    with pytest.raises(ValueError, match="sample_from_anchor"):
        Qwen4MoeDeployKernels.select_gpu_backend(EngineConfig.of("bfloat16", sample_from_anchor=True))
    with pytest.raises(ValueError, match="QSA scratch holds at most"):
        Qwen4MoeDeployKernels.select_gpu_backend(EngineConfig.of("bfloat16", max_model_len=Q4.MAX_POSITIONS))


@pytest.mark.parametrize(("capability", "device_name"), [((10, 0), B200_NAME), ((12, 0), RTX_5080_NAME)])
def test_no_build_serves_a_gpu_its_schedules_are_not_tuned_for(gpu_of, capability, device_name):
    gpu_of(capability, device_name)

    with pytest.raises(
        ValueError, match=re.escape(f"does not support {device_name} (compute capability {capability})")
    ):
        Qwen4MoeDeployKernels.select_gpu_backend(EngineConfig.of("fp8_e4m3"))


def test_a_backend_takes_its_gpu_from_the_capability_and_the_name_it_is_given(monkeypatch):
    # not from the platform, which the selection reads once for every backend
    monkeypatch.setattr(current_platform, "get_device_name", lambda device_id=0: RTX_5090_NAME)

    assert RtxPro6000Nvfp4Fp8KvBackend.supports_gpu((12, 0), RTX_PRO_6000_NAMES[0])
    assert not RtxPro6000Nvfp4Fp8KvBackend.supports_gpu((12, 0), RTX_5090_NAME)
    assert not Rtx5090Nvfp4Fp8KvBackend.supports_gpu(None, "")


def test_a_server_without_a_gpu_is_refused_without_a_device_name(monkeypatch):
    def device_name(device_id: int = 0) -> str:
        raise NotImplementedError  # as vLLM's platform without a GPU

    monkeypatch.setattr(current_platform, "get_device_capability", lambda device_id=0: None)
    monkeypatch.setattr(current_platform, "get_device_name", device_name)

    with pytest.raises(ValueError, match="does not support compute capability None"):
        Qwen4MoeDeployKernels.select_gpu_backend()


def test_the_kernels_of_vllm_s_own_decode_install_the_adapter_and_the_memory_plan_on_any_gpu(gpu_of, installs):
    gpu_of((10, 0), B200_NAME)  # a GPU no megakernel build targets
    settings = ({"cudagraph_mode": "FULL_AND_PIECEWISE"}, 1, 8192)

    Qwen4MoeVllmKernels.configure_server(*settings)
    server_installs = installs.copy()
    installs.clear()
    Qwen4MoeVllmKernels.install_worker(EngineConfig.of("bfloat16"))

    assert server_installs == ["adapter"]
    assert installs == ["adapter", "memory plan"]
    with pytest.raises(ValueError, match="no GPU backend of the Qwen4 MoE deploy kernels fits"):
        Qwen4MoeDeployKernels.configure_server(*settings)


def test_the_megakernel_s_kernels_add_their_gpu_s_backend_after_the_adapter_and_the_memory_plan(gpu_of, installs):
    gpu_of((12, 1), DGX_SPARK_NAME)
    settings = ({"cudagraph_mode": "FULL_AND_PIECEWISE"}, 1, 8192)
    vllm_config = EngineConfig.of("fp8_e4m3")

    Qwen4MoeDeployKernels.configure_server(*settings)
    server_installs = installs.copy()
    installs.clear()
    Qwen4MoeDeployKernels.install_worker(vllm_config)

    # the server's backend by its GPU alone, the worker's by the engine config too
    assert server_installs == ["adapter", (DgxSparkNvfp4Bf16KvBackend, "configure", settings)]
    assert installs == ["adapter", "memory plan", (DgxSparkNvfp4Fp8KvBackend, "install", vllm_config)]


def test_a_backend_sets_nothing_in_the_server_s_process():
    compilation_config = {"cudagraph_mode": "FULL_AND_PIECEWISE"}
    environment = dict(os.environ)

    Gb300Nvfp4Bf16KvBackend.configure(compilation_config, 1, 8192)

    assert compilation_config == {"cudagraph_mode": "FULL_AND_PIECEWISE"}
    assert dict(os.environ) == environment


def test_the_kernels_of_vllm_s_own_decode_import_no_module_of_the_megakernel():
    # in a process of its own: this one has imported the megakernel's modules
    program = (
        "import json, sys\n"
        "import pear.models.qwen4_moe.deploy.vllm_kernels\n"
        "print(json.dumps(sorted(name for name in sys.modules if name.startswith('pear.models.qwen4_moe'))))"
    )

    process = subprocess.run([sys.executable, "-c", program], capture_output=True, text=True, check=True, cwd=REPO)

    assert json.loads(process.stdout.splitlines()[-1]) == [
        "pear.models.qwen4_moe",
        "pear.models.qwen4_moe.deploy",
        "pear.models.qwen4_moe.deploy.memory_plan",
        "pear.models.qwen4_moe.deploy.vllm_kernels",
        "pear.models.qwen4_moe.vllm_adapter",
    ]


def test_a_refusal_of_vllm_s_moe_backend_points_to_the_kernels_of_vllm_s_own_decode():
    assert pkgutil.resolve_name(Qwen4LayerBinder.VLLM_KERNELS) is Qwen4MoeVllmKernels


def test_each_build_compiles_its_own_flags_into_its_own_namespace():
    extensions = [backend.extension for backend in Qwen4MoeDeployKernels.GPU_BACKENDS]
    flags = {extension.OP_NAMESPACE: set(extension.CUDA_FLAGS) for extension in extensions}

    assert len(flags) == len(extensions) == 7
    for extension in extensions:
        assert {
            f"-DQ4_OP_NAMESPACE={extension.OP_NAMESPACE}",
            f"-DQ4_ARCH_SM103={int(extension.IS_SM103)}",
            f"-DQ4_KV_FP8={int(extension.IS_KV_FP8)}",
            f"-DQ4_DRAFT_NVFP4={int(extension.IS_DRAFT_NVFP4)}",
            f"-DQ4_HOST_TABLES={int(extension.IS_HOST_TABLES)}",
            f"-DQ4_PACE_LEAD={extension.PACE_LEAD}",
        } <= flags[extension.OP_NAMESPACE]
    assert [extension for extension in extensions if extension.IS_HOST_TABLES] == [Rtx5090Nvfp4Fp8KvBackend.extension]
    assert {extension.OP_NAMESPACE for extension in extensions if extension.IS_SM103} == {
        "pear_q4_gb300_bf16kv",
        "pear_q4_gb300_fp8kv",
    }
    assert {extension.OP_NAMESPACE for extension in extensions if extension.IS_DRAFT_NVFP4} == {
        "pear_q4_rtxpro6000_bf16kv",
        "pear_q4_rtxpro6000_fp8kv",
        "pear_q4_dgxspark_bf16kv",
        "pear_q4_dgxspark_fp8kv",
    }
    assert {(extension.ARCH_CODE, extension.IS_SM103, extension.PACE_LEAD) for extension in extensions} == {
        (1030, True, 0),
        (1200, False, 4),
        (1210, False, 12),
    }
    assert {extension.OP_NAMESPACE for extension in extensions if extension.ARCH_CODE == 1200} == {
        "pear_q4_rtx5090_fp8kv",
        "pear_q4_rtxpro6000_bf16kv",
        "pear_q4_rtxpro6000_fp8kv",
    }
    assert {extension.draft_format() for extension in extensions} == {
        Qwen4MegakernelExtension.DRAFT_BF16,
        Qwen4MegakernelExtension.DRAFT_NVFP4,
    }


def test_the_megakernels_sources_include_files_of_the_repository():
    sources = [source for csrc in (COMMON_CSRC, BLACKWELL_CSRC, RTX_BLACKWELL_CSRC) for source in csrc.iterdir()]

    assert {source.name for source in sources} >= {"megakernel.cu", "megakernel_body.cuh", "moe.cuh", "moe_common.cuh"}
    for source in sources:
        # an include of a source's own directory, or of the shared sources from a generation's
        for include in re.findall(r'#include "([^"]+)"', source.read_text()):
            assert (source.parent / include).is_file(), (source.relative_to(DEPLOY), include)


def test_each_build_compiles_the_megakernel_of_its_generation_s_sources():
    # the csrc/ beside a build's module, as CudaExtension.load() finds it, within the deploy package
    package = Path(inspect.getfile(Qwen4MoeDeployKernels)).resolve().parent
    csrc_of = {
        backend.extension.OP_NAMESPACE: (Path(inspect.getfile(backend.extension)).resolve().parent / "csrc")
        .relative_to(package)
        .as_posix()
        for backend in Qwen4MoeDeployKernels.GPU_BACKENDS
    }

    assert csrc_of == {
        "pear_q4_gb300_bf16kv": "blackwell/nvfp4/csrc",
        "pear_q4_gb300_fp8kv": "blackwell/nvfp4/csrc",
        "pear_q4_rtx5090_fp8kv": "rtx_blackwell/nvfp4/csrc",
        "pear_q4_rtxpro6000_bf16kv": "rtx_blackwell/nvfp4/csrc",
        "pear_q4_rtxpro6000_fp8kv": "rtx_blackwell/nvfp4/csrc",
        "pear_q4_dgxspark_bf16kv": "rtx_blackwell/nvfp4/csrc",
        "pear_q4_dgxspark_fp8kv": "rtx_blackwell/nvfp4/csrc",
    }


def test_a_generation_s_sources_are_one_translation_unit_with_a_moe_block_of_its_code_path_alone():
    for csrc in (BLACKWELL_CSRC, RTX_BLACKWELL_CSRC):
        assert [source.name for source in csrc.glob("*.cu")] == ["megakernel.cu"]
        # no branch on the other generation's code path: the directory names it
        moe = (csrc / "moe.cuh").read_text()
        assert "Q4_ARCH_SM103" not in moe and "Q4_HAS_MMA_NVF4" not in moe
    # torch builds the .cu files of a build's csrc/: the shared sources are headers
    assert not list(COMMON_CSRC.glob("*.cu"))


def test_a_backend_installs_its_generation_s_experts_between_its_library_and_the_launch(monkeypatch):
    calls = []
    monkeypatch.setattr(Qwen4MegakernelExtension, "load", classmethod(lambda cls: calls.append(("library", cls))))
    monkeypatch.setattr(
        Qwen4ExpertPack, "install", classmethod(lambda cls, extension: calls.append(("arena", extension)))
    )
    monkeypatch.setattr(Qwen4ExpertScales, "install", classmethod(lambda cls: calls.append(("scales",))))
    monkeypatch.setattr(
        Qwen4DecodeLaunch, "install", classmethod(lambda cls, extension: calls.append(("launch", extension)))
    )

    Gb300Nvfp4Fp8KvBackend.install(EngineConfig.of("fp8_e4m3"))
    DgxSparkNvfp4Bf16KvBackend.install(EngineConfig.of("bfloat16"))

    gb300, dgx_spark = Gb300Nvfp4Fp8KvBackend.extension, DgxSparkNvfp4Bf16KvBackend.extension
    assert calls == [
        ("library", gb300),
        ("arena", gb300),
        ("launch", gb300),
        ("library", dgx_spark),
        ("scales",),
        ("launch", dgx_spark),
    ]


# a library differing from its recipe in one of build_config()'s values, by the value's index: the KV cache dtype, the
# draft format, the tables' placement, the architecture
@pytest.mark.parametrize(
    ("recipe", "index", "built_value"),
    [
        (Rtx5090Nvfp4Fp8KvBackend.extension, 1, 0),
        (Rtx5090Nvfp4Fp8KvBackend.extension, 2, Qwen4MegakernelExtension.DRAFT_NVFP4),
        (RtxPro6000Nvfp4Bf16KvBackend.extension, 2, Qwen4MegakernelExtension.DRAFT_BF16),
        (RtxPro6000Nvfp4Fp8KvBackend.extension, 3, 1),
        (DgxSparkNvfp4Bf16KvBackend.extension, 4, RtxPro6000Nvfp4Bf16KvBackend.extension.ARCH_CODE),
    ],
    ids=["kv_dtype", "nvfp4_draft", "bf16_draft", "host_tables", "arch"],
)
def test_a_library_built_for_another_recipe_is_refused_before_any_launch(monkeypatch, recipe, index, built_value):
    recipe_config = (
        int(recipe.IS_SM103),
        int(recipe.IS_KV_FP8),
        recipe.draft_format(),
        int(recipe.IS_HOST_TABLES),
        recipe.ARCH_CODE,
    )
    built_config = (*recipe_config[:index], built_value, *recipe_config[index + 1 :])

    def ops_of(config: tuple[int, ...]) -> types.SimpleNamespace:
        return types.SimpleNamespace(build_config=lambda: [*config, RESIDENT_CTAS])

    monkeypatch.setattr(recipe, "ops", classmethod(lambda cls: ops_of(built_config)))
    with pytest.raises(RuntimeError, match=re.escape(f"{built_config}, its recipe binds {recipe_config}")):
        Qwen4DecodeStep.check_build(recipe)

    monkeypatch.setattr(recipe, "ops", classmethod(lambda cls: ops_of(recipe_config)))
    assert Qwen4DecodeStep.check_build(recipe) == RESIDENT_CTAS


@pytest.mark.parametrize(
    "extension",
    [Rtx5090Nvfp4Fp8KvBackend.extension, RtxPro6000Nvfp4Bf16KvBackend.extension],
    ids=["bf16", "nvfp4"],
)
def test_the_draft_s_nvfp4_copies_and_bindings_follow_its_format(monkeypatch, extension):
    for name, value in (("nvfp4", {}), ("context_kv", None)):
        monkeypatch.setattr(Qwen4DraftBinder, name, value)
    draft = TinyDraft()
    draft_format = extension.draft_format()
    Qwen4DraftBinder.prepare(draft, draft_format)
    binder = Qwen4DraftBinder({}, None, extension, [], {})
    monkeypatch.setattr(binder, "address", lambda tensor, shape, dtype: tensor.data_ptr())
    weights = draft.weights()
    tables = {weight.data_ptr(): binder.projection(weight, tuple(weight.shape)) for weight in weights}
    nvfp4_pointers = {pointer for pointer, table in tables.items() if "codes" in table}

    expected = set() if draft_format == extension.DRAFT_BF16 else {weight.data_ptr() for weight in weights}
    assert set(Qwen4DraftBinder.nvfp4) == nvfp4_pointers == expected
    assert all(table["bf16_w"] == pointer for pointer, table in tables.items())


def test_a_decoder_s_cache_groups_take_their_slots_in_layer_order_and_a_draft_s_the_last():
    decoder, group_of = FakeDecoder.of()

    groups = KvGroups.of(group_of, decoder, DRAFT_CACHE_NAMES)

    assert groups.attention == [CACHE_GROUPS["kv"], CACHE_GROUPS["comp"], CACHE_GROUPS["ring"], DRAFT_GROUP]
    assert groups.mamba == [*GDN_GROUPS, CACHE_GROUPS["ple"]]
    assert groups.attention_slot(f"ring{Q4.NLAYER - 1}") == 2 and groups.attention_slot(DRAFT_CACHE_NAMES[1]) == 3
    assert groups.mamba_slot("gdn0") == 0 and groups.mamba_slot("ple") == 2


def test_more_cache_groups_than_the_step_s_abi_holds_are_refused():
    decoder, group_of = FakeDecoder.of()
    for index in range(Q4.NLAYER):  # every Gated DeltaNet layer in a group of its own
        if not Q4.is_qsa(index):
            group_of[f"gdn{index}"] = Q4.NLAYER + index

    with pytest.raises(AssertionError, match="Mamba groups"):
        KvGroups.of(group_of, decoder, DRAFT_CACHE_NAMES)


@pytest.mark.parametrize("is_moe_whole", [False, True], ids=["sm103", "sm120"])
def test_a_program_runs_the_ple_then_each_layer_s_mixers_attention_and_experts(is_moe_whole):
    phases = Qwen4DecodeStep.phases(has_book=True, has_sampler=True, has_draft=False, is_moe_whole=is_moe_whole)
    layer_1 = [(phase, arg) for phase, layer, _, arg in phases if layer == 1 and phase < Phase.LM_HEAD]
    layer_3 = [(phase, arg) for phase, layer, _, arg in phases if layer == 3 and phase < Phase.LM_HEAD]
    experts = (
        [(Phase.MOE_ROUTER, Qwen4DecodeStep.MOE_WHOLE)]
        if is_moe_whole
        else [(Phase.MOE_ROUTER, 0), (Phase.MOE_EXPERTS, 0), (Phase.MOE_ROUND, 0)]
    )

    assert phases[:2] == [(Phase.PREV, 0, Qwen4Abi.PF_NOSYNC, 0), (Phase.BOOK, 0, 0, 0)]
    assert layer_1 == [
        (Phase.PLE_KV, 0), (Phase.PLE_GATE, 0), (Phase.PLE_CONV, 0),
        (Phase.HC_ATTN_P1, Qwen4DecodeStep.MIXER_WHOLE), (Phase.GDN_INPROJ, Qwen4DecodeStep.ATTENTION_WHOLE),
        (Phase.HC_MLP_P1, Qwen4DecodeStep.MIXER_WHOLE), *experts,
    ]  # fmt: skip
    assert layer_3 == [
        (Phase.HC_ATTN_P1, Qwen4DecodeStep.MIXER_WHOLE), (Phase.QSA_QKV, Qwen4DecodeStep.ATTENTION_WHOLE),
        (Phase.HC_MLP_P1, Qwen4DecodeStep.MIXER_WHOLE), *experts,
    ]  # fmt: skip
    assert [(phase, layer, arg) for phase, layer, _, arg in phases[-7:]] == [
        (Phase.HC_FINAL_P1, Q4.NLAYER, Qwen4DecodeStep.MIXER_WHOLE), (Phase.LM_HEAD, 0, 0),
        (Phase.SS_SCAN, 0, 0), (Phase.SS_SCAN, 0, 1),
        (Phase.SS_VERIFY, 0, 0), (Phase.SS_VERIFY, 0, 1), (Phase.SS_VERIFY, 0, 2),
    ]  # fmt: skip


def test_a_program_for_vllm_s_samplers_ends_at_the_lm_head():
    phases = Qwen4DecodeStep.phases(has_book=False, has_sampler=False, has_draft=False, is_moe_whole=True)

    assert phases[0] == (Phase.HC_ATTN_P1, 0, 0, Qwen4DecodeStep.MIXER_WHOLE)
    assert phases[-1] == (Phase.LM_HEAD, 0, 0, 0)
    assert [phase for phase, *_ in phases].count(Phase.MOE_ROUTER) == Q4.NLAYER


def test_the_fused_draft_follows_the_verdict_in_the_head_s_phase_order():
    draft_program = Qwen4DecodeStep.phases(has_book=True, has_sampler=True, has_draft=True, is_moe_whole=True)
    draft = [(phase, layer, flags, arg) for phase, layer, flags, arg in draft_program if phase >= Phase.DF_FC]
    layer_2 = [(phase, arg) for phase, layer, _, arg in draft[4:-5] if layer == 2]

    assert draft_program[: -len(draft)] == Qwen4DecodeStep.phases(
        has_book=True, has_sampler=True, has_draft=False, is_moe_whole=True
    )
    assert [phase for phase, *_ in draft[:4]] == [Phase.DF_FC, Phase.DF_CTXN, Phase.DF_CTXKV, Phase.DF_CTXPOST]
    assert len(draft) == 4 + Q4.DF_NL * len(Qwen4DecodeStep.DRAFT_LAYER_PHASES) + 5
    assert layer_2 == list(Qwen4DecodeStep.DRAFT_LAYER_PHASES)
    assert [(phase, flags) for phase, _, flags, _ in draft[-5:]] == [
        (Phase.DF_FINAL, 0), (Phase.DF_HSEL, Qwen4Abi.PF_NOSYNC), (Phase.DF_LMHEAD, 0), (Phase.DF_TOPK, 0),
        (Phase.DF_WALK, 0),
    ]  # fmt: skip


def test_the_previous_step_is_packed_for_ph_prev():
    words = [Qwen4DecodeStep.prev_pack(slot) for slot in range(Q4.RING)]

    assert all(word & Qwen4Abi.PREV_OUT for word in words)
    assert [word >> Qwen4Abi.PREV_SLOT_SHIFT for word in words] == list(range(Q4.RING))


@pytest.mark.parametrize(
    ("sampling_overrides", "is_applicable"),
    [
        ({}, True),
        ({"temperature": 0.0}, True),
        ({"min_p": 0.05}, False),
        ({"penalty": True}, False),
        ({"logprobs": 5}, False),
        ({"fly_window": 4}, False),
        ({"adaptive": "enabled"}, False),
    ],
)
def test_the_launch_samples_greedy_and_top_k_top_p_requests_only(sampling_overrides, is_applicable):
    runner = FakeRunner.of(**sampling_overrides)

    assert Qwen4SpecSampler.is_applicable(runner, Q4.TMAX, FakeRunner.REQ_IDX) is is_applicable
    assert not Qwen4SpecSampler.is_applicable(runner, 1, FakeRunner.REQ_IDX)


@pytest.mark.parametrize(("temperature", "is_block"), [(0.0, False), (0.7, True)])
def test_the_sampler_s_step_fields_name_the_request_s_rows_and_rule(temperature, is_block):
    runner = FakeRunner.of(temperature=temperature, top_k=20, top_p=0.95, is_block=is_block)
    req_idx = FakeRunner.REQ_IDX

    fields = Qwen4SpecSampler.inputs(runner, req_idx)

    assert fields["draft_logits_req"] == runner.speculator.draft_logits.values[req_idx].data_ptr()
    assert fields["cached_cand_req"] == runner.speculator.candidate_sampler.cached_candidate_ids[req_idx].data_ptr()
    assert fields["realized_scores_req"] == runner.speculator.candidate_sampler.scores[0].data_ptr()
    assert fields["draft_tokens_out"] == runner.speculator.draft_tokens[0].data_ptr()
    assert fields["temperature"] == pytest.approx(temperature)
    assert fields["top_k"] == 20 and fields["top_p"] == pytest.approx(0.95)
    assert fields["use_block_verif"] == int(is_block)


def test_a_launch_runs_one_running_request_s_full_verify_step():
    runner = FakeRunner.of()

    assert Qwen4DecodeLaunch.request_to_launch(runner, FakeScheduled.of()) == ("r", "")
    assert Qwen4DecodeLaunch.request_to_launch(runner, FakeScheduled.of(num_tokens=4, num_drafts=3)) == ("r", "")
    assert Qwen4DecodeLaunch.request_to_launch(runner, FakeScheduled.of(num_computed=16))[0] is None
    assert Qwen4DecodeLaunch.request_to_launch(runner, FakeScheduled.of(scheduled={"a": 8, "b": 8}))[0] is None
    assert Qwen4DecodeLaunch.request_to_launch(runner, FakeScheduled.of(new_reqs=["n"]))[0] is None
    assert Qwen4DecodeLaunch.request_to_launch(runner, FakeScheduled.of(copies=[(1, 2)]))[0] is None
    assert Qwen4DecodeLaunch.request_to_launch(runner, FakeScheduled.of(connector="connector"))[0] is None
    assert Qwen4DecodeLaunch.request_to_launch(runner, FakeScheduled.of(structured=True))[0] is None
    assert Qwen4DecodeLaunch.request_to_launch(runner, FakeScheduled.of(num_tokens=9, num_drafts=8))[0] is None


def test_vllm_s_step_of_a_launched_request_raises_but_a_resumed_one_starts_over(monkeypatch):
    monkeypatch.setattr(Qwen4DecodeLaunch, "banks", {"r": 0})
    with pytest.raises(RuntimeError, match="after megakernel launches"):
        Qwen4DecodeLaunch.refuse_vllm_step_after_launches(FakeScheduled.of(), "KV cache block copies")

    resumed_step = FakeScheduled.of(new_reqs=[types.SimpleNamespace(req_id="r")])
    Qwen4DecodeLaunch.refuse_vllm_step_after_launches(resumed_step, "a new request")
    assert "r" not in Qwen4DecodeLaunch.banks


def test_the_mamba_slots_are_each_group_s_block_at_the_request_s_state_column(monkeypatch):
    groups = (0, 2)
    runner = types.SimpleNamespace(
        model_state=types.SimpleNamespace(_mamba_state_idx_gpu=torch.tensor([0, 2, 1], dtype=torch.int32)),
        block_tables=types.SimpleNamespace(
            block_tables=[types.SimpleNamespace(gpu=torch.arange(12).view(3, 4) + 100 * group) for group in range(3)]
        ),
    )
    view = types.SimpleNamespace(groups=types.SimpleNamespace(mamba=groups))
    monkeypatch.setattr(Qwen4DecodeLaunch, "step", types.SimpleNamespace(view=view))

    assert Qwen4DecodeLaunch.mamba_slots(runner, 1).tolist() == [[6, 6], [206, 206]]


def test_the_gdn_layers_read_the_count_the_previous_step_sampled_whatever_vllm_resets(monkeypatch):
    ring_counts = torch.tensor([2, 3, 5, 7], dtype=torch.int32)
    step = types.SimpleNamespace(ring={"num_sampled": ring_counts}, gdn_committed=torch.zeros(1, dtype=torch.int32))
    vllm_counts = torch.tensor([4, 6], dtype=torch.int32)
    runner = types.SimpleNamespace(model_state=types.SimpleNamespace(num_accepted_tokens_gpu=vllm_counts))
    req_idx, slot = FakeRunner.REQ_IDX, 2
    monkeypatch.setattr(Qwen4DecodeLaunch, "step", step)
    monkeypatch.setattr(Qwen4DecodeLaunch, "banks", {"r": 0})

    # the launch before sampled its step: its ring slot's count, and no count for a request's first launch
    monkeypatch.setattr(Qwen4DecodeLaunch, "ring_slot", slot)
    ring_pointer = Qwen4DecodeLaunch.gdn_committed_ptr(runner, "r", req_idx)
    first_pointer = Qwen4DecodeLaunch.gdn_committed_ptr(runner, "first", req_idx)
    # vLLM's samplers finished the launch before: vLLM's count, copied before its preprocess_state resets it
    monkeypatch.setattr(Qwen4DecodeLaunch, "ring_slot", None)
    copy_pointer = Qwen4DecodeLaunch.gdn_committed_ptr(runner, "r", req_idx)
    vllm_counts[req_idx] = 1

    assert ring_pointer == ring_counts.data_ptr() + slot * ring_counts.element_size()
    assert first_pointer == 0
    assert copy_pointer == step.gdn_committed.data_ptr() and step.gdn_committed.tolist() == [6]


def test_a_launch_s_host_fields_name_the_request_s_block_tables_counts_and_replay_bank(monkeypatch):
    block_tables = [torch.arange(12, dtype=torch.int32).view(3, 4) + 100 * group for group in range(4)]
    groups = types.SimpleNamespace(attention=[1, 3], mamba=[2, 0])
    step = types.SimpleNamespace(view=types.SimpleNamespace(groups=groups, mamba_block_size=MAMBA_BLOCK_TOKENS))
    step.block_table_rows = types.MethodType(Qwen4DecodeStep.block_table_rows, step)
    vllm_counts = torch.tensor([4, 6], dtype=torch.int32)
    runner = types.SimpleNamespace(
        model_state=types.SimpleNamespace(rope_state=None, num_accepted_tokens_gpu=vllm_counts),
        block_tables=types.SimpleNamespace(block_tables=[types.SimpleNamespace(gpu=table) for table in block_tables]),
    )
    req_idx = FakeRunner.REQ_IDX
    monkeypatch.setattr(Qwen4DecodeLaunch, "step", step)
    monkeypatch.setattr(Qwen4DecodeLaunch, "banks", {})

    first = Qwen4DecodeLaunch.host_inputs(runner, "r", req_idx, Q4.TMAX, has_book=True)
    second = Qwen4DecodeLaunch.host_inputs(runner, "r", req_idx, Q4.TMAX, has_book=False)
    Qwen4Abi.StepIn.pack_into(bytearray(Qwen4Abi.StepIn.size), 0, first)

    assert (first["flags"], first["bank"], first["book_on"]) == (Qwen4Abi.FLAG_FIRST, 0, 1)
    assert (second["flags"], second["bank"], second["book_on"]) == (0, 1, 0)
    assert first["T"] == Q4.TMAX and first["req_idx"] == req_idx and first["mamba_block_size"] == MAMBA_BLOCK_TOKENS
    assert first["committed_ptr"] == vllm_counts[req_idx:].data_ptr()
    assert first["block_tables"] == [
        block_tables[1][req_idx].data_ptr(),
        block_tables[3][req_idx].data_ptr(),
        *[0] * (Q4.MAX_KV_GROUPS - 2),
    ]
    assert first["mamba_bt"] == [
        block_tables[2][req_idx].data_ptr(),
        block_tables[0][req_idx].data_ptr(),
        *[0] * (Q4.MAX_MAMBA_GROUPS - 2),
    ]


def test_a_layer_s_packed_copy_places_each_storage_after_the_previous_one_s_end():
    offsets, total = Qwen4ExpertPack.packed_offsets([300, 10, 300, Qwen4ExpertPack.ALIGN])

    assert offsets == [0, 512, 768, 1280] and total == 1280 + Qwen4ExpertPack.ALIGN


def test_a_call_through_the_installed_launch_s_ballast_returns_its_result_one_large_frame_above(vllm_restored):
    Qwen4DecodeLaunch.install(Rtx5090Nvfp4Fp8KvBackend.extension)

    def deepest(*args, **kwargs):
        return args, kwargs, sys._getframe(1).f_code.co_stacksize

    result = Qwen4DecodeLaunch.through_ballast(deepest, 1, x=2)

    assert result == ((1,), {"x": 2}, Qwen4DecodeLaunch.STACK_BALLAST_SLOTS)


@pytest.mark.parametrize(("options", "is_valid"), [("", True), ("embed,vision_host", True), ("embed,groups", False)])
def test_the_memory_plan_takes_its_own_options_only(monkeypatch, options, is_valid):
    monkeypatch.setenv(Qwen4MoeMemoryPlan.ENV, options)

    if is_valid:
        assert Qwen4MoeMemoryPlan.options() <= set(Qwen4MoeMemoryPlan.OPTIONS)
    else:
        with pytest.raises(ValueError, match="groups"):
            Qwen4MoeMemoryPlan.options()


def test_the_family_deploy_config_names_the_familys_classes_and_triton_draft_attention():
    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(REPO / "pear" / "configs"), version_base=None):
        config = compose(config_name="server", overrides=["model=checkpoint", "+qwen4_moe=deploy"])

    assert pkgutil.resolve_name(config.kernels) is Qwen4MoeDeployKernels
    assert issubclass(Qwen4MoeDeployKernels, Qwen4MoeVllmKernels) and issubclass(Qwen4MoeVllmKernels, DeployKernels)
    assert config.speculative.attention_backend == Qwen4MoeVllmAdapter.DRAFT_ATTENTION_BACKEND
    assert config.engine.compilation_config.cudagraph_mode == "FULL_DECODE_ONLY"
    assert config.engine.reasoning_parser == "qwen3"
    assert config.engine.enable_prefix_caching  # the server's own setting, whose Mamba state slots the step binds


def test_every_checkpoint_byte_and_the_unpacking_s_gather_round_trip_through_the_sm103_arena(monkeypatch):
    weights, scales = {}, {}
    offset = 0
    for name in MoePack.PROJECTIONS:
        rows, k = (Q4.HID, Q4.MOE_INTER) if name == "down_proj" else (Q4.MOE_INTER, Q4.HID)
        for data, width in ((weights, k // 2), (scales, k // Q4.NVFP4_BLOCK)):
            end = offset + rows * width
            data[name] = torch.arange(offset, end).reshape(1, rows, width)
            offset = end

    arena = MoePack.arena(weights, scales)
    assert arena.shape == (1, Q4.SM103_EXPERT_BYTES)
    assert torch.equal(arena.flatten().sort().values, torch.arange(offset))

    monkeypatch.setattr(Qwen4ExpertPack, "chunk_offsets", None)
    offsets = Qwen4ExpertPack.arena_offsets()
    w13 = torch.cat([weights["gate_proj"], weights["up_proj"]], dim=1)
    for (_, width), indices, expected in zip(Qwen4ExpertPack.UNPACKED_TENSORS, offsets, (w13, weights["down_proj"])):
        assert (indices % width == 0).all()
        actual = arena[0, indices[..., None] + torch.arange(width)]
        assert torch.equal(actual.reshape_as(expected), expected)


@pytest.mark.parametrize("has_compat_tokenizer", [True, False])
def test_a_checkpoint_s_fast_tokenizer_replaces_its_own_when_it_ships_one(tmp_path, has_compat_tokenizer):
    compat_dir = tmp_path / Qwen4MoeVllmAdapter.TOKENIZER_COMPAT
    if has_compat_tokenizer:
        compat_dir.mkdir()
        (compat_dir / Qwen4MoeVllmAdapter.TOKENIZER_FILE).write_text("{}")
    checkpoint_config = types.SimpleNamespace(model=str(tmp_path), tokenizer=str(tmp_path))
    named_config = types.SimpleNamespace(model=str(tmp_path), tokenizer="another/tokenizer")

    Qwen4MoeVllmAdapter.use_compat_tokenizer(checkpoint_config)
    Qwen4MoeVllmAdapter.use_compat_tokenizer(named_config)

    assert checkpoint_config.tokenizer == str(compat_dir if has_compat_tokenizer else tmp_path)
    assert named_config.tokenizer == "another/tokenizer"


@pytest.mark.skipif(shutil.which("c++") is None, reason="needs a C++ compiler")
@pytest.mark.parametrize("chunks", TILE_CHUNKS)
def test_set_range_gives_every_cta_of_every_grid_its_own_run_of_the_experts_tiles(tmp_path, chunks):
    header = (BLACKWELL_CSRC / "moe.cuh").read_text()  # the SM103 experts' tile ranges
    begin = header.index("struct TileRange")
    end = header.index("\n}", header.index("constexpr TileRange set_range(", begin)) + 2
    function = header[begin:end].replace("__host__ __device__ ", "")
    source = tmp_path / "tile_ranges.cc"
    # every CTA's tiles follow the one before's, cover every tile once, and stay within one expert on a grid of at
    # least as many CTAs as experts
    source.write_text(
        f"constexpr int NCHUNK = {chunks};\n"
        + function
        + f"""
int main() {{
  for (int experts = 0; experts <= {TILE_EXPERTS}; ++experts) {{
    for (int blocks = 1; blocks <= {TILE_CTAS}; ++blocks) {{
      int cursor = 0;
      for (int b = 0; b < blocks; ++b) {{
        auto tile = set_range(experts, blocks, b);
        if (tile.first != cursor || tile.count < 0) return 1;
        cursor += tile.count;
        if (blocks >= experts && tile.count && tile.first / NCHUNK != (cursor - 1) / NCHUNK) return 2;
      }}
      if (cursor != experts * NCHUNK) return 3;
    }}
  }}
}}
"""
    )
    executable = tmp_path / "tile_ranges"

    subprocess.run(["c++", "-std=c++17", "-O2", str(source), "-o", str(executable)], check=True)

    assert subprocess.run([str(executable)]).returncode == 0


def test_the_shipped_recipes_match_the_adapter_s_draft_backend_and_the_memory_plan_s_options():
    config = Qwen4ServerRecipeConfig.of("rtx5090")

    assert config.speculative.attention_backend == Qwen4MoeVllmAdapter.DRAFT_ATTENTION_BACKEND
    assert set(config.env.PEAR_DEPLOY_MEMORY_PLAN.split(",")) == set(Qwen4MoeMemoryPlan.OPTIONS)


def test_sm103_per_row_fp8_quantizer_preserves_shape_dtype_and_accuracy():
    torch.manual_seed(0)
    weight = torch.randn((128, Q4.HID), dtype=torch.bfloat16) * 0.25
    weight[0].zero_()
    weight[1] = 1e-9

    codes, scales = Qwen4DraftBinder.quantize_per_row_fp8(weight)

    assert codes.shape == weight.shape and codes.dtype == torch.uint8 and codes.is_contiguous()
    assert scales.shape == (weight.shape[0],) and scales.dtype == torch.float32 and scales.is_contiguous()
    assert bool(torch.isfinite(scales).all()) and bool((scales > 0).all())
    assert bool((codes[0] == 0).all())
    dequant = codes.view(torch.float8_e4m3fn).float() * scales[:, None]
    rel_err = (dequant[2:] - weight[2:].float()).norm() / weight[2:].float().norm()
    assert float(rel_err) < 0.04
