import shutil
import types

import numpy as np
import pytest
import torch
from vllm.platforms import current_platform
from vllm.v1.outputs import ModelRunnerOutput

from pear.models.qwen4_moe.deploy.blackwell.nvfp4.experts import Qwen4ExpertPack
from pear.models.qwen4_moe.deploy.common.extension import Qwen4MegakernelExtension
from pear.models.qwen4_moe.deploy.common.runner import Qwen4LaunchedOutput, Qwen4SpecSampler
from pear.models.qwen4_moe.deploy.common.step import (
    Q4,
    KvGroups,
    Phase,
    Qwen4Abi,
    Qwen4DecodeStep,
    Qwen4LayerBinder,
    Qwen4ModelView,
    Qwen4Program,
)
from pear.models.qwen4_moe.deploy.deploy_kernels import Qwen4MoeDeployKernels

# the megakernel's own tests run on the GPUs its builds target, with the builds of this process's GPU
CAPABILITY = current_platform.get_device_capability()
DEVICE_NAME = current_platform.get_device_name() if CAPABILITY is not None else ""
BACKENDS = [backend for backend in Qwen4MoeDeployKernels.GPU_BACKENDS if backend.supports_gpu(CAPABILITY, DEVICE_NAME)]
pytestmark = pytest.mark.skipif(
    not BACKENDS or shutil.which("nvcc") is None, reason="the Qwen4 MoE megakernel's builds and nvcc"
)

DEVICE = torch.device("cuda")
ERR_UNKNOWN_PHASE = 1 << 16  # megakernel_body.cuh: g_q4_sync.error of a phase id the build does not implement
UNUSED_PHASE = 200  # an id of no phase
HEAD_GAP_PHASE = 147  # an id of no phase among the head's: after the sampler's phases, before the draft's
LAUNCH_DELAY_CYCLES = 1 << 28  # a GPU sleep ahead of a launch: the host runs on while it is queued
BARRIER_PHASE_COUNTS = (2, 64, 500)  # the probe programs' lengths: a pair, a step's order of size, many
GRAPH_BARRIER_PHASES, GRAPH_REPLAYS = 16, 4  # the replayed program's barrier probes, and its replays
# two runs of one MoE layer on a full grid, in BF16 units in the last place of B_moe and words differing: the routed
# sum's atomic reduction order moves a sum across a BF16 rounding boundary in a few words
MOE_ORDER_ULPS, MOE_ORDER_WORDS = 8, 16
REPEAT_RUNS = 3  # launches of a repeat test, each from the same state
REPEAT_STD = 0.5  # the scale of a repeat test's random activations
CONTEXT = 300  # a sparse attention request's tokens before the step: its T new rows follow them
TIE_STEP = 0.5  # the tied sparse attention run's inputs and keys on this grid: many equal scores
STATE_READ, STATE_WRITE = 1, 2  # every Mamba group's slots a repeat run reads and writes: a rerun starts from the same
MIXER_LAYER, GDN_LAYER, QSA_LAYER = 3, 2, Q4.QSA_PERIOD - 1
# a Mamba block's tokens, the state slot of the block a step completes (neither the slot the step reads nor the one
# it writes), the request's block the step starts in, and the step's token that is the block's last
MAMBA_BLOCK_TOKENS, BOUNDARY_SLOT, BOUNDARY_BLOCK, BOUNDARY_TOKEN = 16, 0, 3, 4
SHORT_STEP = 3  # a step of fewer tokens than a verify step's: the decode projections' order
STALE_FILLS = (0x00, 0x3C)  # the bytes of the cache rows past a step's tokens in its two runs
CONTEXT_FILL = 0x3C  # the byte of a context block's rows in the run whose output must change
PLE_IDS = [11, 248044, 1000, 77, 248319, 5, 6, 7]  # a PLE step's tokens: ordinary ids and ids near the vocabulary's end
PLE_NGRAM_CTX = [3, 4, 0, 0]
NGRAM_PROBE_IDS = [5, 999, 1000, 1234, 7, 0, 248319, 3]  # ids below, at and past the probe's table rows
PROBE_SEED = 1  # of the QSA probe's block table and positions
REPLAY_ID_STRIDE = 100  # between the token ids of two replays
UVA_VALUES = 4096  # the host tensor's values a UVA view reads
MIXER_PHASES = [
    (Phase.HC_ATTN_P1, 0, 0), (Phase.HC_ATTN_P1, 0, 1), (Phase.HC_ATTN_P2, 0, 0),
    (Phase.HC_MLP_P1, 0, 0), (Phase.HC_MLP_P1, 0, 1), (Phase.HC_MLP_P2, 0, 0),
]  # fmt: skip
EXPERT_PHASES = [(Phase.MOE_ROUTER, 0, 0), (Phase.MOE_EXPERTS, 0, 0), (Phase.MOE_ROUND, 0, 0)]
WHOLE_MIXER_PHASES = [
    (Phase.HC_ATTN_P1, 0, Qwen4DecodeStep.MIXER_WHOLE),
    (Phase.HC_MLP_P1, 0, Qwen4DecodeStep.MIXER_WHOLE),
]
GDN_PHASES = (Phase.GDN_INPROJ, Phase.GDN_CORE, Phase.GDN_OUTPROJ)
QSA_PHASES = (Phase.QSA_QKV, Phase.QSA_SCORE, Phase.QSA_SELECT, Phase.QSA_ATTEND, Phase.QSA_O)
MIXER_OUTPUTS = ("H0", "H1", "u_attn", "u_moe", "J_attn", "J_moe")
HC_SCRATCH, HC_SYNC_BYTE, HC_SYNC_WORDS = 1, 1 << 20, (0, 32, 64)  # hc_ple.cuh: SCR_HC, SCR_SYNC, its counters
GDN_SCRATCH, QSA_SCRATCH = 2, 4  # runtime.cuh SCR_GDN, SCR_QSA
BF16_BYTES = 2  # of a bf16 value
# the rows an attention block's output projection reads, as (scratch, byte offset, values per token): gdn.cuh
# Scratch::o after its qkvz, ba and conv rows, qsa.cuh Scratch::gated after its proj, query and key rows
GDN_ROWS = (GDN_SCRATCH, BF16_BYTES * Q4.TMAX * (Q4.GDN_QKVZ + Q4.GDN_BA + Q4.GDN_QKV), Q4.GDN_OUT_K)
QSA_ROWS = (
    QSA_SCRATCH,
    BF16_BYTES * Q4.TMAX * (Q4.QSA_QKV_ROWS + Q4.QSA_OIN + Q4.QSA_KVH * Q4.QSA_HD),
    Q4.QSA_OIN,
)
UNPACK_EXPERTS, UNPACK_LAYERS, UNPACK_SEED, UNPACK_ORDER_SEED = 2, 3, 29, 31
UNPACK_ORDER = (0, 2, 1, 2, 0, 1)  # the staged layers run out of their load order
EXPERT_TENSORS = ("w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale")


class Probe:
    """PH_PROBE's reads (megakernel_body.cuh PROBE_*) and the scratch[SCR_GEMV] byte offsets of their outputs."""

    BARRIER, QSA, STATE, GLOBAL = 0, 1, 2, 3
    OFFSETS = {BARRIER: 0, QSA: 8192, STATE: 16384, GLOBAL: 24576}
    MAX_PHASES = 1024  # the barrier probe's arrival counters, then its mismatch count
    ROW_BYTES = 16  # the bytes a probe copies per row
    RING_POS_BYTES = 24  # a raw ring slot's 3 int64 M-RoPE positions
    RING_KEY_VALUES = 128  # a raw ring slot's key values, before its positions
    COUNTER_BYTES = 4  # a barrier arrival counter
    NGRAM_ROWS = 1000  # the N-gram table row the global probe reads: the token id modulo this
    STATE_ROWS = 6  # the state probe's rows: a conv, an ssm and the PLE state's first and last


class SyntheticQwen4:
    """vLLM's Qwen4Exp object graph (decoder, LM head, static forward context, KV cache groups) over random weights
    and caches of the checkpoint's shapes, the weights views of a few pools, for the bindings without the checkpoint."""

    NUM_BLOCKS = 6
    BLOCK_SIZE = 96  # a main KV block's tokens: whole raw rings of 12 and compressed rows of 4
    RING_CAP = 12
    STATE_SLOTS = 3
    CONV_ROWS = 10  # the conv's 3 inputs and the 7 drafts'
    PLE_ROWS = 16
    ROPE_POSITIONS = 4096
    GROUPS = {"gdn": 0, "ple": 3, "kv": 4, "comp": 5, "ring": 6}  # vLLM's KV cache group per cache, 10 GDN per group
    GDN_PER_GROUP = 10
    SEED = 0  # of the weights', states', caches' and N-gram table's draws
    WEIGHT_STD = 0.02  # the synthetic bf16 weights' scale
    CACHE_STD = 0.25  # the synthetic caches' scale: finite keys and values, as a served cache holds
    E4M3_NAN = 0x7F  # the first e4m3 byte that encodes NaN
    BLOCK_SCALE_BYTES = (0x28, 0x48)  # the experts' e4m3 block scales: bytes of 0.25 up to 3.75, finite outputs
    NVFP4_BACKEND = "FLASHINFER_CUTLASS"  # vLLM's NVFP4 MoE backend of the experts: w13 rows [up | gate]
    FP32_POOL = 1 << 20  # the fp32 weights' pool: the largest fp32 weight's values
    NGRAM_WEIGHT_SCALE = 0.25  # the N-gram table's weight scale

    def __init__(self, kv_dtype: torch.dtype, is_blnhc: bool, is_table_pinned: bool) -> None:
        self.device, self.generator = DEVICE, torch.Generator(device=DEVICE).manual_seed(self.SEED)
        self.pools = {
            torch.bfloat16: self.normal(Q4.VOCAB * Q4.HID),
            # the experts' packed e2m1 codes: every byte is a pair of them
            torch.uint8: torch.randint(
                0, 256, (Q4.NEXP * Q4.SM103_EXPERT_BYTES,), dtype=torch.uint8, generator=self.generator, device=DEVICE
            ),
            torch.float8_e4m3fn: self.block_scales(Q4.NEXP * Q4.W13_ROWS * Q4.HID // Q4.NVFP4_BLOCK),
            torch.float32: torch.rand(self.FP32_POOL, generator=self.generator, device=DEVICE),
        }
        self.context: dict = {}
        self.group_of: dict[str, int] = {}
        self.sm103_pack: tuple[torch.Tensor, torch.Tensor] | None = None
        self.kv_dtype, self.is_blnhc = kv_dtype, is_blnhc
        self.layers = [self.layer(index) for index in range(Q4.NLAYER)]
        # e4m3 bytes below 0x7f: finite values (0x7f and 0xff encode NaN)
        table = torch.randint(
            0,
            self.E4M3_NAN,
            (Probe.NGRAM_ROWS, Q4.PLE_TAB_COLS),
            dtype=torch.uint8,
            generator=torch.Generator().manual_seed(self.SEED),
        ).view(torch.float8_e4m3fn)
        self.ngram_table = table.pin_memory() if is_table_pinned else table
        self.layers[Q4.PLE_LAYER].ple = self.ple()
        self.decoder = types.SimpleNamespace(
            layers=self.layers,
            embed_tokens=self.linear(Q4.VOCAB, Q4.HID),
            hyper_connection_mixer=types.SimpleNamespace(
                hc_norm=self.linear(Q4.HS),
                input_mix_weight_down=self.linear(Q4.HC_LOW, Q4.HS),
                input_mix_weight_up=self.linear(Q4.HS, Q4.HC_LOW),
            ),
        )
        self.lm_head = self.linear(Q4.VOCAB, Q4.HID)

    def block_scales(self, count: int) -> torch.Tensor:
        """Finite e4m3 block scales of moderate size (no NaN byte): the synthetic experts' outputs stay finite."""
        low, high = self.BLOCK_SCALE_BYTES
        values = torch.randint(low, high, (count,), dtype=torch.uint8, generator=self.generator, device=self.device)

        return values.view(torch.float8_e4m3fn)

    def normal(self, count: int) -> torch.Tensor:
        """Small bf16 normals: weights and states whose phases' outputs stay finite."""
        values = torch.randn(count, generator=self.generator, device=self.device, dtype=torch.bfloat16)
        return values.mul_(self.WEIGHT_STD)

    def cache_values(self, count: int, dtype: torch.dtype) -> torch.Tensor:
        """Finite cache values of a cache's dtype: bf16, or FP8 e4m3 as the bytes vLLM allocates."""
        values = torch.randn(count, generator=self.generator, device=self.device) * self.CACHE_STD
        if dtype == torch.uint8:
            return values.to(torch.float8_e4m3fn).view(torch.uint8)

        return values.to(dtype)

    def weight(self, *shape: int, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
        return self.pools[dtype][: int(np.prod(shape))].view(shape)

    def linear(self, *shape: int, dtype: torch.dtype = torch.bfloat16) -> types.SimpleNamespace:
        return types.SimpleNamespace(weight=self.weight(*shape, dtype=dtype))

    def register(self, name: str, group: int, kv_cache: torch.Tensor | tuple[torch.Tensor, ...]) -> None:
        """A layer in the static forward context with its cache (a Mamba-like layer's: a tuple) and its group."""
        self.context[name] = types.SimpleNamespace(kv_cache=kv_cache)
        self.group_of[name] = group

    def layer(self, index: int) -> types.SimpleNamespace:
        prefix = f"model.layers.{index}"
        mixers = {
            name: types.SimpleNamespace(
                hc_norm=self.linear(Q4.HS),
                input_mix_weight_down_block_inject=self.linear(Q4.HC_DI_ROWS, Q4.HS),
                input_mix_weight_up=self.linear(Q4.HS, Q4.HC_LOW),
            )
            for name in ("attn_hyper_connection", "mlp_hyper_connection")
        }
        layer = types.SimpleNamespace(**mixers, mlp=self.moe(), ple=None)
        if Q4.is_qsa(index):
            layer.layer_type = "qwen_sparse_attention"
            layer.self_attn = self.qsa(prefix)
        else:
            layer.layer_type = Q4.GDN_LAYER_TYPE
            layer.linear_attn = self.gdn(prefix, index)

        return layer

    def moe(self) -> types.SimpleNamespace:
        experts = types.SimpleNamespace(
            quant_method=types.SimpleNamespace(nvfp4_backend=types.SimpleNamespace(name=self.NVFP4_BACKEND)),
            w13_weight=self.weight(Q4.NEXP, Q4.W13_ROWS, Q4.HID // 2, dtype=torch.uint8),
            w13_weight_scale=self.weight(Q4.NEXP, Q4.W13_ROWS, Q4.HID // Q4.NVFP4_BLOCK, dtype=torch.float8_e4m3fn),
            w2_weight=self.weight(Q4.NEXP, Q4.HID, Q4.MOE_INTER // 2, dtype=torch.uint8),
            w2_weight_scale=self.weight(Q4.NEXP, Q4.HID, Q4.MOE_INTER // Q4.NVFP4_BLOCK, dtype=torch.float8_e4m3fn),
            w13_weight_scale_2=self.weight(Q4.NEXP, dtype=torch.float32),
            w2_weight_scale_2=self.weight(Q4.NEXP, dtype=torch.float32),
            w13_input_scale=self.weight(Q4.NEXP, dtype=torch.float32),
            w2_input_scale=self.weight(Q4.NEXP, dtype=torch.float32),
        )
        if self.sm103_pack is None:  # every layer's experts are the same bytes: one arena serves them all
            self.sm103_pack = Qwen4ExpertPack.pack(experts)
        setattr(experts, Qwen4LayerBinder.PACKED_ATTRIBUTE, self.sm103_pack)
        scales_2 = (self.weight(Q4.NEXP, dtype=torch.float32), self.weight(Q4.NEXP, dtype=torch.float32))
        setattr(experts, Qwen4LayerBinder.SCALES_ATTRIBUTE, scales_2)

        return types.SimpleNamespace(
            gate=self.linear(Q4.NEXP, Q4.HID),
            shared_expert_gate=self.linear(1, Q4.HID),
            shared_expert=types.SimpleNamespace(
                gate_up_proj=self.linear(Q4.W13_ROWS, Q4.HID), down_proj=self.linear(Q4.HID, Q4.MOE_INTER)
            ),
            experts=types.SimpleNamespace(routed_experts=experts),
        )

    def gdn(self, prefix: str, index: int) -> types.SimpleNamespace:
        gdn = types.SimpleNamespace(
            prefix=f"{prefix}.linear_attn",
            in_proj_qkvz=self.linear(Q4.GDN_QKVZ, Q4.HID),
            in_proj_ba=self.linear(Q4.GDN_BA, Q4.HID),
            conv1d=self.linear(Q4.GDN_QKV, 1, Q4.GDN_CONV),
            A_log=self.weight(Q4.GDN_V_HEADS, dtype=torch.float32),
            dt_bias=self.weight(Q4.GDN_V_HEADS),
            norm=self.linear(Q4.GDN_HD),
            out_proj=self.linear(Q4.HID, Q4.GDN_OUT_K),
        )
        conv = self.normal(self.STATE_SLOTS * self.CONV_ROWS * Q4.GDN_QKV)
        ssm = torch.rand(
            self.STATE_SLOTS, Q4.GDN_V_HEADS, Q4.GDN_HD, Q4.GDN_HD, generator=self.generator, device=self.device
        )
        group = self.GROUPS["gdn"] + (index - index // Q4.QSA_PERIOD) // self.GDN_PER_GROUP
        self.register(gdn.prefix, group, (conv.view(self.STATE_SLOTS, self.CONV_ROWS, Q4.GDN_QKV), ssm))

        return gdn

    def qsa(self, prefix: str) -> types.SimpleNamespace:
        comp_cache = types.SimpleNamespace(prefix=f"{prefix}.self_attn.indexer.compressed_key_cache")
        ring_cache = types.SimpleNamespace(prefix=f"{prefix}.self_attn.indexer.raw_key_cache")
        attention = types.SimpleNamespace(
            layer_name=f"{prefix}.self_attn.attn",
            qkv_proj=self.linear(Q4.QSA_QKV_ROWS, Q4.HID),
            q_norm=self.linear(Q4.QSA_HD),
            k_norm=self.linear(Q4.QSA_HD),
            o_proj=self.linear(Q4.HID, Q4.QSA_OIN),
            rotary_emb=types.SimpleNamespace(
                mrope_section=list(Q4.MROPE_SECTION),
                rotary_dim=Q4.ROPE_DIM,
                cos_sin_cache=self.weight(self.ROPE_POSITIONS, Q4.ROPE_DIM),
            ),
            indexer=types.SimpleNamespace(
                q_layernorm=self.linear(Q4.QSA_ID),
                k_layernorm=self.linear(Q4.QSA_ID),
                compressed_key_cache=comp_cache,
                raw_key_cache=ring_cache,
            ),
        )
        kv_values = self.cache_values(self.NUM_BLOCKS * self.BLOCK_SIZE * Q4.QSA_KVH * Q4.QSA_KV_ROW, self.kv_dtype)
        if self.is_blnhc:  # [blocks][tokens][heads][k | v] memory, seen as [blocks][heads][tokens][k | v]
            kv = kv_values.view(self.NUM_BLOCKS, self.BLOCK_SIZE, Q4.QSA_KVH, Q4.QSA_KV_ROW).permute(0, 2, 1, 3)
        else:
            kv = kv_values.view(self.NUM_BLOCKS, Q4.QSA_KVH, self.BLOCK_SIZE, Q4.QSA_KV_ROW)
        comp_rows = self.BLOCK_SIZE // Q4.QSA_CR
        comp = self.cache_values(self.NUM_BLOCKS * comp_rows * Q4.QSA_ID, torch.bfloat16)
        ring = self.cache_values(self.NUM_BLOCKS * self.RING_CAP * Q4.RING_WIDTH, torch.bfloat16)
        ring = ring.view(self.NUM_BLOCKS, self.RING_CAP, 1, Q4.RING_WIDTH)
        # a slot's words after its key: its 3 int64 M-RoPE positions, here distinct rows of the rotary table
        positions = torch.arange(self.NUM_BLOCKS * self.RING_CAP * len(Q4.MROPE_SECTION), device=self.device)
        ring[..., Probe.RING_KEY_VALUES :].view(torch.int64).copy_(
            positions.view(self.NUM_BLOCKS, self.RING_CAP, 1, -1)
        )
        self.register(attention.layer_name, self.GROUPS["kv"], kv)
        self.register(comp_cache.prefix, self.GROUPS["comp"], comp.view(self.NUM_BLOCKS, comp_rows, 1, Q4.QSA_ID))
        self.register(ring_cache.prefix, self.GROUPS["ring"], ring)

        return attention

    def ple(self) -> types.SimpleNamespace:
        ple = types.SimpleNamespace(
            prefix=f"model.layers.{Q4.PLE_LAYER}.ple",
            kv_proj=self.linear(Q4.PLE_KV_ROWS, Q4.HID),
            norm_key=self.linear(Q4.HS),
            norm_query=self.linear(Q4.HS),
            norm_conv=self.linear(Q4.HS),
            conv1d=self.linear(Q4.HS, 1, Q4.GDN_CONV),
            ple_embedding=types.SimpleNamespace(
                ngram_embedding=types.SimpleNamespace(
                    weight=self.ngram_table, weight_scale=torch.tensor([self.NGRAM_WEIGHT_SCALE])
                ),
                layer_multipliers=torch.arange(Q4.NGRAM_MULTIPLIERS, dtype=torch.int64),
                ngram_heads_vocab_sizes=torch.full((Q4.PLE_HEADS,), Probe.NGRAM_ROWS, dtype=torch.int64),
                ngram_heads_offsets=torch.zeros(Q4.PLE_HEADS, dtype=torch.int64),
            ),
        )
        state = self.normal(self.STATE_SLOTS * self.PLE_ROWS * Q4.HS)
        self.register(ple.prefix, self.GROUPS["ple"], (state.view(self.STATE_SLOTS, self.PLE_ROWS, Q4.HS),))

        return ple

    def qsa_caches(self, index: int) -> dict[str, torch.Tensor]:
        """A QSA layer's main KV, compressed key and raw ring caches."""
        attention = self.layers[index].self_attn

        return {
            "kv": self.context[attention.layer_name].kv_cache,
            "comp": self.context[attention.indexer.compressed_key_cache.prefix].kv_cache,
            "ring": self.context[attention.indexer.raw_key_cache.prefix].kv_cache,
        }

    def view(self, extension: type[Qwen4MegakernelExtension]) -> Qwen4ModelView:
        """The model's tables as the megakernel binds them."""
        groups = KvGroups.of(self.group_of, self.decoder, [])

        return Qwen4ModelView.bind(self.decoder, self.lm_head, self.context, groups, extension)


class FakeMoeMethod:
    """A MoE method of vLLM's whose kernel holds a view of a layer's expert scales."""

    __module__ = Qwen4ExpertPack.KERNEL_MODULES + ".fake"

    def __init__(self, layer: torch.nn.Module) -> None:
        self.moe_kernel = types.SimpleNamespace()
        self.scale_bytes = layer.w13_weight_scale.view(torch.uint8)[1:]


class StepRun:
    """Programs launched on a step's buffers from their host records, the probes' outputs read from scratch[SCR_GEMV]."""

    def __init__(self, step: Qwen4DecodeStep) -> None:
        self.step = step
        self.out = step.scratch[0]

    def launch(self, phases: list[tuple[int, int, int, int]], inputs: dict) -> None:
        """A program of the phases with the StepIn fields of inputs, run to its end."""
        program = self.step.program(phases)
        self.out.zero_()
        self.launch_record(program, self.step.write_record(inputs))
        torch.cuda.synchronize()

    def launch_record(self, program: Qwen4Program, record: torch.Tensor) -> None:
        """Copy a host record into the device StepIn and launch a program, as Qwen4DecodeStep.launch does."""
        self.step.step_in.copy_(record, non_blocking=True)
        self.step.extension.ops().launch_step(program.args, self.step.num_ctas)

    def capture(self, program: Qwen4Program) -> list[torch.cuda.CUDAGraph]:
        """CUDA graphs of a program's launch and its record's copy, one per host record."""
        graphs = []
        for record in self.step.host_in:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                self.launch_record(program, record)
            graphs.append(graph)

        return graphs

    def replay(self, graphs: list[torch.cuda.CUDAGraph], inputs: dict) -> None:
        """Write the next host record and replay the graph that copies it."""
        parity = self.step.launch_count % len(graphs)
        self.step.write_record(inputs)
        graphs[parity].replay()
        self.step.host_in_done[parity].record()
        self.step.copy_health()

    def bytes_at(self, probe: int, offset: int, count: int) -> torch.Tensor:
        """A probe's output bytes."""
        start = Probe.OFFSETS[probe] + offset

        return self.out[start : start + count].cpu()

    def random_activations(self, seed: int) -> dict:
        """The step's activations filled with random values, and their copies."""
        generator = torch.Generator(device=DEVICE).manual_seed(seed)
        for buffer in self.step.act.values():
            if buffer.is_floating_point():
                buffer.copy_(torch.randn(buffer.shape, generator=generator, device=DEVICE) * REPEAT_STD)
            else:
                buffer.zero_()

        return {name: buffer.clone() for name, buffer in self.step.act.items()}

    def run_from(self, start: dict, phases: list, inputs: dict, extra_outputs=dict) -> dict:
        """The activations, and what extra_outputs reads, after the phases run from the start activations."""
        for name, buffer in self.step.act.items():
            buffer.copy_(start[name])
        self.launch(phases, inputs)

        return {**{name: buffer.clone() for name, buffer in self.step.act.items()}, **extra_outputs()}

    def attention_rows(self, scratch: int, byte_offset: int, width: int) -> torch.Tensor:
        """A copy of the TMAX bf16 rows an attention block's output projection reads, from its scratch."""
        row_bytes = self.step.scratch[scratch][byte_offset:][: Q4.TMAX * width * BF16_BYTES]

        return row_bytes.view(torch.bfloat16).view(Q4.TMAX, width).clone()

    def sparse_attention_inputs(self, model: SyntheticQwen4) -> tuple[dict, torch.Tensor]:
        """The StepIn fields of a full step after CONTEXT tokens of the QSA layer, and its block table."""
        table = torch.arange(model.NUM_BLOCKS, dtype=torch.int32, device=DEVICE).flip(0)
        rows = [0] * Q4.MAX_KV_GROUPS
        for group in ("kv_group", "comp_group", "ring_group"):
            rows[self.step.view.layers[QSA_LAYER]["qsa"][group]] = table.data_ptr()
        inputs = dict(
            T=Q4.TMAX, L=CONTEXT + Q4.TMAX, ctx=CONTEXT, flags=Qwen4Abi.FLAG_FIRST,
            positions=list(range(CONTEXT, CONTEXT + Q4.TMAX)) * len(Q4.MROPE_SECTION), block_tables=rows,
        )  # fmt: skip

        return inputs, table

    @staticmethod
    def differing_bytes(runs: list[dict]) -> dict[str, int]:
        """Per output, the most bytes by which a run differs from the first."""
        return {
            name: max(int((run[name].view(torch.uint8) != runs[0][name].view(torch.uint8)).sum()) for run in runs[1:])
            for name in runs[0]
        }

    @staticmethod
    def bf16_ulps(values: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
        """The distance of bf16 values from a reference, in units in the last place."""

        def number_line(tensor: torch.Tensor) -> torch.Tensor:
            bits = tensor.view(torch.int16).to(torch.int32)
            return torch.where(bits < 0, -(bits & 0x7FFF), bits)

        return (number_line(values) - number_line(reference)).abs()


@pytest.fixture(scope="module", params=BACKENDS, ids=[backend.extension.OP_NAMESPACE for backend in BACKENDS])
def extension(request) -> type[Qwen4MegakernelExtension]:
    request.param.extension.load()

    return request.param.extension


@pytest.fixture(scope="module")
def synthetic(extension) -> dict[tuple[bool, bool], SyntheticQwen4]:
    """Synthetic models by (BLNHC main cache, pinned N-gram table)."""
    return {
        (is_blnhc, is_pinned): SyntheticQwen4(extension.kv_dtype(), is_blnhc, is_pinned)
        for is_blnhc, is_pinned in ((True, True), (False, False))
    }


@pytest.fixture(scope="module")
def step(extension, synthetic) -> Qwen4DecodeStep:
    return Qwen4DecodeStep(synthetic[(True, True)].view(extension), extension, DEVICE)


@pytest.fixture
def unpacked_layers(monkeypatch, extension) -> tuple[list[tuple[torch.nn.Module, FakeMoeMethod]], list[dict]]:
    """UNPACK_LAYERS synthetic MoE layers whose converted weights view staging buffers unpacked from their arenas,
    their MoE methods, and the weights vLLM's conversion left."""
    for name in ("staging", "next_layer", "pending_prefetches", "buffer_of", "buffer_layer_ids", "events"):
        monkeypatch.setattr(Qwen4ExpertPack, name, {})
    for name in ("sources", "tables"):
        monkeypatch.setattr(Qwen4ExpertPack, name, {})
    monkeypatch.setattr(Qwen4ExpertPack, "layout", [])
    monkeypatch.setattr(Qwen4ExpertPack, "copy_stream", torch.cuda.Stream())
    monkeypatch.setattr(Qwen4ExpertPack, "ops", extension.ops())
    order = torch.Generator().manual_seed(UNPACK_ORDER_SEED)
    w13_order, w2_order = torch.randperm(Q4.W13_ROWS, generator=order), torch.randperm(Q4.HID, generator=order)
    shapes = dict(
        w13_weight=(UNPACK_EXPERTS, Q4.W13_ROWS, Q4.HID // 2),
        w2_weight=(UNPACK_EXPERTS, Q4.HID, Q4.MOE_INTER // 2),
        w13_weight_scale=(UNPACK_EXPERTS, Q4.W13_ROWS, Q4.HID // Q4.NVFP4_BLOCK),
        w2_weight_scale=(UNPACK_EXPERTS, Q4.HID, Q4.MOE_INTER // Q4.NVFP4_BLOCK),
    )

    layers, converted_weights = [], []
    for seed in range(UNPACK_LAYERS):
        generator = torch.Generator(device=DEVICE).manual_seed(UNPACK_SEED + seed)
        checkpoint = {
            name: torch.randint(0, 256, shape, dtype=torch.uint8, generator=generator, device=DEVICE)
            for name, shape in shapes.items()
        }
        ones = torch.ones(Q4.NEXP, device=DEVICE)
        packed_experts = Qwen4ExpertPack.pack(
            types.SimpleNamespace(**checkpoint, w13_weight_scale_2=ones, w2_weight_scale_2=ones)
        )
        w13 = checkpoint["w13_weight"]
        layer_weights = dict(
            w13_weight=torch.cat([w13[:, Q4.MOE_INTER :], w13[:, : Q4.MOE_INTER]], dim=1)[:, w13_order].contiguous(),
            w2_weight=checkpoint["w2_weight"][:, w2_order].contiguous(),
            w13_weight_scale=checkpoint["w13_weight_scale"],
            w2_weight_scale=checkpoint["w2_weight_scale"],
        )
        layer = torch.nn.Module()
        for name, tensor in layer_weights.items():
            layer.register_parameter(name, torch.nn.Parameter(tensor, requires_grad=False))
        setattr(layer, Qwen4LayerBinder.PACKED_ATTRIBUTE, packed_experts)
        method = FakeMoeMethod(layer)
        converted_weights.append({name: getattr(layer, name).detach().clone() for name in EXPERT_TENSORS})
        Qwen4ExpertPack.to_unpacked(method, layer, [checkpoint["w13_weight"][0], checkpoint["w2_weight"][0]])
        layers.append((layer, method))

    return layers, converted_weights


def test_the_compiler_lays_out_the_abi_as_the_packer_does(extension):
    ops = extension.ops()
    is_sm103, is_kv_fp8, draft_format, is_host_tables, arch_code, resident_ctas = ops.build_config()
    Qwen4Abi.check(ops.abi_layout())

    assert (bool(is_sm103), bool(is_kv_fp8), draft_format, bool(is_host_tables), arch_code) == (
        extension.IS_SM103,
        extension.IS_KV_FP8,
        extension.draft_format(),
        extension.IS_HOST_TABLES,
        extension.ARCH_CODE,
    )
    assert resident_ctas >= 1


def test_the_view_binds_all_forty_layers_in_place(extension, synthetic):
    model = synthetic[(True, True)]
    view = model.view(extension)
    qsa = view.layers[QSA_LAYER]["qsa"]
    gdn = view.layers[0]["gdn"]
    kv = model.context[model.layers[QSA_LAYER].self_attn.layer_name].kv_cache

    assert len(view.layers) == Q4.NLAYER
    assert [table["kind"] for table in view.layers].count(Qwen4LayerBinder.LAYER_QSA) == Q4.NLAYER // Q4.QSA_PERIOD
    assert qsa["kv_base"] == kv.data_ptr() and qsa["kv_stride_tok"] == kv.stride(2) * kv.element_size()
    assert gdn["in_proj_qkvz"] == model.layers[0].linear_attn.in_proj_qkvz.weight.data_ptr()
    assert len(view.groups.mamba) == len(set(model.group_of.values())) - len(view.groups.attention)
    assert len(view.groups.attention) == len({model.GROUPS[name] for name in ("kv", "comp", "ring")})
    if not extension.IS_SM103:  # the experts in place: vLLM's tensors' own addresses
        experts = model.layers[0].mlp.experts.routed_experts
        assert view.layers[0]["moe"]["w13_weight"] == experts.w13_weight.data_ptr()
        assert view.layers[0]["moe"]["w13_up_first"] == Qwen4LayerBinder.IN_PLACE_BACKENDS[model.NVFP4_BACKEND]


def test_the_step_s_own_buffers_stay_under_their_ceiling(step):
    assert step.buffer_bytes < Qwen4DecodeStep.BUFFER_LIMIT_BYTES


@pytest.mark.parametrize("num_phases", BARRIER_PHASE_COUNTS)
def test_the_grid_barrier_orders_every_phase(step, num_phases):
    run = StepRun(step)
    phases = [(Phase.PROBE, index, 0, Probe.BARRIER) for index in range(num_phases)]

    run.launch(phases, dict(T=1))

    arrivals = run.bytes_at(Probe.BARRIER, 0, Probe.COUNTER_BYTES * (Probe.MAX_PHASES + 1)).view(torch.int32)
    assert arrivals[:num_phases].tolist() == [step.num_ctas] * num_phases
    assert arrivals[Probe.MAX_PHASES].item() == 0
    assert step.extension.ops().sync_errors()[0] == 0


def test_a_cuda_graph_replays_the_launch_with_each_step_s_record(step, synthetic):
    run = StepRun(step)
    embed = synthetic[(True, True)].decoder.embed_tokens.weight
    phases = [(Phase.PROBE, index, 0, Probe.BARRIER) for index in range(GRAPH_BARRIER_PHASES)]
    phases.append((Phase.PROBE, 0, 0, Probe.GLOBAL))
    program = step.program(phases)
    run.launch(phases, dict(T=1, ids=[0] * Q4.TMAX))
    graphs = run.capture(program)

    for replay in range(GRAPH_REPLAYS):
        ids = [replay * REPLAY_ID_STRIDE + row for row in range(Q4.TMAX)]
        run.out.zero_()
        run.replay(graphs, dict(T=Q4.TMAX, ids=ids))
        torch.cuda.synchronize()
        arrivals = run.bytes_at(Probe.BARRIER, 0, Probe.COUNTER_BYTES * GRAPH_BARRIER_PHASES).view(torch.int32)
        rows = run.bytes_at(Probe.GLOBAL, 0, Q4.TMAX * Probe.ROW_BYTES).view(Q4.TMAX, Probe.ROW_BYTES)

        assert arrivals.tolist() == [step.num_ctas] * GRAPH_BARRIER_PHASES, replay
        assert rows.tolist() == [embed[token].view(torch.uint8)[: Probe.ROW_BYTES].tolist() for token in ids], replay
    assert step.extension.ops().sync_errors()[0] == 0


@pytest.mark.parametrize("is_blnhc", [True, False], ids=["BLNHC", "BLHNC"])
def test_the_qsa_probe_reads_each_cache_at_vllm_s_runtime_strides(extension, synthetic, is_blnhc):
    model = synthetic[(is_blnhc, is_blnhc)]
    step = Qwen4DecodeStep(model.view(extension), extension, DEVICE)
    attention = model.layers[QSA_LAYER].self_attn
    kv = model.context[attention.layer_name].kv_cache
    comp = model.context[attention.indexer.compressed_key_cache.prefix].kv_cache
    ring = model.context[attention.indexer.raw_key_cache.prefix].kv_cache
    generator = np.random.default_rng(PROBE_SEED)
    table = torch.tensor(generator.permutation(model.NUM_BLOCKS), dtype=torch.int32, device=DEVICE)
    positions = sorted(generator.choice(model.NUM_BLOCKS * model.BLOCK_SIZE, Q4.TMAX, replace=False).tolist())
    rows = [0] * Q4.MAX_KV_GROUPS
    for group in ("kv_group", "comp_group", "ring_group"):
        rows[step.view.layers[QSA_LAYER]["qsa"][group]] = table.data_ptr()
    run = StepRun(step)

    inputs = dict(T=Q4.TMAX, positions=positions * len(Q4.MROPE_SECTION), block_tables=rows)
    run.launch([(Phase.PROBE, QSA_LAYER, 0, Probe.QSA)], inputs)

    element = kv.element_size()
    expected_kv = [
        kv[table[position // model.BLOCK_SIZE], head, position % model.BLOCK_SIZE]
        .view(torch.uint8)[part * Q4.QSA_HD * element :][: Probe.ROW_BYTES]
        .tolist()
        for position in positions
        for head in range(Q4.QSA_KVH)
        for part in range(2)
    ]
    rows_per_block = model.BLOCK_SIZE // Q4.QSA_CR
    expected_comp = [
        comp[table[position // Q4.QSA_CR // rows_per_block], position // Q4.QSA_CR % rows_per_block, 0]
        .view(torch.uint8)[: Probe.ROW_BYTES]
        .tolist()
        for position in positions
    ]
    expected_ring = [
        ring[table[0], position % model.RING_CAP, 0].view(torch.uint8)[: Probe.ROW_BYTES].tolist()
        + ring[table[0], position % model.RING_CAP, 0, Probe.RING_KEY_VALUES :].view(torch.uint8).tolist()
        for position in positions
    ]
    # the probe's outputs in turn: the K and V rows of each KV head, the compressed keys, the ring slots
    kv_count = len(expected_kv) * Probe.ROW_BYTES
    comp_count = Q4.TMAX * Probe.ROW_BYTES
    ring_row = Probe.ROW_BYTES + Probe.RING_POS_BYTES
    kv_bytes = run.bytes_at(Probe.QSA, 0, kv_count).view(-1, Probe.ROW_BYTES)
    comp_bytes = run.bytes_at(Probe.QSA, kv_count, comp_count).view(-1, Probe.ROW_BYTES)
    ring_bytes = run.bytes_at(Probe.QSA, kv_count + comp_count, Q4.TMAX * ring_row).view(-1, ring_row)
    assert kv_bytes.tolist() == expected_kv
    assert comp_bytes.tolist() == expected_comp
    assert ring_bytes.tolist() == expected_ring


def test_the_state_probe_reads_the_request_s_mamba_slots(step, synthetic):
    model = synthetic[(True, True)]
    gdn = model.layers[0].linear_attn
    conv, ssm = model.context[gdn.prefix].kv_cache
    (ple,) = model.context[model.layers[Q4.PLE_LAYER].ple.prefix].kv_cache
    slots = [[0, 0] for _ in range(Q4.MAX_MAMBA_GROUPS)]
    slots[step.view.layers[0]["gdn"]["mamba_group"]] = [2, 2]
    slots[step.view.global_table["ple_mamba_group"]] = [1, 1]
    run = StepRun(step)

    run.launch([(Phase.PROBE, 0, 0, Probe.STATE)], dict(T=1, mamba_slots=sum(slots, [])))

    def first_bytes(tensor: torch.Tensor) -> list[int]:
        return tensor.contiguous().view(torch.uint8)[: Probe.ROW_BYTES].tolist()

    state_rows = run.bytes_at(Probe.STATE, 0, Probe.STATE_ROWS * Probe.ROW_BYTES)
    assert state_rows.view(Probe.STATE_ROWS, Probe.ROW_BYTES).tolist() == [
        first_bytes(conv[2, 0]),
        first_bytes(conv[2, -1]),
        first_bytes(ssm[2].flatten()),
        first_bytes(ssm[2].flatten()[-4:]),
        first_bytes(ple[1, 0]),
        first_bytes(ple[1, -1]),
    ]


@pytest.mark.parametrize("is_pinned", [True, False], ids=["pinned", "registered"])
def test_the_global_probe_reads_the_n_gram_table_over_uva(extension, synthetic, is_pinned):
    model = synthetic[(is_pinned, is_pinned)]
    step = Qwen4DecodeStep(model.view(extension), extension, DEVICE)
    run = StepRun(step)

    run.launch([(Phase.PROBE, 0, 0, Probe.GLOBAL)], dict(T=Q4.TMAX, ids=NGRAM_PROBE_IDS))

    table_rows = run.bytes_at(Probe.GLOBAL, Q4.TMAX * Probe.ROW_BYTES, Q4.TMAX * Probe.ROW_BYTES).view(Q4.TMAX, -1)
    # a pageable table is read through the host's page tables, or through pages host_uva_ptr registered, which torch
    # counts as pinned from then on
    assert model.ngram_table.device.type == "cpu" and (model.ngram_table.is_pinned() or not is_pinned)
    assert table_rows.tolist() == [
        model.ngram_table[token % Probe.NGRAM_ROWS].view(torch.uint8)[: Probe.ROW_BYTES].tolist()
        for token in NGRAM_PROBE_IDS
    ]


def test_a_host_tensor_s_uva_view_reads_its_bytes(extension):
    host = torch.arange(UVA_VALUES, dtype=torch.int32)

    view = extension.ops().host_uva_view(host)

    # read by device kernels through the mapped address, then from device memory
    assert view.is_cuda and view.to(torch.int64).sum().item() == host.to(torch.int64).sum().item()
    host[7] = -1
    assert view[7:8].clone().item() == -1


@pytest.mark.parametrize("unused_phase", [UNUSED_PHASE, HEAD_GAP_PHASE])
def test_an_unimplemented_phase_is_reported_not_skipped(step, unused_phase):
    run = StepRun(step)

    run.launch([(Phase.PROBE, 0, 0, Probe.BARRIER), (unused_phase, 0, 0, 0), (Phase.PROBE, 1, 0, Probe.BARRIER)], {})

    assert step.extension.ops().sync_errors()[0] == ERR_UNKNOWN_PHASE | unused_phase
    second_arrivals = run.bytes_at(Probe.BARRIER, Probe.COUNTER_BYTES, Probe.COUNTER_BYTES).view(torch.int32)
    assert second_arrivals.item() == step.num_ctas
    assert step.extension.ops().sync_errors()[0] == 0


def test_the_mixer_and_ple_phases_run_on_the_bound_tables(step, synthetic):
    model = synthetic[(True, True)]
    act = step.act
    for buffer in act.values():
        buffer.zero_()
    slots = [[0, 0] for _ in range(Q4.MAX_MAMBA_GROUPS)]
    slots[step.view.global_table["ple_mamba_group"]] = [STATE_READ, STATE_WRITE]
    final_layer = Q4.NLAYER
    phases = [
        (Phase.HC_ATTN_P1, 0, 0, 0), (Phase.HC_ATTN_P1, 0, 0, 1), (Phase.HC_ATTN_P2, 0, 0, 0),
        (Phase.HC_MLP_P1, 0, 0, 0), (Phase.HC_MLP_P1, 0, 0, 1), (Phase.HC_MLP_P2, 0, 0, 0),
        (Phase.PLE_KV, 1, 0, 0), (Phase.PLE_GATE, 1, 0, 0), (Phase.PLE_CONV, 1, 0, 0),
        (Phase.HC_ATTN_P1, 1, 0, 0), (Phase.HC_ATTN_P1, 1, 0, 1), (Phase.HC_ATTN_P2, 1, 0, 0),
        (Phase.HC_FINAL_P1, final_layer, 0, 0), (Phase.HC_FINAL_P1, final_layer, 0, 1),
        (Phase.HC_FINAL_P2, final_layer, 0, 0),
    ]  # fmt: skip
    inputs = dict(
        T=Q4.TMAX, ids=PLE_IDS, ngram_ctx=PLE_NGRAM_CTX, flags=Qwen4Abi.FLAG_FIRST,
        mamba_slots=sum(slots, []),
    )  # fmt: skip

    StepRun(step).launch(phases, inputs)

    ple_state = model.context[model.layers[Q4.PLE_LAYER].ple.prefix].kv_cache[0]
    assert step.extension.ops().sync_errors()[0] == 0
    for name in ("H0", "H1", "u_attn", "u_moe", "y"):
        assert torch.isfinite(act[name]).all() and act[name].abs().sum() > 0, name
    assert torch.isfinite(ple_state[STATE_WRITE]).all()


@pytest.mark.parametrize("tokens", [Q4.TMAX, SHORT_STEP])
def test_each_mixer_in_one_phase_writes_the_bytes_of_its_three_phases(step, tokens):
    run = StepRun(step)
    start = run.random_activations(seed=23)
    mixers = [(Phase.HC_ATTN_P1, Phase.HC_ATTN_P2, 0), (Phase.HC_ATTN_P1, Phase.HC_ATTN_P2, MIXER_LAYER),
              (Phase.HC_MLP_P1, Phase.HC_MLP_P2, MIXER_LAYER), (Phase.HC_FINAL_P1, Phase.HC_FINAL_P2, Q4.NLAYER)]  # fmt: skip
    split_phases = [(phase, layer, 0, arg) for p1, p2, layer in mixers for phase, arg in ((p1, 0), (p1, 1), (p2, 0))]
    whole_phases = [(p1, layer, 0, Qwen4DecodeStep.MIXER_WHOLE) for p1, _, layer in mixers]
    inputs = dict(T=tokens, ids=PLE_IDS, flags=Qwen4Abi.FLAG_FIRST)

    runs = [run.run_from(start, phases, inputs) for phases in (split_phases, whole_phases, whole_phases)]

    differing_bytes = StepRun.differing_bytes(runs)
    counters = step.scratch[HC_SCRATCH][HC_SYNC_BYTE:].view(torch.int32)[: max(HC_SYNC_WORDS) + 1]
    assert step.extension.ops().sync_errors()[0] == 0
    assert all(count == 0 for count in differing_bytes.values()), differing_bytes
    assert not torch.equal(runs[0]["u_moe"], start["u_moe"]) and not torch.equal(runs[0]["y"], start["y"])
    assert counters[list(HC_SYNC_WORDS)].tolist() == [0, 0, 0]  # the last CTA zeroed them for the next mixer


@pytest.mark.parametrize("tokens", [Q4.TMAX, SHORT_STEP])
def test_each_moe_block_in_one_phase_writes_what_its_three_phases_write(step, tokens):
    run = StepRun(step)
    start = run.random_activations(seed=31)
    split_phases = [(phase, MIXER_LAYER, 0, arg) for phase, _, arg in EXPERT_PHASES]
    whole_phases = [(Phase.MOE_ROUTER, MIXER_LAYER, 0, Qwen4DecodeStep.MOE_WHOLE)]
    inputs = dict(T=tokens, flags=Qwen4Abi.FLAG_FIRST)

    outputs = [
        run.run_from(start, phases, inputs)["B_moe"][:tokens] for phases in (split_phases, whole_phases, whole_phases)
    ]

    ulps = [StepRun.bf16_ulps(output, outputs[0]) for output in outputs[1:]]
    assert step.extension.ops().sync_errors()[0] == 0
    assert outputs[0].isfinite().all() and not torch.equal(outputs[0], start["B_moe"][:tokens])
    assert max(int((distance > 0).sum()) for distance in ulps) <= MOE_ORDER_WORDS
    assert max(int(distance.max()) for distance in ulps) <= MOE_ORDER_ULPS


@pytest.mark.parametrize("part", ["mixers", "experts", "mixers_experts", "whole", "whole_experts"])
def test_a_layer_s_mixers_repeat_their_bytes_and_its_experts_stay_finite_from_the_same_state(step, part):
    run = StepRun(step)
    start = run.random_activations(seed=7)
    part_phases = dict(
        mixers=MIXER_PHASES, experts=EXPERT_PHASES, mixers_experts=MIXER_PHASES + EXPERT_PHASES,
        whole=WHOLE_MIXER_PHASES, whole_experts=WHOLE_MIXER_PHASES + EXPERT_PHASES,
    )[part]  # fmt: skip
    phases = [(phase, MIXER_LAYER, 0, arg) for phase, _, arg in part_phases]
    inputs = dict(T=Q4.TMAX, flags=Qwen4Abi.FLAG_FIRST)

    runs = [run.run_from(start, phases, inputs) for _ in range(REPEAT_RUNS)]

    differing_bytes = StepRun.differing_bytes(runs)
    assert step.extension.ops().sync_errors()[0] == 0
    if "mixers" in part or "whole" in part:
        for name in MIXER_OUTPUTS:
            assert differing_bytes[name] == 0 and not torch.equal(runs[0][name], start[name]), (name, differing_bytes)
    if "experts" in part:  # finite synthetic NVFP4 experts: the routed sum's order may vary its last bits
        assert torch.isfinite(runs[0]["B_moe"]).all() and not torch.equal(runs[0]["B_moe"], start["B_moe"])


def test_a_gated_deltanet_layer_s_mixer_attention_and_states_repeat_their_bytes_from_the_same_state(step, synthetic):
    model = synthetic[(True, True)]
    run = StepRun(step)
    start = run.random_activations(seed=11)
    conv, ssm = model.context[model.layers[GDN_LAYER].linear_attn.prefix].kv_cache
    layer_phases = MIXER_PHASES[:3] + [(phase, 0, 0) for phase in GDN_PHASES] + MIXER_PHASES[3:] + EXPERT_PHASES
    phases = [(phase, GDN_LAYER, 0, arg) for phase, _, arg in layer_phases]
    inputs = dict(
        T=Q4.TMAX, flags=Qwen4Abi.FLAG_FIRST,
        mamba_slots=[STATE_READ, STATE_WRITE] * Q4.MAX_MAMBA_GROUPS,
    )  # fmt: skip

    def attention_outputs() -> dict:
        states = {"conv": conv[STATE_WRITE].clone(), "ssm": ssm[STATE_WRITE].clone()}
        return {**states, "o": run.attention_rows(*GDN_ROWS)}

    runs = [run.run_from(start, phases, inputs, attention_outputs) for _ in range(REPEAT_RUNS)]

    differing_bytes = StepRun.differing_bytes(runs)
    assert step.extension.ops().sync_errors()[0] == 0
    # every run reads the slot STATE_READ: the mixer's outputs, the attention's rows and output, and the states it
    # writes repeat (the experts' sum after them may vary its last bits)
    for name in ("H1", "u_attn", "o", "B_attn", "conv", "ssm"):
        assert differing_bytes[name] == 0, (name, differing_bytes)
        assert torch.isfinite(runs[0][name]).all(), name
    assert not torch.equal(runs[0]["B_attn"], start["B_attn"])
    assert not torch.equal(runs[0]["conv"], conv[STATE_READ]) and not torch.equal(runs[0]["ssm"], ssm[STATE_READ])


@pytest.mark.parametrize("is_tied", [False, True])
def test_a_sparse_attention_layer_s_mixer_attention_and_caches_repeat_their_bytes_from_the_same_state(
    step, synthetic, is_tied
):
    model = synthetic[(True, True)]
    run = StepRun(step)
    run.random_activations(seed=13)
    caches = model.qsa_caches(QSA_LAYER)
    cache_copies = {name: cache.clone() for name, cache in caches.items()}
    inputs, _table = run.sparse_attention_inputs(model)  # the launches read the table's rows
    phases = [(phase, QSA_LAYER, 0, arg) for phase, _, arg in MIXER_PHASES[:3]]
    phases += [(phase, QSA_LAYER, 0, 0) for phase in QSA_PHASES]

    def attention_outputs() -> dict:
        return {**{name: cache.clone() for name, cache in caches.items()}, "gated": run.attention_rows(*QSA_ROWS)}

    try:
        if is_tied:  # inputs and keys on a coarse grid: many equal scores, as real BF16 / FP8 caches give
            for tensor in [*step.act.values(), *caches.values()]:
                if tensor.is_floating_point():
                    tensor.copy_((tensor.float() / TIE_STEP).round() * TIE_STEP)
        start = {name: buffer.clone() for name, buffer in step.act.items()}
        start_caches = {name: cache.clone() for name, cache in caches.items()}
        # a rerun finds the rows the run before wrote for its tokens: a step writes them before it reads them
        runs = [run.run_from(start, phases, inputs, attention_outputs) for _ in range(REPEAT_RUNS)]
    finally:  # the module's caches as the other tests expect them
        for name, cache in caches.items():
            cache.copy_(cache_copies[name])

    differing_bytes = StepRun.differing_bytes(runs)
    assert step.extension.ops().sync_errors()[0] == 0
    # the mixer's outputs, the attention's rows and output, and the cache rows it writes repeat
    for name in ("H1", "u_attn", "gated", "B_attn", *caches):
        assert differing_bytes[name] == 0, (name, differing_bytes)
    for name in ("H1", "u_attn", "gated", "B_attn"):
        assert torch.isfinite(runs[0][name]).all(), name
    assert not torch.equal(runs[0]["B_attn"], start["B_attn"])
    for name in caches:  # the step wrote its tokens' rows into each cache
        assert not torch.equal(runs[0][name], start_caches[name]), name


def test_a_gated_deltanet_step_that_completes_a_mamba_block_leaves_the_block_s_state_in_its_slot(step, synthetic):
    model = synthetic[(True, True)]
    run = StepRun(step)
    start = run.random_activations(seed=17)
    conv, ssm = model.context[model.layers[GDN_LAYER].linear_attn.prefix].kv_cache
    state_copies = (conv.clone(), ssm.clone())
    phases = [(Phase.GDN_INPROJ, GDN_LAYER, 0, Qwen4DecodeStep.ATTENTION_WHOLE)]
    # the request's block table: the block the step starts in has a slot of its own, the next one the write slot
    table = torch.full((BOUNDARY_BLOCK + 2,), STATE_WRITE, dtype=torch.int32, device=DEVICE)
    table[BOUNDARY_BLOCK] = BOUNDARY_SLOT

    def inputs(tokens: int, boundary_token: int | None) -> dict:
        fields = dict(T=tokens, flags=Qwen4Abi.FLAG_FIRST, mamba_slots=[STATE_READ, STATE_WRITE] * Q4.MAX_MAMBA_GROUPS)
        if boundary_token is not None:  # the step's token of that index is its block's last
            fields.update(
                ctx=(BOUNDARY_BLOCK + 1) * MAMBA_BLOCK_TOKENS - 1 - boundary_token,
                mamba_block_size=MAMBA_BLOCK_TOKENS,
                mamba_bt=[table.data_ptr()] * Q4.MAX_MAMBA_GROUPS,
            )

        return fields

    def slots() -> dict:
        return {"boundary": ssm[BOUNDARY_SLOT].clone(), "write": ssm[STATE_WRITE].clone()}

    # a step of states without blocks, one that ends at BOUNDARY_TOKEN, then steps whose block ends inside and past them
    cases = dict(
        unpaged=(Q4.TMAX, None),
        short=(BOUNDARY_TOKEN + 1, None),
        inside=(Q4.TMAX, BOUNDARY_TOKEN),
        past=(Q4.TMAX, Q4.TMAX),
    )
    runs = {}
    try:
        for name, (tokens, boundary_token) in cases.items():
            conv.copy_(state_copies[0])
            ssm.copy_(state_copies[1])
            runs[name] = run.run_from(start, phases, inputs(tokens, boundary_token), slots)
    finally:  # the module's states as the other tests expect them
        conv.copy_(state_copies[0])
        ssm.copy_(state_copies[1])

    assert step.extension.ops().sync_errors()[0] == 0
    # the block's last token inside the step: its state in the block's slot and in the write slot, as a step that
    # ends at that token leaves it
    assert torch.equal(runs["inside"]["boundary"], runs["short"]["write"])
    assert torch.equal(runs["inside"]["write"], runs["short"]["write"])
    assert not torch.equal(runs["short"]["write"], runs["unpaged"]["write"])
    # the block's last token past the step: the block's slot as it was, the step's last state in the write slot
    assert torch.equal(runs["past"]["boundary"], state_copies[1][BOUNDARY_SLOT])
    assert torch.equal(runs["past"]["write"], runs["unpaged"]["write"])
    # the step's output is the same wherever its state goes
    assert torch.isfinite(runs["unpaged"]["B_attn"]).all()
    assert torch.equal(runs["inside"]["B_attn"], runs["unpaged"]["B_attn"])


def test_each_attention_block_in_one_phase_writes_the_bytes_of_its_phases(step, synthetic):
    model = synthetic[(True, True)]
    run = StepRun(step)
    whole_arg = Qwen4DecodeStep.ATTENTION_WHOLE
    conv, ssm = model.context[model.layers[GDN_LAYER].linear_attn.prefix].kv_cache
    gdn_inputs = dict(
        T=Q4.TMAX, flags=Qwen4Abi.FLAG_FIRST,
        mamba_slots=[STATE_READ, STATE_WRITE] * Q4.MAX_MAMBA_GROUPS,
    )  # fmt: skip

    def states() -> dict:
        return {"conv": conv[STATE_WRITE].clone(), "ssm": ssm[STATE_WRITE].clone()}

    gdn_phases = [(phase, GDN_LAYER, 0, 0) for phase in GDN_PHASES]
    gdn_start = run.random_activations(seed=37)
    gdn_runs = [
        run.run_from(gdn_start, phases, gdn_inputs, states)
        for phases in (gdn_phases, [(Phase.GDN_INPROJ, GDN_LAYER, 0, whole_arg)])
    ]

    caches = model.qsa_caches(QSA_LAYER)
    cache_copies = {name: cache.clone() for name, cache in caches.items()}
    qsa_inputs, _table = run.sparse_attention_inputs(model)  # the launches read the table's rows
    qsa_phases = [(phase, QSA_LAYER, 0, 0) for phase in QSA_PHASES]
    qsa_start = run.random_activations(seed=41)

    def caches_after() -> dict:
        return {name: cache.clone() for name, cache in caches.items()}

    try:
        qsa_runs = []
        for phases in (qsa_phases, [(Phase.QSA_QKV, QSA_LAYER, 0, whole_arg)]):
            for name, cache in caches.items():
                cache.copy_(cache_copies[name])
            qsa_runs.append(run.run_from(qsa_start, phases, qsa_inputs, caches_after))
    finally:  # the module's caches as the other tests expect them
        for name, cache in caches.items():
            cache.copy_(cache_copies[name])

    gdn_differing_bytes, qsa_differing_bytes = StepRun.differing_bytes(gdn_runs), StepRun.differing_bytes(qsa_runs)
    assert step.extension.ops().sync_errors()[0] == 0
    assert all(count == 0 for count in gdn_differing_bytes.values()), gdn_differing_bytes
    assert all(count == 0 for count in qsa_differing_bytes.values()), qsa_differing_bytes
    # each one-phase block wrote its output, in numbers: equal bytes of NaN would compare nothing
    for runs, start in ((gdn_runs, gdn_start), (qsa_runs, qsa_start)):
        assert torch.isfinite(runs[1]["B_attn"]).all() and not torch.equal(runs[1]["B_attn"], start["B_attn"])


def test_a_sparse_attention_step_reads_no_cache_row_past_its_tokens(step, synthetic):
    model = synthetic[(True, True)]
    run = StepRun(step)
    start = run.random_activations(seed=19)
    caches = model.qsa_caches(QSA_LAYER)
    kv, comp = caches["kv"], caches["comp"]
    inputs, table = run.sparse_attention_inputs(model)
    length = inputs["L"]
    last_block, later_blocks = length // model.BLOCK_SIZE, table[length // model.BLOCK_SIZE + 1 :].long()
    rows_per_block = model.BLOCK_SIZE // Q4.QSA_CR
    phases = [(phase, QSA_LAYER, 0, 0) for phase in QSA_PHASES]
    cache_copies = {name: cache.clone() for name, cache in caches.items()}
    kv_bytes, comp_bytes = kv.view(torch.uint8), comp.view(torch.uint8)  # one byte fill for BF16 and FP8 alike

    runs = []
    try:
        for fill in STALE_FILLS:  # the rows past the step's last token, and blocks past its last: never its keys
            kv.copy_(cache_copies["kv"])
            comp.copy_(cache_copies["comp"])
            kv_bytes[table[last_block], :, length % model.BLOCK_SIZE :] = fill
            kv_bytes[later_blocks] = fill
            comp_bytes[table[length // Q4.QSA_CR // rows_per_block], length // Q4.QSA_CR % rows_per_block :] = fill
            comp_bytes[later_blocks] = fill
            runs.append(run.run_from(start, phases, inputs))
        kv.copy_(cache_copies["kv"])
        kv_bytes[table[0]] = CONTEXT_FILL  # the request's first block: rows of the context every token attends over
        context_run = run.run_from(start, phases, inputs)
    finally:  # the module's caches as the other tests expect them
        for name, cache in caches.items():
            cache.copy_(cache_copies[name])

    differing_bytes = StepRun.differing_bytes(runs)
    assert step.extension.ops().sync_errors()[0] == 0
    assert all(count == 0 for count in differing_bytes.values()), differing_bytes
    # the comparison is of numbers that follow the cache: another context changes them
    assert torch.isfinite(runs[0]["B_attn"]).all() and not torch.equal(runs[0]["B_attn"], start["B_attn"])
    assert not torch.equal(context_run["B_attn"], runs[0]["B_attn"])


def test_a_failed_launch_raises_at_the_next_check(step):
    program = step.program([(UNUSED_PHASE, 0, 0, 0)])
    step.check(is_blocking=True)

    StepRun(step).launch_record(program, step.write_record(dict(T=1)))
    step.copy_health()

    with pytest.raises(RuntimeError, match=f"grid barrier error {ERR_UNKNOWN_PHASE | UNUSED_PHASE:#x}"):
        step.check(is_blocking=True)
    assert step.extension.ops().sync_errors()[0] == ERR_UNKNOWN_PHASE | UNUSED_PHASE
    step.checked_launch_count = step.launch_count  # the failure is reported: the next tests start clean


def test_a_failed_launch_s_output_raises_before_its_tokens_leave(step):
    program = step.program([(UNUSED_PHASE, 0, 0, 0)])
    step.check(is_blocking=True)
    record = step.write_record(dict(T=1))
    torch.cuda._sleep(LAUNCH_DELAY_CYCLES)  # the launch is still queued when get_output starts

    StepRun(step).launch_record(program, record)
    step.copy_health()
    output = Qwen4LaunchedOutput(ModelRunnerOutput(req_ids=["r"]), Qwen4SpecSampler.output(step, 0, 1), step, 0)

    with pytest.raises(RuntimeError, match=f"grid barrier error {ERR_UNKNOWN_PHASE | UNUSED_PHASE:#x}"):
        output.get_output()
    assert output.is_copied  # no later launch: get_output copied the slot itself
    assert step.extension.ops().sync_errors()[0] == ERR_UNKNOWN_PHASE | UNUSED_PHASE
    step.checked_launch_count = step.launch_count  # the failure is reported: the next tests start clean


def test_a_decoder_bound_without_a_draft_has_every_program_but_the_fused_draft_s(step):
    assert set(step.programs) == {
        (has_book, has_sampler, has_draft)
        for has_book, has_sampler, has_draft in Qwen4DecodeStep.PROGRAMS
        if not has_draft
    }


def test_unpacked_layers_each_run_on_their_own_experts_eager_and_captured(monkeypatch, unpacked_layers):
    layers, converted_weights = unpacked_layers
    pointers = [layer.w13_weight.data_ptr() for layer, _ in layers]

    for (layer, method), weights in [*zip(layers, converted_weights), *zip(layers, converted_weights)]:
        Qwen4ExpertPack.stage(layer)
        torch.cuda.current_stream().synchronize()
        assert all(torch.equal(getattr(layer, name), weights[name]) for name in EXPERT_TENSORS)
        assert torch.equal(method.scale_bytes, weights["w13_weight_scale"][1:])
        Qwen4ExpertPack.join(layer)
    torch.cuda.synchronize()
    assert pointers[0] == pointers[2] != pointers[1]
    with pytest.raises(RuntimeError, match="not unpacked"):
        Qwen4ExpertPack.stage(torch.nn.Module())

    sums = torch.zeros(len(layers), dtype=torch.int64, device=DEVICE)
    graph = torch.cuda.CUDAGraph()
    monkeypatch.setattr(Qwen4ExpertPack, "copy_stream", torch.cuda.Stream())
    with torch.cuda.graph(graph):
        for index, (layer, _) in enumerate(layers):
            Qwen4ExpertPack.stage(layer)
            sums[index] = layer.w13_weight.long().sum() + layer.w2_weight.long().sum()
            Qwen4ExpertPack.join(layer)
    for staging in Qwen4ExpertPack.staging.values():
        staging.zero_()
    graph.replay()
    torch.cuda.synchronize()

    expected = [
        int(weights["w13_weight"].long().sum() + weights["w2_weight"].long().sum()) for weights in converted_weights
    ]
    assert sums.tolist() == expected
    assert not Qwen4ExpertPack.pending_prefetches


def test_unpacked_layers_out_of_load_order_each_run_on_their_own_experts(unpacked_layers):
    layers, converted_weights = unpacked_layers

    for index in UNPACK_ORDER:
        (layer, _), weights = layers[index], converted_weights[index]
        Qwen4ExpertPack.stage(layer)
        torch.cuda.current_stream().synchronize()
        assert all(torch.equal(getattr(layer, name), weights[name]) for name in EXPERT_TENSORS)
        Qwen4ExpertPack.join(layer)
    torch.cuda.synchronize()


def test_unpacking_the_arena_rebuilds_vllm_s_reordered_expert_rows(extension):
    generator = torch.Generator(device=DEVICE).manual_seed(UNPACK_SEED)
    shapes = dict(
        w13_weight=(UNPACK_EXPERTS, Q4.W13_ROWS, Q4.HID // 2),
        w2_weight=(UNPACK_EXPERTS, Q4.HID, Q4.MOE_INTER // 2),
        w13_weight_scale=(UNPACK_EXPERTS, Q4.W13_ROWS, Q4.HID // Q4.NVFP4_BLOCK),
        w2_weight_scale=(UNPACK_EXPERTS, Q4.HID, Q4.MOE_INTER // Q4.NVFP4_BLOCK),
    )
    checkpoint = {
        name: torch.randint(0, 256, shape, dtype=torch.uint8, generator=generator, device=DEVICE)
        for name, shape in shapes.items()
    }
    ones = torch.ones(Q4.NEXP, device=DEVICE)
    layer = types.SimpleNamespace(**checkpoint, w13_weight_scale_2=ones, w2_weight_scale_2=ones)
    packed_experts, _ = Qwen4ExpertPack.pack(layer)
    order = torch.Generator().manual_seed(UNPACK_ORDER_SEED)
    w13 = torch.cat([layer.w13_weight[:, Q4.MOE_INTER :], layer.w13_weight[:, : Q4.MOE_INTER]], dim=1)  # [w3, w1]
    converted_tensors = (
        w13[:, torch.randperm(Q4.W13_ROWS, generator=order)],
        layer.w2_weight[:, torch.randperm(Q4.HID, generator=order)],
    )
    ops = extension.ops()

    def unpack(permutations: list[list[int]]) -> list[torch.Tensor]:
        outputs = []
        for (_, chunk), offsets, permutation, reference in zip(
            Qwen4ExpertPack.UNPACKED_TENSORS, Qwen4ExpertPack.arena_offsets(), permutations, converted_tensors
        ):
            table = offsets[permutation].reshape(-1).to(torch.int32).cuda()
            outputs.append(torch.empty_like(reference))
            ops.unpack_chunks(packed_experts, table, chunk, outputs[-1])

        return outputs

    permutations = [
        Qwen4ExpertPack.row_permutation(checkpoint_rows[0], converted_rows[0])
        for checkpoint_rows, converted_rows in zip((layer.w13_weight, layer.w2_weight), converted_tensors)
    ]

    assert all(torch.equal(output, reference) for output, reference in zip(unpack(permutations), converted_tensors))
    swapped_rows = [permutations[0][1::-1] + permutations[0][2:], permutations[1]]  # two rows exchanged
    assert not torch.equal(unpack(swapped_rows)[0], converted_tensors[0])
    with pytest.raises(RuntimeError, match="not a row permutation"):
        Qwen4ExpertPack.row_permutation(layer.w13_weight[0], torch.zeros_like(layer.w13_weight[0]))
