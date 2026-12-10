from __future__ import annotations

import struct
import threading
from dataclasses import dataclass
from enum import IntEnum
from typing import TYPE_CHECKING, Any

import torch

from pear.models.qwen4_moe.deploy.common.extension import Qwen4MegakernelExtension
from pear.models.qwen4_moe.deploy.common.quant import Nvfp4Quantizer, Nvfp4Weight
from pear.utils.logging_utils import get_logger

if TYPE_CHECKING:  # annotations only
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

logger = get_logger(__name__, default_level="INFO")


class Q4:
    """The megakernel's dimensions and limits (csrc/dims.cuh, csrc/runtime.cuh), which the step's tables bind against."""

    NLAYER = 40
    HID = 2048
    NHC = 4
    HS = NHC * HID  # the residual streams of a token
    HC_LOW = 256
    HC_DI_ROWS = 272  # a mixer's down | inject rows as vLLM pads them
    INJECT_COLS = 8  # a token's injection logits of a mixer (Act.J_attn, Act.J_moe)
    VOCAB = 248320
    TMAX = 8  # a verify step's rows: the token and 7 drafts
    GDN_QKVZ = 12288
    GDN_BA = 64
    GDN_QKV = 8192  # the conv's channels
    GDN_V_HEADS = 32
    GDN_HD = 128
    GDN_CONV = 4  # the conv kernel's taps
    GDN_OUT_K = 4096
    GDN_LAYER_TYPE = "linear_attention"
    QSA_PERIOD = 4  # every fourth layer is a QSA layer, the others Gated DeltaNet
    QSA_QKV_ROWS = 9856
    QSA_KVH = 2
    QSA_HD = 256
    QSA_ID = 128
    QSA_OIN = 4096
    QSA_CR = 4  # tokens per compressed key
    QSA_KV_ROW = 2 * QSA_HD  # a main KV cache row: k 256 | v 256
    RING_WIDTH = 140  # a raw ring slot: 128 key values, then 3 int64 M-RoPE positions as bf16 words
    ROPE_DIM = 64
    MROPE_SECTION = (11, 11, 10)
    NEXP = 256
    MOE_INTER = 512
    W13_ROWS = 2 * MOE_INTER
    NVFP4_BLOCK = 16  # values per NVFP4 block scale
    SM103_EXPERT_BYTES = 1769472  # an expert's packed tiles (dims.cuh SM103_EXPERT_BYTES)
    SM103_SCALES2 = 4  # gate, up, down, pad global scales per expert
    PLE_LAYER = 1
    PLE_KV_ROWS = HS + HID
    PLE_TAB_COLS = 128
    PLE_HEADS = 16
    NGRAM_MULTIPLIERS = 3
    AUX_LAYERS = (20, 24, 28, 32, 36)  # the DFlash2 taps: u_attn of these 0-based layers (dims.cuh aux_slot)
    DF_NL = 5
    DF_INTER = 6144
    DF_HD = 128
    DF_NKVH = 2
    DF_QKV_ROWS = 2560  # 16 query heads, then 2 key and 2 value heads of 128
    DF_KV_ROW = 2 * DF_HD  # a draft cache row: k 128 | v 128 of one (token, KV head)
    DF_KP_ROWS = 512  # a grouped convolution's kernel projection: 2 sides x 2 taps x 128 groups
    DF_CONV_TAPS = 2
    DF_RANK = 256  # the candidate selector's codebook rank
    DF_TOPK = 16  # the candidates per drafted position
    DF_NSTEP = 7  # the drafted positions
    DF_WINDOW = 2048  # the draft layers' sliding window (dims.cuh DF_WIN_LEFT + 1)
    DF_MASK_TOKEN = 248077  # the token id of the query block's masked rows (dims.cuh DF_MASK_TOKEN)
    MAX_KV_GROUPS = 8
    MAX_MAMBA_GROUPS = 8
    MAX_POSITIONS = 1 << 20  # qsa.cuh MAX_POSITIONS: the QSA score scratch's ceiling
    RING = 4  # the spec sampler's output slots in flight

    @classmethod
    def is_qsa(cls, layer: int) -> bool:
        """Whether a 0-based layer is a QSA layer, else Gated DeltaNet."""
        return layer % cls.QSA_PERIOD == cls.QSA_PERIOD - 1


class Phase(IntEnum):
    """The megakernel's phase ids (csrc/runtime.cuh PhaseId, megakernel_body.cuh PH_PROBE)."""

    NOP = 0
    PROBE = 1
    PREV = 2
    BOOK = 3
    HC_ATTN_P1 = 16
    HC_ATTN_P2 = 17
    HC_MLP_P1 = 18
    HC_MLP_P2 = 19
    HC_FINAL_P1 = 20
    HC_FINAL_P2 = 21
    PLE_KV = 22
    PLE_GATE = 23
    PLE_CONV = 24
    GDN_INPROJ = 48
    GDN_CORE = 49
    GDN_OUTPROJ = 50
    MOE_ROUTER = 80
    MOE_EXPERTS = 81
    MOE_ROUND = 82
    QSA_QKV = 112
    QSA_SCORE = 114
    QSA_SELECT = 115
    QSA_O = 118
    QSA_ATTEND = 119
    LM_HEAD = 144
    SS_SCAN = 145
    SS_VERIFY = 146
    DF_FC = 150
    DF_CTXN = 151
    DF_CTXKV = 152
    DF_CTXPOST = 153
    DF_ROWOP_A = 154
    DF_KP_A = 155
    DF_QKV = 156
    DF_ATTEND = 157
    DF_MERGE = 158
    DF_O = 159
    DF_ROWOP_M = 160
    DF_KP_M = 161
    DF_GATE_UP = 162
    DF_DOWN = 163
    DF_FINAL = 164
    DF_LMHEAD = 165
    DF_HSEL = 166
    DF_TOPK = 167
    DF_WALK = 168


class CStruct:
    """A C struct of the megakernel's ABI: its fields at their natural alignment, packed into bytes by name."""

    FORMATS = {"ptr": "Q", "i64": "q", "i32": "i", "u32": "I", "f32": "f", "u16": "H"}

    def __init__(self, name: str, fields: list[tuple[str, str | CStruct, int]], align: int = 1) -> None:
        self.name = name
        self.fields: dict[str, tuple[int, str | CStruct, int]] = {}
        offset = 0
        for field_name, kind, count in fields:
            size = kind.size if isinstance(kind, CStruct) else struct.calcsize(self.FORMATS[kind])
            field_align = kind.align if isinstance(kind, CStruct) else size
            offset = -(-offset // field_align) * field_align
            self.fields[field_name] = (offset, kind, count)
            offset += size * count
            align = max(align, field_align)
        self.align = align
        self.size = -(-offset // align) * align

    def pack_into(self, buffer: bytearray, base: int, values: dict[str, Any]) -> None:
        """Write the named fields' values (a dict for a struct field, a list for an array) at buffer[base:]."""
        for name, value in values.items():
            offset, kind, count = self.fields[name]
            items = value if count > 1 else [value]
            assert len(items) == count, (self.name, name, len(items), count)
            for index, item in enumerate(items):
                if isinstance(kind, CStruct):
                    kind.pack_into(buffer, base + offset + index * kind.size, item)
                else:
                    item_bytes = struct.calcsize(self.FORMATS[kind])
                    struct.pack_into("<" + self.FORMATS[kind], buffer, base + offset + index * item_bytes, item)

    def layout(self) -> dict[str, int]:
        """{name: size, name.field: offset} as the megakernel's abi_layout op reports them."""
        return {self.name: self.size, **{f"{self.name}.{name}": spec[0] for name, spec in self.fields.items()}}


class Qwen4Abi:
    """The megakernel's ABI structs (csrc/runtime.cuh), whose layout a loaded build's compiler confirms."""

    HcW = CStruct("HcW", [("hc_norm", "ptr", 1), ("down_inject", "ptr", 1), ("up", "ptr", 1), ("has_inject", "i32", 1),
                          ("pad", "i32", 1)])  # fmt: skip
    GdnW = CStruct("GdnW", [
        ("in_proj_qkvz", "ptr", 1), ("in_proj_ba", "ptr", 1), ("conv1d", "ptr", 1), ("A_log", "ptr", 1),
        ("dt_bias", "ptr", 1), ("norm", "ptr", 1), ("out_proj", "ptr", 1), ("ssm_run", "ptr", 1),
        ("conv_state_base", "ptr", 1), ("ssm_state_base", "ptr", 1), ("conv_slot_stride", "i64", 1),
        ("ssm_slot_stride", "i64", 1), ("conv_state_len", "i32", 1), ("mamba_group", "i32", 1),
    ])  # fmt: skip
    QsaW = CStruct("QsaW", [
        ("qkv", "ptr", 1), ("q_norm", "ptr", 1), ("k_norm", "ptr", 1), ("idx_q_norm", "ptr", 1),
        ("idx_k_norm", "ptr", 1), ("o_proj", "ptr", 1), ("kv_base", "ptr", 1), ("kv_stride_blk", "i64", 1),
        ("kv_stride_tok", "i64", 1), ("kv_stride_head", "i64", 1), ("comp_base", "ptr", 1),
        ("comp_stride_blk", "i64", 1), ("comp_stride_row", "i64", 1), ("ring_base", "ptr", 1),
        ("ring_stride_blk", "i64", 1), ("ring_stride_slot", "i64", 1), ("block_size", "i32", 1),
        ("ring_cap", "i32", 1), ("kv_group", "i32", 1), ("comp_group", "i32", 1), ("ring_group", "i32", 1),
        ("pad", "i32", 1),
    ])  # fmt: skip
    MoeW = CStruct("MoeW", [
        ("router", "ptr", 1), ("sg", "ptr", 1), ("se_gate_up", "ptr", 1), ("se_down", "ptr", 1),
        ("w13_weight", "ptr", 1), ("w13_scale", "ptr", 1), ("w2_weight", "ptr", 1), ("w2_scale", "ptr", 1),
        ("w13_scale_2", "ptr", 1), ("w2_scale_2", "ptr", 1), ("a13_scale", "ptr", 1), ("a2_scale", "ptr", 1),
        ("w13_up_first", "i32", 1), ("pad0", "i32", 1), ("packed_experts", "ptr", 1), ("scales2_sm103", "ptr", 1),
    ])  # fmt: skip
    LayerTable = CStruct("LayerTable", [
        ("kind", "i32", 1), ("pad", "i32", 1), ("attn_hc", HcW, 1), ("mlp_hc", HcW, 1), ("gdn", GdnW, 1),
        ("qsa", QsaW, 1), ("moe", MoeW, 1),
    ])  # fmt: skip
    GlobalW = CStruct("GlobalW", [
        ("embed_tokens", "ptr", 1), ("lm_head", "ptr", 1), ("final_mixer", HcW, 1), ("rope_cos_sin", "ptr", 1),
        ("ple_kv", "ptr", 1), ("ple_norm_key", "ptr", 1), ("ple_norm_query", "ptr", 1), ("ple_norm_conv", "ptr", 1),
        ("ple_conv1d", "ptr", 1), ("ple_conv_state_base", "ptr", 1), ("ple_conv_slot_stride", "i64", 1),
        ("ple_conv_rows", "i32", 1), ("ple_mamba_group", "i32", 1), ("ngram_table", "ptr", 1),
        ("ngram_consts", "ptr", 1), ("ngram_weight_scale", "f32", 1), ("pad_f", "f32", 1),
    ])  # fmt: skip
    Nvfp4Mat = CStruct("Nvfp4Mat", [("codes", "ptr", 1), ("scales", "ptr", 1), ("bf16_w", "ptr", 1), ("alpha", "f32", 1),
                                    ("inv_in_scale", "f32", 1)])  # fmt: skip
    DraftLayerW = CStruct("DraftLayerW", [
        ("in_norm", "ptr", 1), ("post_norm", "ptr", 1), ("q_norm", "ptr", 1), ("k_norm", "ptr", 1),
        ("base_a", "ptr", 1), ("base_m", "ptr", 1), ("kp_a", "ptr", 1), ("kp_m", "ptr", 1), ("qkv", Nvfp4Mat, 1),
        ("o_proj", Nvfp4Mat, 1), ("gate_up", Nvfp4Mat, 1), ("down", Nvfp4Mat, 1), ("cache_base", "ptr", 1),
        ("cache_stride_blk", "i64", 1), ("cache_stride_tok", "i64", 1), ("cache_stride_head", "i64", 1),
        ("cache_is_fp8", "i32", 1), ("pad", "i32", 1),
    ])  # fmt: skip
    DraftTable = CStruct("DraftTable", [
        ("layers", DraftLayerW, Q4.DF_NL), ("fc", Nvfp4Mat, 1), ("ctx_kv", Nvfp4Mat, 1), ("draft_lm_head", Nvfp4Mat, 1),
        ("hsel_w", "ptr", 1), ("hidden_norm", "ptr", 1), ("final_norm", "ptr", 1), ("pred_cb", "ptr", 1),
        ("succ_cb", "ptr", 1), ("cos_sin", "ptr", 1), ("block_size", "i32", 1), ("kv_group", "i32", 1),
    ])  # fmt: skip
    Act = CStruct("Act", [
        ("H", "ptr", 2), ("B_attn", "ptr", 1), ("B_moe", "ptr", 1), ("J_attn", "ptr", 1), ("J_moe", "ptr", 1),
        ("u_attn", "ptr", 1), ("u_moe", "ptr", 1), ("y", "ptr", 1), ("logits", "ptr", 1), ("aux", "ptr", 1),
    ])  # fmt: skip
    BookTable = CStruct("BookTable", [
        ("vllm_input_ids", "ptr", 1), ("vllm_positions", "ptr", 1), ("vllm_seq_lens", "ptr", 1),
        ("vllm_is_padding", "ptr", 1), ("last_sampled", "ptr", 1), ("draft_tokens_state", "ptr", 1),
        ("num_computed", "ptr", 1), ("all_token_ids", "ptr", 1), ("all_tok_stride", "i64", 1),
        ("ngram_context_buf", "ptr", 1), ("ring_sampled", "ptr", 1), ("ring_num_sampled", "ptr", 1),
        ("ring_num_rejected", "ptr", 1),
        ("host_sampled", "ptr", 1), ("host_num_sampled", "ptr", 1), ("host_flags", "ptr", 1),
    ])  # fmt: skip
    StepIn = CStruct("StepIn", [
        ("T", "i32", 1), ("L", "i32", 1), ("ctx", "i32", 1), ("mamba_block_size", "i32", 1), ("bank", "i32", 1),
        ("flags", "i32", 1), ("req_idx", "i32", 1), ("mrope_delta", "i32", 1), ("ids", "i32", Q4.TMAX),
        ("positions", "i64", 3 * Q4.TMAX), ("ngram_ctx", "i32", 4), ("block_tables", "ptr", Q4.MAX_KV_GROUPS),
        ("mamba_slots", "i32", 2 * Q4.MAX_MAMBA_GROUPS), ("mamba_bt", "ptr", Q4.MAX_MAMBA_GROUPS),
        ("committed_ptr", "ptr", 1), ("gdn_committed_ptr", "ptr", 1), ("draft_logits_req", "ptr", 1),
        ("cached_cand_req", "ptr", 1), ("realized_scores_req", "ptr", 1), ("draft_tokens_out", "ptr", 1),
        ("seed_ptr", "ptr", 1), ("temperature", "f32", 1), ("top_p", "f32", 1), ("top_k", "i32", 1),
        ("use_block_verif", "i32", 1), ("ring_slot", "i32", 1), ("book_on", "i32", 1), ("prev_pack", "u32", 1),
        ("prev_seq", "i32", 1),
    ], align=16)  # fmt: skip
    PhaseDesc = CStruct("PhaseDesc", [("id", "u16", 1), ("layer", "u16", 1), ("flags", "u16", 1), ("arg", "u16", 1)])
    StepArgs = CStruct("StepArgs", [
        ("in", "ptr", 1), ("nphase", "i32", 1), ("pad0", "i32", 1), ("phases", "ptr", 1), ("layers", "ptr", 1),
        ("g", GlobalW, 1), ("draft", DraftTable, 1), ("book", BookTable, 1), ("act", Act, 1),
        ("scratch", "ptr", 6),
    ])  # fmt: skip
    STRUCTS = (HcW, GdnW, QsaW, MoeW, LayerTable, GlobalW, Nvfp4Mat, DraftLayerW, DraftTable, Act, BookTable, StepIn,
               PhaseDesc, StepArgs)  # fmt: skip
    # StepIn.flags bits (runtime.cuh): the request's first launch step, the spec sampler, the fused draft
    FLAG_FIRST, FLAG_SAMPLE, FLAG_DRAFT = 1, 2, 4
    # StepIn.prev_pack (runtime.cuh): a previous step's ring slot is there to copy to the host, then the slot's shift
    PREV_OUT = 1
    PREV_SLOT_SHIFT = 1
    PF_NOSYNC = 1  # PhaseDesc.flags (runtime.cuh): no grid hand-off after the phase

    @classmethod
    def check(cls, layout_text: str) -> None:
        """Raise unless every size and offset the compiler reports (abi_layout) is the packer's."""
        compiled_layout = dict(item.split("=") for item in layout_text.split(";") if item)
        packed_layout = {key: value for abi_struct in cls.STRUCTS for key, value in abi_struct.layout().items()}
        mismatches = {
            key: (int(value), packed_layout.get(key))
            for key, value in compiled_layout.items()
            if packed_layout.get(key) != int(value)
        }
        if mismatches:
            raise RuntimeError(f"the megakernel's ABI differs from step.py's packing (compiled, packed): {mismatches}")


@dataclass
class KvGroups:
    """vLLM's KV cache groups the step reads: the attention-like layers' as StepIn.block_tables slots, the Mamba-like
    layers' as StepIn.mamba_slots slots."""

    group_of: dict[str, int]  # layer name -> vLLM's KV cache group
    attention: list[int]  # the group of each StepIn.block_tables slot
    mamba: list[int]  # the group of each StepIn.mamba_slots slot

    @classmethod
    def of(cls, group_of: dict[str, int], decoder: torch.nn.Module, draft_names: list[str]) -> KvGroups:
        """The slots of the groups of the decoder's caches, in layer order, then of a draft's cache layers."""
        attention_names, mamba_names = [], []
        for index, layer in enumerate(decoder.layers):
            if Q4.is_qsa(index):
                indexer = layer.self_attn.indexer
                attention_names += [
                    layer.self_attn.layer_name,
                    indexer.compressed_key_cache.prefix,
                    indexer.raw_key_cache.prefix,
                ]
            else:
                mamba_names.append(layer.linear_attn.prefix)
        mamba_names.append(decoder.layers[Q4.PLE_LAYER].ple.prefix)
        attention_names += draft_names

        attention = list(dict.fromkeys(group_of[name] for name in attention_names))
        mamba = list(dict.fromkeys(group_of[name] for name in mamba_names))
        assert len(attention) <= Q4.MAX_KV_GROUPS and len(mamba) <= Q4.MAX_MAMBA_GROUPS, (
            f"the step's ABI holds {Q4.MAX_KV_GROUPS} attention and {Q4.MAX_MAMBA_GROUPS} Mamba groups, vLLM's config "
            f"has {len(attention)} and {len(mamba)}"
        )

        return cls(group_of=group_of, attention=attention, mamba=mamba)

    def attention_slot(self, layer_name: str) -> int:
        """The StepIn.block_tables slot of an attention-like layer's group."""
        return self.attention.index(self.group_of[layer_name])

    def mamba_slot(self, layer_name: str) -> int:
        """The StepIn.mamba_slots slot of a Mamba-like layer's group."""
        return self.mamba.index(self.group_of[layer_name])


@dataclass
class Qwen4ModelView:
    """What the step reads of vLLM's model and caches: the ABI tables' fields, the tensors behind their addresses."""

    layers: list[dict[str, Any]]  # LayerTable fields per layer (but GdnW.ssm_run, the step's own)
    global_table: dict[str, Any]  # GlobalW fields
    groups: KvGroups
    kept_tensors: list[torch.Tensor]  # the tensors whose addresses the tables hold
    caches: dict[str, torch.Tensor]  # per layer name, vLLM's live cache tensors
    draft: dict[str, Any] | None = None  # DraftTable fields, None: a decoder bound without its runner's draft
    book: dict[str, Any] | None = None  # BookTable fields of vLLM's runner, None: a decoder bound without its runner
    mamba_block_size: int = 0  # the tokens of a Mamba state block, 0: a decoder bound without its runner's paging

    @classmethod
    def from_runner(cls, runner: GPUModelRunner, extension: type[Qwen4MegakernelExtension]) -> Qwen4ModelView:
        """vLLM's V2 model runner's model, caches, request states and DFlash2 draft, bound in place."""
        model = runner.get_model()
        decoder = model.language_model.model
        assert runner.cache_config.enable_prefix_caching, (
            "the aligned Mamba state slots of prefix caching: one per Mamba block"
        )
        if runner.max_model_len + Q4.TMAX > Q4.MAX_POSITIONS:
            raise RuntimeError(
                f"the QSA scratch holds at most {Q4.MAX_POSITIONS - Q4.TMAX} tokens, not {runner.max_model_len}"
            )
        target_cos_sin = decoder.layers[Q4.QSA_PERIOD - 1].self_attn.rotary_emb.cos_sin_cache
        if target_cos_sin.shape[0] < runner.max_model_len + Q4.TMAX:
            raise RuntimeError(f"the target's rotary table: {tuple(target_cos_sin.shape)} {target_cos_sin.dtype}")

        context = runner.compilation_config.static_forward_context
        group_of = {
            name: index
            for index, group in enumerate(runner.kv_cache_config.kv_cache_groups)
            for name in group.layer_names
        }
        groups = KvGroups.of(group_of, decoder, runner.speculator.model.get_draft_kv_cache_layer_names())
        block_sizes = {runner.kv_cache_config.kv_cache_groups[group].block_size for group in groups.mamba}
        if len(block_sizes) != 1:
            raise RuntimeError(
                f"the step hands a Mamba state back at one block size, vLLM's Mamba groups page at {sorted(block_sizes)}"
            )

        view = cls.bind(decoder, model.language_model.lm_head, context, groups, extension)
        (view.mamba_block_size,) = block_sizes
        view.book = Qwen4BookBinding.of(runner)
        binder = Qwen4DraftBinder(context, groups, extension, view.kept_tensors, view.caches)
        view.draft = binder.draft(runner, decoder.embed_tokens.weight)

        return view

    @classmethod
    def bind(
        cls,
        decoder: torch.nn.Module,
        lm_head: torch.nn.Module,
        context: dict[str, Any],
        groups: KvGroups,
        extension: type[Qwen4MegakernelExtension],
    ) -> Qwen4ModelView:
        """The tables of vLLM's decoder (Qwen4ExpModel), LM head and static forward context, cache tensors at their
        runtime strides."""
        assert len(decoder.layers) == Q4.NLAYER, len(decoder.layers)
        kept_tensors: list[torch.Tensor] = []
        caches: dict[str, torch.Tensor] = {}
        binder = Qwen4LayerBinder(context, groups, extension, kept_tensors, caches)
        layers = [binder.layer(index, layer) for index, layer in enumerate(decoder.layers)]
        global_table = binder.globals(decoder, lm_head)

        return cls(layers=layers, global_table=global_table, groups=groups, kept_tensors=kept_tensors, caches=caches)


class Qwen4LayerBinder:
    """Reads one vLLM Qwen4Exp layer at a time into the ABI's table fields, keeping the tensors it addresses."""

    LAYER_GDN, LAYER_QSA = 0, 1  # LayerTable.kind
    # vLLM's NVFP4 MoE backends whose expert tensors the SM120 / SM121 experts read in place: whether their w13 rows
    # are [up | gate] (FlashInfer reorders them), both with swizzled block scales
    IN_PLACE_BACKENDS = {"FLASHINFER_CUTLASS": 1, "VLLM_CUTLASS": 0}
    # what a generation's experts leave on vLLM's RoutedExperts module at load, by attribute: SM103's (arena, global
    # scales) (blackwell/nvfp4/experts.py Qwen4ExpertPack), and SM120 / SM121's (w13, w2) global weight scales of the
    # checkpoint (rtx_blackwell/nvfp4/experts.py Qwen4ExpertScales)
    PACKED_ATTRIBUTE, SCALES_ATTRIBUTE = "pear_q4_packed", "pear_q4_scales_2"
    # the family's deploy kernels that serve on vLLM's own kernels, by class path: what a refusal points to
    VLLM_KERNELS = "pear.models.qwen4_moe.deploy.vllm_kernels.Qwen4MoeVllmKernels"

    def __init__(
        self,
        context: dict[str, Any],
        groups: KvGroups,
        extension: type[Qwen4MegakernelExtension],
        kept_tensors: list[torch.Tensor],
        caches: dict[str, torch.Tensor],
    ) -> None:
        self.context, self.groups, self.extension = context, groups, extension
        self.kept_tensors, self.caches = kept_tensors, caches

    def layer(self, index: int, layer: torch.nn.Module) -> dict[str, Any]:
        """A LayerTable's fields."""
        is_qsa = Q4.is_qsa(index)
        assert (layer.layer_type != Q4.GDN_LAYER_TYPE) == is_qsa, (index, layer.layer_type)
        table = dict(
            kind=self.LAYER_QSA if is_qsa else self.LAYER_GDN,
            attn_hc=self.mixer(layer.attn_hyper_connection, has_inject=True),
            mlp_hc=self.mixer(layer.mlp_hyper_connection, has_inject=True),
            moe=self.moe(layer.mlp),
        )
        if is_qsa:
            table["qsa"] = self.qsa(layer.self_attn)
        else:
            table["gdn"] = self.gdn(layer.linear_attn)

        return table

    def mixer(self, hyper_connection: torch.nn.Module, has_inject: bool) -> dict[str, Any]:
        """An HcW: a layer's attention / MLP mixer (down | inject rows), or the final mixer (down rows only)."""
        down = (
            hyper_connection.input_mix_weight_down_block_inject.weight
            if has_inject
            else hyper_connection.input_mix_weight_down.weight
        )
        assert down.shape == ((Q4.HC_DI_ROWS if has_inject else Q4.HC_LOW), Q4.HS), tuple(down.shape)

        return dict(
            hc_norm=self.address(hyper_connection.hc_norm.weight, (Q4.HS,), torch.bfloat16),
            down_inject=self.address(down, tuple(down.shape), torch.bfloat16),
            up=self.address(hyper_connection.input_mix_weight_up.weight, (Q4.HS, Q4.HC_LOW), torch.bfloat16),
            has_inject=int(has_inject),
        )

    def gdn(self, gdn: torch.nn.Module) -> dict[str, Any]:
        """A GdnW over vLLM's Gated DeltaNet layer and its (conv_state, ssm_state) in their SD layout."""
        conv_state, ssm_state = self.context[gdn.prefix].kv_cache[:2]
        self.caches[gdn.prefix] = conv_state
        self.caches[f"{gdn.prefix}.ssm"] = ssm_state
        assert conv_state.dtype == torch.bfloat16 and conv_state.shape[2] == Q4.GDN_QKV and conv_state.stride(2) == 1, (
            "conv_state [slots][state_len][8192] bf16 (SD layout)",
            tuple(conv_state.shape),
            conv_state.stride(),
        )
        assert conv_state.stride(1) == Q4.GDN_QKV, conv_state.stride()
        assert ssm_state.dtype == torch.float32 and ssm_state.shape[1:] == (Q4.GDN_V_HEADS, Q4.GDN_HD, Q4.GDN_HD)
        assert ssm_state[0].is_contiguous(), ssm_state.stride()
        self.kept_tensors += [conv_state, ssm_state]

        return dict(
            in_proj_qkvz=self.address(gdn.in_proj_qkvz.weight, (Q4.GDN_QKVZ, Q4.HID), torch.bfloat16),
            in_proj_ba=self.address(gdn.in_proj_ba.weight, (Q4.GDN_BA, Q4.HID), torch.bfloat16),
            conv1d=self.address(gdn.conv1d.weight.view(Q4.GDN_QKV, Q4.GDN_CONV), None, torch.bfloat16),
            A_log=self.address(gdn.A_log, (Q4.GDN_V_HEADS,), torch.float32),
            dt_bias=self.address(gdn.dt_bias, (Q4.GDN_V_HEADS,), torch.bfloat16),
            norm=self.address(gdn.norm.weight, (Q4.GDN_HD,), torch.bfloat16),
            out_proj=self.address(gdn.out_proj.weight, (Q4.HID, Q4.GDN_OUT_K), torch.bfloat16),
            conv_state_base=conv_state.data_ptr(),
            ssm_state_base=ssm_state.data_ptr(),
            conv_slot_stride=conv_state.stride(0),
            ssm_slot_stride=ssm_state.stride(0),
            conv_state_len=conv_state.shape[1],
            mamba_group=self.groups.mamba_slot(gdn.prefix),
        )

    def qsa(self, attention: torch.nn.Module) -> dict[str, Any]:
        """A QsaW over vLLM's QSA layer and its main KV, compressed key and raw ring caches, at their runtime strides
        (a BLNHC or a BLHNC main cache alike)."""
        indexer = attention.indexer
        comp_name, ring_name = indexer.compressed_key_cache.prefix, indexer.raw_key_cache.prefix
        kv = self.context[attention.layer_name].kv_cache
        comp = self.context[comp_name].kv_cache
        ring = self.context[ring_name].kv_cache
        self.caches.update({attention.layer_name: kv, comp_name: comp, ring_name: ring})
        assert kv.dtype == self.extension.kv_dtype() and kv.shape[1] == Q4.QSA_KVH and kv.shape[3] == Q4.QSA_KV_ROW, (
            "main KV cache [blocks][2 heads][block tokens][k | v] of the build's dtype",
            tuple(kv.shape),
            kv.dtype,
        )
        assert kv.stride(3) == 1, kv.stride()
        block_size = kv.shape[2]
        assert comp.dtype == torch.bfloat16 and comp.shape[1:] == (block_size // Q4.QSA_CR, 1, Q4.QSA_ID), comp.shape
        assert ring.dtype == torch.bfloat16 and ring.shape[2:] == (1, Q4.RING_WIDTH), tuple(ring.shape)
        assert comp.stride(3) == 1 and ring.stride(3) == 1, (comp.stride(), ring.stride())
        element = kv.element_size()
        self.kept_tensors += [kv, comp, ring]

        return dict(
            qkv=self.address(attention.qkv_proj.weight, (Q4.QSA_QKV_ROWS, Q4.HID), torch.bfloat16),
            q_norm=self.address(attention.q_norm.weight, (Q4.QSA_HD,), torch.bfloat16),
            k_norm=self.address(attention.k_norm.weight, (Q4.QSA_HD,), torch.bfloat16),
            idx_q_norm=self.address(indexer.q_layernorm.weight, (Q4.QSA_ID,), torch.bfloat16),
            idx_k_norm=self.address(indexer.k_layernorm.weight, (Q4.QSA_ID,), torch.bfloat16),
            o_proj=self.address(attention.o_proj.weight, (Q4.HID, Q4.QSA_OIN), torch.bfloat16),
            kv_base=kv.data_ptr(),
            kv_stride_blk=kv.stride(0) * element,
            kv_stride_tok=kv.stride(2) * element,
            kv_stride_head=kv.stride(1) * element,
            comp_base=comp.data_ptr(),
            comp_stride_blk=comp.stride(0),
            comp_stride_row=comp.stride(1),
            ring_base=ring.data_ptr(),
            ring_stride_blk=ring.stride(0),
            ring_stride_slot=ring.stride(1),
            block_size=block_size,
            ring_cap=ring.shape[1],
            kv_group=self.groups.attention_slot(attention.layer_name),
            comp_group=self.groups.attention_slot(comp_name),
            ring_group=self.groups.attention_slot(ring_name),
        )

    def moe(self, mlp: torch.nn.Module) -> dict[str, Any]:
        """A MoeW: the router, the shared expert, and the routed experts in place (SM120 / SM121) or packed (SM103)."""
        table = dict(
            router=self.address(mlp.gate.weight, (Q4.NEXP, Q4.HID), torch.bfloat16),
            sg=self.address(mlp.shared_expert_gate.weight, (1, Q4.HID), torch.bfloat16),
            se_gate_up=self.address(mlp.shared_expert.gate_up_proj.weight, (Q4.W13_ROWS, Q4.HID), torch.bfloat16),
            se_down=self.address(mlp.shared_expert.down_proj.weight, (Q4.HID, Q4.MOE_INTER), torch.bfloat16),
        )
        experts = mlp.experts.routed_experts
        table.update(
            a13_scale=self.address(experts.w13_input_scale, (Q4.NEXP,), torch.float32),
            a2_scale=self.address(experts.w2_input_scale, (Q4.NEXP,), torch.float32),
        )
        if self.extension.IS_SM103:
            packed_experts, scales2 = getattr(experts, self.PACKED_ATTRIBUTE)
            table.update(
                packed_experts=self.address(packed_experts, (Q4.NEXP, Q4.SM103_EXPERT_BYTES), torch.uint8),
                scales2_sm103=self.address(scales2, (Q4.NEXP, Q4.SM103_SCALES2), torch.float32),
            )
            return table

        backend = experts.quant_method.nvfp4_backend.name
        if backend not in self.IN_PLACE_BACKENDS:
            raise RuntimeError(
                f"the megakernel's experts read vLLM's NVFP4 MoE tensors in place from {sorted(self.IN_PLACE_BACKENDS)},"
                f" not {backend}: set the engine's moe_backend to flashinfer_cutlass or cutlass, or serve on vLLM's "
                f"own kernels with kernels={self.VLLM_KERNELS}"
            )
        k_codes = Q4.HID // 2
        scales_2 = getattr(experts, self.SCALES_ATTRIBUTE)
        table.update(
            w13_weight=self.address(experts.w13_weight, (Q4.NEXP, Q4.W13_ROWS, k_codes), torch.uint8),
            w13_scale=self.address(
                experts.w13_weight_scale, (Q4.NEXP, Q4.W13_ROWS, Q4.HID // Q4.NVFP4_BLOCK), torch.float8_e4m3fn
            ),
            w2_weight=self.address(experts.w2_weight, (Q4.NEXP, Q4.HID, Q4.MOE_INTER // 2), torch.uint8),
            w2_scale=self.address(
                experts.w2_weight_scale, (Q4.NEXP, Q4.HID, Q4.MOE_INTER // Q4.NVFP4_BLOCK), torch.float8_e4m3fn
            ),
            # the checkpoint's global weight scales: the phase multiplies them by the input scales itself
            w13_scale_2=self.address(scales_2[0], (Q4.NEXP,), torch.float32),
            w2_scale_2=self.address(scales_2[1], (Q4.NEXP,), torch.float32),
            w13_up_first=self.IN_PLACE_BACKENDS[backend],
        )

        return table

    def globals(self, decoder: torch.nn.Module, lm_head: torch.nn.Module) -> dict[str, Any]:
        """The GlobalW: embedding, LM head, final mixer, rotary table, and layer 1's PLE (its table on the device or in
        pinned host memory over UVA)."""
        attention = decoder.layers[Q4.QSA_PERIOD - 1].self_attn  # the first QSA layer
        rotary = attention.rotary_emb
        assert tuple(rotary.mrope_section) == Q4.MROPE_SECTION and rotary.rotary_dim == Q4.ROPE_DIM, (
            rotary.mrope_section,
            rotary.rotary_dim,
        )
        cos_sin = rotary.cos_sin_cache
        assert cos_sin.dtype == torch.bfloat16 and cos_sin.shape[1] == Q4.ROPE_DIM, (cos_sin.dtype, cos_sin.shape)
        ple = decoder.layers[Q4.PLE_LAYER].ple
        ple_state = self.context[ple.prefix].kv_cache[0]
        self.caches[ple.prefix] = ple_state
        assert ple_state.dtype == torch.bfloat16 and ple_state.shape[2] == Q4.HS and ple_state[0].is_contiguous(), (
            tuple(ple_state.shape),
            ple_state.stride(),
        )
        embedding = ple.ple_embedding
        table = embedding.ngram_embedding.weight
        assert table.dtype == torch.float8_e4m3fn and table.shape[1] == Q4.PLE_TAB_COLS, (table.dtype, table.shape)
        consts = torch.cat(
            [embedding.layer_multipliers, embedding.ngram_heads_vocab_sizes, embedding.ngram_heads_offsets]
        ).to(device=ple_state.device, dtype=torch.int64)
        assert consts.numel() == Q4.NGRAM_MULTIPLIERS + 2 * Q4.PLE_HEADS, consts.shape
        self.kept_tensors += [ple_state, table, consts, cos_sin]

        return dict(
            embed_tokens=self.address(decoder.embed_tokens.weight, (Q4.VOCAB, Q4.HID), torch.bfloat16),
            lm_head=self.address(lm_head.weight, (Q4.VOCAB, Q4.HID), torch.bfloat16),
            final_mixer=self.mixer(decoder.hyper_connection_mixer, has_inject=False),
            rope_cos_sin=cos_sin.data_ptr(),
            ple_kv=self.address(ple.kv_proj.weight, (Q4.PLE_KV_ROWS, Q4.HID), torch.bfloat16),
            ple_norm_key=self.address(ple.norm_key.weight, (Q4.HS,), torch.bfloat16),
            ple_norm_query=self.address(ple.norm_query.weight, (Q4.HS,), torch.bfloat16),
            ple_norm_conv=self.address(ple.norm_conv.weight, (Q4.HS,), torch.bfloat16),
            ple_conv1d=self.address(ple.conv1d.weight.view(Q4.HS, Q4.GDN_CONV), None, torch.bfloat16),
            ple_conv_state_base=ple_state.data_ptr(),
            ple_conv_slot_stride=ple_state.stride(0),
            ple_conv_rows=ple_state.shape[1],
            ple_mamba_group=self.groups.mamba_slot(ple.prefix),
            ngram_table=self.address(table, None, torch.float8_e4m3fn),
            ngram_consts=consts.data_ptr(),
            ngram_weight_scale=float(embedding.ngram_embedding.weight_scale.float().item()),
        )

    def address(self, tensor: torch.Tensor, shape: tuple[int, ...] | None, dtype: torch.dtype) -> int:
        """The device address of a contiguous weight of the expected shape and dtype: its UVA address in pinned host
        memory, else its own."""
        assert tensor.dtype == dtype and tensor.is_contiguous(), (tuple(tensor.shape), tensor.dtype, dtype)
        assert shape is None or tuple(tensor.shape) == shape, (tuple(tensor.shape), shape)
        self.kept_tensors.append(tensor)
        if tensor.device.type == "cpu":
            return int(self.extension.ops().host_uva_ptr(tensor))

        return tensor.data_ptr()


class Qwen4DraftBinder(Qwen4LayerBinder):
    """Reads vLLM's DFlash2 draft (DFlash2Speculator's model) and its paged caches into the DraftTable's fields: the
    projections and a draft-only LM head copy in NVFP4 in an NVFP4 draft (IS_DRAFT_NVFP4), else the bf16 weights in
    place."""

    # the projections' NVFP4 copies by their bf16 weight's address (an NVFP4 draft), SM103 per-row FP8 copies
    # of the transformer projections (keeping the draft LM head in bf16 for zero acceptance-length loss),
    # and the context K / V weight, made at load: their bytes are in vLLM's measure of the memory beside the KV pool
    nvfp4: dict[int, Nvfp4Weight] = {}
    fp8: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    context_kv: torch.Tensor | None = None

    @staticmethod
    def quantize_per_row_fp8(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Per-row FP8 E4M3FN quantization for SM103 draft transformer projections (codes uint8 [N, K], scales fp32 [N])."""
        rows, cols = weight.shape
        codes = torch.empty((rows, cols), dtype=torch.uint8, device=weight.device)
        scales = torch.empty((rows,), dtype=torch.float32, device=weight.device)
        chunk = 16384
        for r0 in range(0, rows, chunk):
            r1 = min(r0 + chunk, rows)
            w = weight[r0:r1].float()
            sc = w.abs().amax(dim=1).clamp(min=1e-12) / 448.0
            q = (w / sc[:, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
            codes[r0:r1] = q.view(torch.uint8)
            scales[r0:r1] = sc
        return codes.contiguous(), scales.contiguous()

    @classmethod
    def prepare(cls, model: torch.nn.Module, draft_format: int, is_sm103: bool = False) -> None:
        """The draft's context K / V weight and, in an NVFP4 or SM103 FP8 draft, the quantized copies of its
        projections, made once the draft is loaded and before vLLM sizes its KV pool."""
        decoder = model.model
        cls.context_kv = decoder._fused_kv_weight
        if cls.context_kv is None:
            cls.context_kv = Nvfp4Quantizer.fuse_context_kv(
                [layer.self_attn.qkv_proj.weight for layer in decoder.layers]
            )
        if draft_format == Qwen4MegakernelExtension.DRAFT_BF16:
            cls.fp8.clear()
            if not is_sm103:
                return
            weights = [decoder.fc.weight, cls.context_kv]  # draft LM head stays bf16 for zero AL loss
            for layer in decoder.layers:
                attention, mlp = layer.self_attn, layer.mlp
                weights += [
                    attention.qkv_proj.weight,
                    attention.o_proj.weight,
                    mlp.gate_up_proj.weight,
                    mlp.down_proj.weight,
                ]
            for weight in weights:
                cls.fp8[weight.data_ptr()] = cls.quantize_per_row_fp8(weight)
            torch.cuda.empty_cache()
            return

        weights = [decoder.fc.weight, cls.context_kv, model.lm_head.weight]  # the target's head stays bf16
        for layer in decoder.layers:
            attention, mlp = layer.self_attn, layer.mlp
            weights += [
                attention.qkv_proj.weight,
                attention.o_proj.weight,
                mlp.gate_up_proj.weight,
                mlp.down_proj.weight,
            ]
        for weight in weights:
            cls.nvfp4[weight.data_ptr()] = Nvfp4Quantizer.quantize(weight)
        torch.cuda.empty_cache()

    def draft(self, runner: GPUModelRunner, target_embedding: torch.Tensor) -> dict[str, Any]:
        """The DraftTable of the runner's speculator, refusing a draft the megakernel's phases do not compute."""
        speculator = runner.speculator
        model = speculator.model
        decoder = model.model
        self.check_config(speculator, model, decoder, target_embedding)

        cache_names = model.get_draft_kv_cache_layer_names()
        group_ids = {self.groups.group_of[name] for name in cache_names}
        if len(group_ids) != 1:
            raise RuntimeError(
                f"the fused draft reads one KV cache group, the draft's layers are in {sorted(group_ids)}"
            )
        (group_id,) = group_ids
        block_size = int(runner.kernel_block_sizes[group_id])
        manager_block_size = runner.kv_cache_config.kv_cache_groups[group_id].block_size
        if block_size != manager_block_size:
            raise RuntimeError(
                f"the fused draft indexes its cache by the block table's own blocks of {manager_block_size} tokens, "
                f"vLLM's attention kernel blocks hold {block_size}"
            )

        cos_sin = decoder.layers[0].self_attn.rotary_emb.cos_sin_cache
        if (
            cos_sin.dtype != torch.bfloat16
            or cos_sin.shape[1] != Q4.DF_HD
            or cos_sin.shape[0] < runner.max_model_len + Q4.TMAX
        ):
            raise RuntimeError(f"the draft's rotary table: {tuple(cos_sin.shape)} {cos_sin.dtype}")
        self.kept_tensors.append(cos_sin)

        return dict(
            layers=[
                self.draft_layer(layer, self.context[name].kv_cache, self.context[name], block_size)
                for layer, name in zip(decoder.layers, cache_names)
            ],
            fc=self.projection(decoder.fc.weight, (Q4.HID, Q4.DF_NL * Q4.HID)),
            ctx_kv=self.projection(self.context_kv, (Q4.DF_NL * Q4.DF_NKVH * Q4.DF_KV_ROW, Q4.HID)),
            draft_lm_head=self.projection(model.lm_head.weight, (Q4.VOCAB, Q4.HID)),
            hsel_w=self.address(
                decoder.candidate_selector.hidden_projection.weight, (Q4.DF_RANK, Q4.HID), torch.bfloat16
            ),
            hidden_norm=self.address(decoder.hidden_norm.weight, (Q4.HID,), torch.bfloat16),
            final_norm=self.address(decoder.norm.weight, (Q4.HID,), torch.bfloat16),
            pred_cb=self.address(
                decoder.candidate_selector.predecessor_codebook, (Q4.VOCAB, Q4.DF_RANK), torch.bfloat16
            ),
            succ_cb=self.address(decoder.candidate_selector.successor_codebook, (Q4.VOCAB, Q4.DF_RANK), torch.bfloat16),
            cos_sin=cos_sin.data_ptr(),
            block_size=block_size,
            kv_group=self.groups.attention_slot(cache_names[0]),
        )

    def check_config(
        self, speculator: Any, model: torch.nn.Module, decoder: torch.nn.Module, target_embedding: torch.Tensor
    ) -> None:
        """Raise unless the draft is the DFlash2 the phases compute: 5 causal layers of a 2048-token window, 16
        candidates of rank 256 over 7 positions, the target's embedding and its masked rows' token."""
        Nvfp4Quantizer.check_draft_config(model.config.to_dict())

        attentions = [layer.self_attn.attn for layer in decoder.layers]
        facts = dict(
            layers=len(decoder.layers),
            causal=all(model.get_draft_attn_causal()),
            windows={attention.sliding_window for attention in attentions},
            steps=speculator.num_speculative_steps,
            top_k=speculator.top_k,
            mask_token=speculator.parallel_drafting_token_id,
            has_mask_embedding=decoder.has_separate_mask_embedding,
            has_target_embedding=decoder.embed_tokens.weight.data_ptr() == target_embedding.data_ptr()
            or torch.equal(decoder.embed_tokens.weight, target_embedding),
            has_conv_taps=all(
                layer.attention_conv.taps == layer.mlp_conv.taps == Q4.DF_CONV_TAPS for layer in decoder.layers
            ),
        )
        expected_facts = dict(
            layers=Q4.DF_NL,
            causal=True,
            windows={Q4.DF_WINDOW},
            steps=Q4.DF_NSTEP,
            top_k=Q4.DF_TOPK,
            mask_token=Q4.DF_MASK_TOKEN,
            has_mask_embedding=False,
            has_target_embedding=True,
            has_conv_taps=True,
        )

        if facts != expected_facts:
            raise RuntimeError(
                f"the fused draft computes a DFlash2 draft of {expected_facts}, vLLM's draft has {facts}"
            )

    def draft_layer(
        self, layer: torch.nn.Module, kv_cache: Any, attention: torch.nn.Module, block_size: int
    ) -> dict[str, Any]:
        """A DraftLayerW: a draft layer's norms, convolutions and projections, and its cache at its runtime strides
        ([blocks][KV heads][block tokens][k 128 | v 128], vLLM's draft attention layout)."""
        cache = kv_cache[0] if isinstance(kv_cache, (list, tuple)) else kv_cache
        is_fp8 = cache.dtype in (torch.uint8, torch.float8_e4m3fn)
        if (
            cache.dtype not in (torch.bfloat16, torch.uint8, torch.float8_e4m3fn)
            or tuple(cache.shape[1:]) != (Q4.DF_NKVH, block_size, Q4.DF_KV_ROW)
            or cache.stride(3) != 1
        ):
            raise RuntimeError(
                f"the fused draft reads a cache [blocks][2 KV heads][{block_size} tokens][k | v], not "
                f"{tuple(cache.shape)} {cache.dtype} strides {cache.stride()}"
            )
        if is_fp8 and (attention._k_scale_float != 1.0 or attention._v_scale_float != 1.0):
            raise RuntimeError("the fused draft reads an FP8 draft cache at scale 1")
        self.caches[attention.layer_name] = cache
        self.kept_tensors.append(cache)
        element = cache.element_size()
        attention_conv, mlp_conv = layer.attention_conv, layer.mlp_conv
        conv_shape = (2, Q4.DF_CONV_TAPS, Q4.HID)

        return dict(
            in_norm=self.address(layer.input_layernorm.weight, (Q4.HID,), torch.bfloat16),
            post_norm=self.address(layer.post_attention_layernorm.weight, (Q4.HID,), torch.bfloat16),
            q_norm=self.address(layer.self_attn.q_norm.weight, (Q4.DF_HD,), torch.bfloat16),
            k_norm=self.address(layer.self_attn.k_norm.weight, (Q4.DF_HD,), torch.bfloat16),
            base_a=self.address(attention_conv.base_kernel, conv_shape, torch.bfloat16),
            base_m=self.address(mlp_conv.base_kernel, conv_shape, torch.bfloat16),
            kp_a=self.address(attention_conv.kernel_projection.weight, (Q4.DF_KP_ROWS, Q4.HID), torch.bfloat16),
            kp_m=self.address(mlp_conv.kernel_projection.weight, (Q4.DF_KP_ROWS, Q4.HID), torch.bfloat16),
            qkv=self.projection(layer.self_attn.qkv_proj.weight, (Q4.DF_QKV_ROWS, Q4.HID)),
            o_proj=self.projection(layer.self_attn.o_proj.weight, (Q4.HID, Q4.HID)),
            gate_up=self.projection(layer.mlp.gate_up_proj.weight, (2 * Q4.DF_INTER, Q4.HID)),
            down=self.projection(layer.mlp.down_proj.weight, (Q4.HID, Q4.DF_INTER)),
            cache_base=cache.data_ptr(),
            cache_stride_blk=cache.stride(0) * element,
            cache_stride_tok=cache.stride(2) * element,
            cache_stride_head=cache.stride(1) * element,
            cache_is_fp8=int(is_fp8),
        )

    def projection(self, weight: torch.Tensor, shape: tuple[int, int]) -> dict[str, Any]:
        """An Nvfp4Mat: the bf16 weight in place, plus its NVFP4 copy (SM120/SM121) or per-row FP8 copy (SM103)."""
        table = dict(bf16_w=self.address(weight, shape, torch.bfloat16), alpha=1.0, inv_in_scale=1.0)
        if self.extension.draft_format() == self.extension.DRAFT_BF16:
            if self.extension.IS_SM103:
                fp8 = self.fp8.get(weight.data_ptr())
                if fp8 is not None:
                    codes, scales = fp8
                    self.kept_tensors += [codes, scales]
                    table.update(codes=codes.data_ptr(), scales=scales.data_ptr())
            return table

        nvfp4 = self.nvfp4[weight.data_ptr()]
        table.update(
            codes=nvfp4.codes.data_ptr(),
            scales=nvfp4.scales.data_ptr(),
            alpha=nvfp4.alpha,
            inv_in_scale=nvfp4.inv_in_scale,
        )

        return table


class Qwen4BookBinding:
    """The BookTable fields of vLLM's V2 runner: the input buffers, request states and drafts PH_BOOK and PH_PREV
    read and write on the device."""

    @staticmethod
    def of(runner: GPUModelRunner) -> dict[str, Any]:
        """The fields over the runner's tensors (the ring's, the step's own, are added by the step)."""
        input_buffers, req_states = runner.input_buffers, runner.req_states
        all_token_ids = req_states.all_token_ids.gpu
        speculator = runner.speculator
        ngram_context = runner.model_state.ngram_context

        return dict(
            vllm_input_ids=input_buffers.input_ids.data_ptr(),
            # V2's 1-D positions, which the drafter reads (the target's M-RoPE positions go in StepIn.positions)
            vllm_positions=input_buffers.positions.data_ptr(),
            vllm_seq_lens=input_buffers.seq_lens.data_ptr(),
            vllm_is_padding=input_buffers.is_padding.data_ptr(),
            last_sampled=req_states.last_sampled_tokens.data_ptr(),
            draft_tokens_state=speculator.draft_tokens.data_ptr(),
            num_computed=req_states.num_computed_tokens.gpu.data_ptr(),
            all_token_ids=all_token_ids.data_ptr(),
            all_tok_stride=all_token_ids.stride(0),
            ngram_context_buf=ngram_context.data_ptr(),
        )


@dataclass
class Qwen4Program:
    """One phase program of the step: its PhaseDesc table and its StepArgs, both on the device."""

    phases: list[tuple[int, int, int, int]]  # (id, layer, flags, arg)
    descs: torch.Tensor
    args: torch.Tensor


class Qwen4DecodeStep:
    """One request's verify step of T <= TMAX tokens as one cooperative megakernel launch on vLLM's caches: the
    target's 40 layers, the BF16 LM head, then the spec sampler and the fused draft when the program has them."""

    BUFFER_LIMIT_BYTES = 192 << 20  # the step's own state and scratch at most: its KV capacity stays stock vLLM's
    HOST_RECORDS = 2  # the pinned StepIn records the launches copy from, alternately
    HEALTH_SLOTS = 4  # launches whose error and status words are in flight to the host at once
    FIELD_DTYPES = {"i32": torch.int32, "i64": torch.int64, "u32": torch.int32, "f32": torch.float32}
    # StepIn's two-dimensional arrays: M-RoPE positions per axis, a [read, write] slot per Mamba group
    FIELD_SHAPES = {"positions": (3, Q4.TMAX), "mamba_slots": (Q4.MAX_MAMBA_GROUPS, 2)}
    SCRATCH_HEAD = 5  # runtime.cuh SCR_HEAD: the LM head and draft's scratch, its first word the step's status
    STATUS_BYTES = 4  # the status word
    # the status word's bits (head_draft.cuh ST_*)
    STATUS_BITS = {
        1: "non-finite target hidden states",
        2: "non-finite aux hidden states of the draft",
        4: "a non-finite sum of a sampled row",
        8: "a draft cache whose head stride holds no k | v row",
        16: "a committed row or a key of the draft's window in vLLM's null block (ST_DRAFT_CACHE_MISSING)",
    }
    # the programs, by (PH_PREV / PH_BOOK, spec sampler, fused draft): the logits for vLLM's samplers, the sampled step
    # on host inputs, and the steady state with the bookkeeping on the device, without and with the next drafts
    PROGRAMS = ((False, False, False), (False, True, False), (True, True, False), (True, True, True))
    SCAN_STAGES = 2  # PH_SS_SCAN's args: the chunks' masses, the rows' nuclei
    VERIFY_STAGES = 3  # PH_SS_VERIFY's args: the verdict, the resample's shares, the token and the draft's preparation
    MIXER_WHOLE = 2  # PH_HC_*_P1's arg of the whole mixer in one phase (hc_ple.cuh HC_WHOLE)
    MOE_WHOLE = 1  # PH_MOE_ROUTER's arg of the whole MoE block in one phase on SM120 / SM121 (moe_common.cuh MOE_WHOLE)
    ATTENTION_WHOLE = 1  # PH_GDN_INPROJ's and PH_QSA_QKV's arg of the layer's whole attention in one phase
    # a draft layer's phases (id, arg): PH_DF_ATTEND's rows' preparation, then the attention's key splits
    DRAFT_LAYER_PHASES = (
        (Phase.DF_ROWOP_A, 0), (Phase.DF_KP_A, 0), (Phase.DF_QKV, 0), (Phase.DF_ATTEND, 0), (Phase.DF_ATTEND, 1),
        (Phase.DF_MERGE, 0), (Phase.DF_O, 0), (Phase.DF_ROWOP_M, 0), (Phase.DF_KP_M, 0), (Phase.DF_GATE_UP, 0),
        (Phase.DF_DOWN, 0),
    )  # fmt: skip

    def __init__(self, view: Qwen4ModelView, extension: type[Qwen4MegakernelExtension], device: torch.device) -> None:
        ops = extension.ops()
        Qwen4Abi.check(ops.abi_layout())
        self.extension, self.view, self.device = extension, view, device
        self.num_ctas = self.check_build(extension)
        allocated_before = torch.cuda.memory_allocated(device)

        self.act = self.allocate_activations()
        *scratch_bytes, run_bytes = ops.scratch_plan()
        self.scratch = [torch.zeros(size, dtype=torch.uint8, device=device) for size in scratch_bytes]
        self.ssm_runs = [
            torch.zeros(run_bytes, dtype=torch.uint8, device=device) for table in view.layers if "gdn" in table
        ]
        self.ring = dict(
            sampled=torch.zeros(Q4.RING, Q4.TMAX, dtype=torch.int64, device=device),
            num_sampled=torch.zeros(Q4.RING, dtype=torch.int32, device=device),
            num_rejected=torch.zeros(Q4.RING, dtype=torch.int32, device=device),
        )
        # the sampled tokens and counts the async outputs read, in pinned host memory PH_PREV writes
        self.host_ring = {
            name: torch.zeros(self.ring[name].shape, dtype=self.ring[name].dtype).pin_memory()
            for name in ("sampled", "num_sampled")
        }
        self.host_flags = torch.zeros(Q4.RING, dtype=torch.int32).pin_memory()
        self.layer_table = self.pack_layers()
        self.step_in = torch.zeros(Qwen4Abi.StepIn.size, dtype=torch.uint8, device=device)
        # the host records the launches copy from, alternately: the one written waits for the launch before last
        self.host_in = [
            torch.zeros(Qwen4Abi.StepIn.size, dtype=torch.uint8).pin_memory() for _ in range(self.HOST_RECORDS)
        ]
        self.host_in_done = [torch.cuda.Event() for _ in range(self.HOST_RECORDS)]
        # the previous step's accepted count as vLLM held it before moving the request's states to a new block
        self.gdn_committed = torch.zeros(1, dtype=torch.int32, device=device)
        self.launch_count = 0
        # the launches' grid barrier error word and the head's status word (scratch[SCR_HEAD] word 0), per slot
        self.health = torch.zeros(self.HEALTH_SLOTS, 2, dtype=torch.int32).pin_memory()
        self.health_done = [torch.cuda.Event() for _ in range(self.HEALTH_SLOTS)]
        self.checked_launch_count = 0  # the launches whose health check passed
        self.check_lock = threading.Lock()  # a multiprocess executor's output thread checks an output's launch too
        self.programs = {
            (has_book, has_sampler, has_draft): self.program(
                self.phases(has_book, has_sampler, has_draft, is_moe_whole=not extension.IS_SM103)
            )
            for has_book, has_sampler, has_draft in self.PROGRAMS
            if view.draft is not None or not has_draft
        }

        self.buffer_bytes = torch.cuda.memory_allocated(device) - allocated_before
        assert self.buffer_bytes < self.BUFFER_LIMIT_BYTES, (
            f"the step's buffers {self.buffer_bytes / 2**20:.1f} MiB reach {self.BUFFER_LIMIT_BYTES >> 20} MiB"
        )
        logger.info(
            "the decode megakernel: %d CTAs, programs %s, step buffers %.1f MiB",
            self.num_ctas,
            sorted(self.programs),
            self.buffer_bytes / 2**20,
        )

    def launch(
        self,
        inputs: dict[str, Any],
        device_inputs: dict[str, torch.Tensor],
        has_book: bool,
        has_sampler: bool,
        has_draft: bool,
    ) -> None:
        """Launch the step's program on the current stream: its StepIn from the host fields of inputs, then the leading
        elements of the fields in device_inputs from those device tensors."""
        program = self.programs[(has_book, has_sampler, has_draft)]
        self.step_in.copy_(self.write_record(inputs), non_blocking=True)
        for name, tensor in device_inputs.items():
            target = self.field_view(name)
            target[tuple(slice(0, size) for size in tensor.shape)].copy_(tensor, non_blocking=True)

        self.extension.ops().launch_step(program.args, self.num_ctas)
        self.host_in_done[self.launch_count % self.HOST_RECORDS].record()
        self.copy_health()

    def check(self, is_blocking: bool, num_launches: int | None = None) -> None:
        """Raise if one of the first num_launches launches (all by default) left the grid barrier's error or a status
        word, in launch order: each once it is done when is_blocking, else those already done."""
        # the checked count moves under the lock and the wait for a launch is outside it: the next launch's
        # write_record does not wait on another thread's wait
        while True:
            with self.check_lock:
                if self.checked_launch_count >= (self.launch_count if num_launches is None else num_launches):
                    return
                slot = self.checked_launch_count % self.HEALTH_SLOTS
                done_event = self.health_done[slot]
                if done_event.query():
                    error, status = self.health[slot].tolist()
                    if error or status:
                        causes = [cause for bit, cause in self.STATUS_BITS.items() if status & bit]
                        raise RuntimeError(
                            f"the decode megakernel's launch {self.checked_launch_count} failed: grid barrier error "
                            f"{error:#x}, head status {status:#x} {causes}"
                        )
                    self.checked_launch_count += 1
                    continue
            if not is_blocking:
                return
            done_event.synchronize()

    def block_table_rows(self, req_idx: int, block_tables: list[torch.Tensor]) -> dict[str, list[int]]:
        """StepIn.block_tables and StepIn.mamba_bt: the device addresses of the request's row of each attention
        group's and of each Mamba group's block table."""
        groups = self.view.groups
        rows = dict(block_tables=[0] * Q4.MAX_KV_GROUPS, mamba_bt=[0] * Q4.MAX_MAMBA_GROUPS)
        for field, field_groups in (("block_tables", groups.attention), ("mamba_bt", groups.mamba)):
            for slot, group in enumerate(field_groups):
                table = block_tables[group]
                rows[field][slot] = table.data_ptr() + table.stride(0) * table.element_size() * req_idx

        return rows

    @staticmethod
    def check_build(extension: type[Qwen4MegakernelExtension]) -> int:
        """The resident CTAs of the loaded library, raising unless it was built with its recipe's code path, KV cache
        dtype, draft format and table placement for its GPU's architecture (build_config()'s values)."""
        *built_values, num_ctas = extension.ops().build_config()
        built_config = tuple(int(value) for value in built_values)
        recipe_config = (
            int(extension.IS_SM103),
            int(extension.IS_KV_FP8),
            extension.draft_format(),
            int(extension.IS_HOST_TABLES),
            extension.ARCH_CODE,
        )
        if built_config != recipe_config:
            raise RuntimeError(
                f"{extension.OP_NAMESPACE}: the loaded library was built for (SM103, KV FP8, draft format, host "
                f"tables, arch) {built_config}, its recipe binds {recipe_config}"
            )

        return num_ctas

    def allocate_activations(self) -> dict[str, torch.Tensor]:
        """The Act buffers: residual streams, block outputs and injections, mixer outputs, logits and the taps."""

        def zeros(*shape: int) -> torch.Tensor:
            return torch.zeros(*shape, dtype=torch.bfloat16, device=self.device)

        return dict(
            H0=zeros(Q4.TMAX, Q4.HS),
            H1=zeros(Q4.TMAX, Q4.HS),
            B_attn=zeros(Q4.TMAX, Q4.HID),
            B_moe=zeros(Q4.TMAX, Q4.HID),
            J_attn=zeros(Q4.TMAX, Q4.INJECT_COLS),
            J_moe=zeros(Q4.TMAX, Q4.INJECT_COLS),
            u_attn=zeros(Q4.TMAX, Q4.HID),
            u_moe=zeros(Q4.TMAX, Q4.HID),
            y=zeros(Q4.TMAX, Q4.HID),
            logits=zeros(Q4.TMAX, Q4.VOCAB),
            aux=zeros(len(Q4.AUX_LAYERS), Q4.TMAX, Q4.HID),
        )

    def pack_layers(self) -> torch.Tensor:
        """The LayerTable[40] on the device, each GDN layer with its own running state."""
        buffer = bytearray(Qwen4Abi.LayerTable.size * Q4.NLAYER)
        runs = iter(self.ssm_runs)
        for index, table in enumerate(self.view.layers):
            values = dict(table)
            if "gdn" in values:
                values["gdn"] = dict(values["gdn"], ssm_run=next(runs).data_ptr())
            Qwen4Abi.LayerTable.pack_into(buffer, index * Qwen4Abi.LayerTable.size, values)

        return torch.frombuffer(buffer, dtype=torch.uint8).to(self.device)

    @classmethod
    def phases(
        cls, has_book: bool, has_sampler: bool, has_draft: bool, is_moe_whole: bool
    ) -> list[tuple[int, int, int, int]]:
        """A program's phases (id, layer, flags, arg): PH_PREV / PH_BOOK, the 40 layers (each mixer and each attention
        block as one phase, each MoE block as one phase or as its three), the final mixer and the LM head, then the spec
        sampler's scan and verdict stages and the fused draft's (head_draft.cuh's order)."""
        phases = [(Phase.PREV, 0, Qwen4Abi.PF_NOSYNC, 0), (Phase.BOOK, 0, 0, 0)] if has_book else []

        for layer in range(Q4.NLAYER):
            if layer == Q4.PLE_LAYER:
                phases += [(phase, layer, 0, 0) for phase in (Phase.PLE_KV, Phase.PLE_GATE, Phase.PLE_CONV)]
            phases.append((Phase.HC_ATTN_P1, layer, 0, cls.MIXER_WHOLE))
            phases.append((Phase.QSA_QKV if Q4.is_qsa(layer) else Phase.GDN_INPROJ, layer, 0, cls.ATTENTION_WHOLE))
            phases.append((Phase.HC_MLP_P1, layer, 0, cls.MIXER_WHOLE))
            if is_moe_whole:
                phases.append((Phase.MOE_ROUTER, layer, 0, cls.MOE_WHOLE))
            else:
                phases += [(phase, layer, 0, 0) for phase in (Phase.MOE_ROUTER, Phase.MOE_EXPERTS, Phase.MOE_ROUND)]
        phases += [(Phase.HC_FINAL_P1, Q4.NLAYER, 0, cls.MIXER_WHOLE), (Phase.LM_HEAD, 0, 0, 0)]

        if has_sampler:
            phases += [(Phase.SS_SCAN, 0, 0, stage) for stage in range(cls.SCAN_STAGES)]
            phases += [(Phase.SS_VERIFY, 0, 0, stage) for stage in range(cls.VERIFY_STAGES)]
        if has_draft:
            phases += [(Phase.DF_FC, 0, 0, 0), (Phase.DF_CTXN, 0, 0, 0), (Phase.DF_CTXKV, 0, 0, 0)]
            phases.append((Phase.DF_CTXPOST, 0, 0, 0))
            for layer in range(Q4.DF_NL):
                phases += [(phase, layer, 0, arg) for phase, arg in cls.DRAFT_LAYER_PHASES]
            phases += [(Phase.DF_FINAL, 0, 0, 0), (Phase.DF_HSEL, 0, Qwen4Abi.PF_NOSYNC, 0), (Phase.DF_LMHEAD, 0, 0, 0)]
            phases += [(Phase.DF_TOPK, 0, 0, 0), (Phase.DF_WALK, 0, 0, 0)]

        return [(int(phase), layer, flags, arg) for phase, layer, flags, arg in phases]

    def program(self, phases: list[tuple[int, int, int, int]]) -> Qwen4Program:
        """A program's PhaseDesc table and StepArgs on the device."""
        descs = bytearray(Qwen4Abi.PhaseDesc.size * len(phases))
        for index, (phase, layer, flags, arg) in enumerate(phases):
            Qwen4Abi.PhaseDesc.pack_into(
                descs, index * Qwen4Abi.PhaseDesc.size, dict(id=phase, layer=layer, flags=flags, arg=arg)
            )
        descs_tensor = torch.frombuffer(descs, dtype=torch.uint8).to(self.device)

        return Qwen4Program(phases=phases, descs=descs_tensor, args=self.pack_args(descs_tensor, len(phases)))

    def pack_args(self, descs: torch.Tensor, num_phases: int) -> torch.Tensor:
        """The StepArgs of a program on the device."""
        act = self.act
        book = dict(self.view.book or {})
        book.update(
            ring_sampled=self.ring["sampled"].data_ptr(),
            ring_num_sampled=self.ring["num_sampled"].data_ptr(),
            ring_num_rejected=self.ring["num_rejected"].data_ptr(),
            host_sampled=self.host_address(self.host_ring["sampled"]),
            host_num_sampled=self.host_address(self.host_ring["num_sampled"]),
            host_flags=self.host_address(self.host_flags),
        )
        values = dict(
            nphase=num_phases,
            phases=descs.data_ptr(),
            layers=self.layer_table.data_ptr(),
            g=self.view.global_table,
            book=book,
            act=dict(
                {name: act[name].data_ptr() for name in Qwen4Abi.Act.fields if name != "H"},
                H=[act["H0"].data_ptr(), act["H1"].data_ptr()],
            ),
            scratch=[buffer.data_ptr() for buffer in self.scratch],
        )
        values["in"] = self.step_in.data_ptr()
        if self.view.draft is not None:
            values["draft"] = self.view.draft

        buffer = bytearray(Qwen4Abi.StepArgs.size)
        Qwen4Abi.StepArgs.pack_into(buffer, 0, values)

        return torch.frombuffer(buffer, dtype=torch.uint8).to(self.device)

    def host_address(self, tensor: torch.Tensor) -> int:
        """The device address of a pinned host tensor."""
        return int(self.extension.ops().host_uva_ptr(tensor))

    def write_record(self, inputs: dict[str, Any]) -> torch.Tensor:
        """The host record of the next launch with the StepIn fields of inputs (the others zero), once the launch that
        last copied it is done and every launch done is checked."""
        parity = self.launch_count % self.HOST_RECORDS
        self.host_in_done[parity].synchronize()
        self.check(is_blocking=False)

        record = self.host_in[parity]
        buffer = bytearray(Qwen4Abi.StepIn.size)
        Qwen4Abi.StepIn.pack_into(buffer, 0, inputs)
        record.copy_(torch.frombuffer(buffer, dtype=torch.uint8))

        return record

    def field_view(self, name: str) -> torch.Tensor:
        """A StepIn array field of the device StepIn, in its C shape."""
        offset, kind, count = Qwen4Abi.StepIn.fields[name]
        dtype = self.FIELD_DTYPES[kind]
        view = self.step_in[offset : offset + count * dtype.itemsize].view(dtype)

        return view.view(self.FIELD_SHAPES.get(name, (count,)))

    def copy_health(self) -> None:
        """After a launch, its error and status words into its health slot on the current stream, and count it."""
        slot = self.launch_count % self.HEALTH_SLOTS
        self.extension.ops().copy_errors(self.health[slot, :1])
        status_word = self.scratch[self.SCRATCH_HEAD][: self.STATUS_BYTES].view(torch.int32)
        self.health[slot, 1:].copy_(status_word, non_blocking=True)
        self.health_done[slot].record()
        self.launch_count += 1

    @staticmethod
    def prev_pack(slot: int) -> int:
        """StepIn.prev_pack of the previous launched step, whose ring slot PH_PREV copies into the host ring."""
        return Qwen4Abi.PREV_OUT | slot << Qwen4Abi.PREV_SLOT_SHIFT
