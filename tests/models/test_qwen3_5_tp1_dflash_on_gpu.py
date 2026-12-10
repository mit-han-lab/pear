from types import SimpleNamespace

import pytest
import torch
from vllm import _custom_ops as vllm_ops
from vllm import ir
from vllm.model_executor.layers.activation import SiluAndMul
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.models.qwen3_dflash2 import CandidateSelector, DFlash2Qwen3Model, DFlashGroupedConv
from vllm.platforms import current_platform
from vllm.v1.attention.backend import AttentionType
from vllm.v1.attention.backends.flash_attn import FlashAttentionImpl
from vllm.v1.worker.gpu.spec_decode.dflash2.speculator import CandidateSampler

from pear.models.qwen3_5.deploy.blackwell.batched import dflash
from pear.models.qwen3_5.deploy.blackwell.batched.dflash_speculator import AnchorBuffers
from pear.models.qwen3_5.deploy.blackwell.batched.extension import BlackwellTp1Extension
from pear.models.qwen3_5.deploy.blackwell.batched.gpu_backend import BlackwellTp1DeployGpuBackend
from pear.models.qwen3_5.deploy.blackwell.batched.norm_quant import ActivationFormat

# the GPU backend's own tests run on the GPUs that select it
pytestmark = pytest.mark.skipif(
    not BlackwellTp1DeployGpuBackend.supports_compute_capability(current_platform.get_device_capability()),
    reason="BlackwellTp1DeployGpuBackend's kernels",
)

DEVICE = "cuda"
HIDDEN = dflash.Tp1DraftFinalNorm.WIDTH  # the target's and the drafter's hidden size
HEAD_WIDTH = dflash.Tp1DraftAttention.HEAD_WIDTH  # channels of a draft head
CANDIDATES = dflash.Tp1DraftSampler.CANDIDATES  # candidate tokens of a proposal position
EPSILON = 1e-6  # the checkpoints' RMSNorm epsilon
BLOCK = 8  # a request's query rows: its token and seven drafts
BF16_PATTERNS = 1 << 16  # every BF16 value: signed zeros, subnormals, infinities and each NaN payload
SPECIAL_VALUES = (torch.nan, torch.inf, -torch.inf, 2.0**-133)  # the last one BF16's smallest subnormal
SPECIAL_BITS = (1, -32767, -32768, 0x7F80, -128, 0x7FC1)  # BF16 subnormals, negative zero, infinities and a NaN
OPS = torch.ops.pear_deploy_blackwell_tp1  # the extension's operators
LAYERS = (1, 3, 5)  # anchor layers: the first and last columns are stored, the columns between stay untouched
SPLITS = 3  # FP32 partials of a stream GEMM's projection
SENTINEL = -13  # untouched anchor columns and padded rows
BATCH_ROWS = 512  # query rows at the largest drafting concurrency
STRIDED_WIDTH = 48  # three coefficient groups of unaligned hidden rows
PAGE = 16  # tokens of a cache page
POSITIONS = 97  # rotary rows available to each replay
REQUESTS = 4  # requests of a draft step
STEPS = BLOCK - 1  # proposal positions after the anchor
RANK = 256  # channels of the selector's projection
VOCAB = 1024  # codebook rows
SCORE_BITS = (0, -(1 << 31), 1, -1, 0x7F800000, -0x800000, 0x7FC00001, -0x3FFFFE)  # FP32 zeros to NaNs, by sign
WORD_MASK = (1 << 32) - 1  # the bits of an FP32 word


class DraftModules:
    """vLLM's DFlash2 draft model reduced to what the kernels replace, and PyTorch's own convolution of its rows."""

    @staticmethod
    def convolution(hidden: torch.Tensor, delta: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        """The two-tap grouped convolution in FP32: the current tap fused onto the previous row's rounded product."""
        group = dflash.Tp1DraftConvolution.GROUP_SIZE
        alpha, beta = (delta.float().repeat_interleave(group, dim=-1) + weights.float()).unbind(1)
        previous = hidden.roll(1, 0).float()
        previous[::BLOCK] = 0
        beta[::BLOCK] = 0

        return torch.addcmul(beta * previous, alpha, hidden.float()).bfloat16()

    @staticmethod
    def model(num_rows: int, layers: int, heads: int, cache_format: str) -> DFlash2Qwen3Model:
        """vLLM's DFlash2 decoder reduced to its context K/V path: grouped head norms, a rotary cache, and a page a
        layer, the even layers' pages token-major and at one scale, the odd ones head-major at a scale a head."""
        model = DFlash2Qwen3Model.__new__(DFlash2Qwen3Model)
        torch.nn.Module.__init__(model)
        model._head_dim = model._rope_head_size = HEAD_WIDTH
        model._rope_is_neox, model._rms_norm_eps = True, EPSILON
        model._num_attn_layers, model._num_kv_heads = layers, heads
        model._k_norm_weights = torch.randn(layers, HEAD_WIDTH, device=DEVICE).bfloat16()
        model._rope_cos_sin_cache = torch.randn_like(model._k_norm_weights).repeat(num_rows, 1)
        model.layers = [SimpleNamespace(self_attn=SimpleNamespace(v_scale=None))]
        model._project_context_kv_token_major = lambda states, rows, layers, *head: states.view(rows, layers, 2, *head)
        model._attn_layers = []
        blocks = (num_rows + PAGE - 1) // PAGE
        page_dtype = torch.uint8 if cache_format == "fp8_e4m3" else torch.bfloat16

        for layer in range(layers):
            impl = FlashAttentionImpl.__new__(FlashAttentionImpl)
            impl.kv_cache_dtype, impl.attn_type, impl.head_size = cache_format, AttentionType.DECODER, HEAD_WIDTH
            shape = (blocks, heads, PAGE) if layer % 2 else (blocks, PAGE, heads)
            page = torch.empty(*shape, 2 * HEAD_WIDTH, device=DEVICE, dtype=page_dtype)
            page = page if layer % 2 else page.transpose(1, 2)
            scales = torch.ones(heads if layer % 2 else 1, device=DEVICE)
            cache = SimpleNamespace(impl=impl, kv_cache=page, _k_scale=scales, _v_scale=scales.clone())
            model._attn_layers.append(cache)

        return model


@pytest.fixture(scope="module", autouse=True)
def extension():
    BlackwellTp1Extension.load()


def test_whole_and_split_projections_replay_into_their_own_anchor_columns():
    anchors = AnchorBuffers(LAYERS, BLOCK + 1, HIDDEN, torch.bfloat16, torch.device(DEVICE))
    hidden = torch.randn(BLOCK, HIDDEN, device=DEVICE).bfloat16()
    residual = torch.randn_like(hidden, dtype=torch.float32)
    partials = torch.randn(SPLITS, BLOCK, HIDDEN, device=DEVICE)
    split_residual = torch.empty_like(hidden)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        whole = anchors.store(LAYERS[0], hidden, residual)
        split = anchors.store(LAYERS[-1], partials, split_residual)

    for sign in (1, -1):
        hidden.neg_()
        hidden[0, :3] = hidden.new_tensor(SPECIAL_VALUES[:3])
        residual.mul_(sign)
        partials.neg_()
        partials[:, 0, : len(SPECIAL_VALUES)] = 0
        split_residual.normal_()
        split_residual[0, : len(SPECIAL_VALUES)] = split_residual.new_tensor(SPECIAL_VALUES)
        anchors.buffer.fill_(SENTINEL)
        graph.replay()

        # PyTorch's FP32 sums rounded once: the projection (BF16, or FP32 partials added in order) and the residual
        want_whole = (hidden + residual).bfloat16()
        projection = (partials[0] + partials[1] + partials[2]).bfloat16()
        want_split = (projection.float() + split_residual.float()).bfloat16()
        for columns, want_columns in ((whole, want_whole), (split, want_split)):
            torch.testing.assert_close(columns, want_columns, atol=0, rtol=0, equal_nan=True)
            assert torch.equal(columns[1:].view(torch.int16), want_columns[1:].view(torch.int16))
        assert whole.data_ptr() == anchors.columns()[0].data_ptr()
        assert (anchors.columns()[1] == SENTINEL).all() and (anchors.buffer[-1] == SENTINEL).all()


@pytest.mark.parametrize("dtype, width, scale", [(torch.int32, 256, None), (torch.int64, 255, 0.3)])
def test_the_lookup_copies_or_scales_every_bf16_bit_pattern(dtype, width, scale):
    num_rows = (BF16_PATTERNS + width - 1) // width
    weight = torch.arange(num_rows * width, device=DEVICE, dtype=torch.int32).short().view(torch.bfloat16)
    weight = weight.reshape(num_rows, width)
    ids = (torch.arange(2 * num_rows, device=DEVICE, dtype=dtype) // 2)[::2]  # every row, by strided ids
    want_rows = torch.nn.functional.embedding(ids.long(), weight)
    want_rows = want_rows if scale is None else want_rows * scale

    rows = OPS.token_embedding(ids, weight, scale)
    assert torch.equal(rows.view(torch.int16), want_rows.view(torch.int16))


def test_the_bound_norm_replays_vllms_words_for_every_request(monkeypatch):
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "0")
    monkeypatch.setattr(ir.ops.fused_add_rms_norm, "get_priority", lambda: ["vllm_c"])
    norm, model = RMSNorm.__new__(RMSNorm), DFlash2Qwen3Model.__new__(DFlash2Qwen3Model)
    for module in (norm, model):
        torch.nn.Module.__init__(module)
    norm.weight = torch.nn.Parameter(torch.randn(HIDDEN, device=DEVICE).bfloat16(), requires_grad=False)
    norm.variance_size_override, norm.pass_weight_add = None, True
    norm.variance_epsilon, norm._forward_method = EPSILON, norm.forward_cuda
    model.norm, model.layers = norm, torch.nn.ModuleList()
    dflash.Tp1DraftFinalNorm.bind(SimpleNamespace(model=model))
    assert norm._forward_method.func is dflash.Tp1DraftFinalNorm.forward
    table = torch.randn(BATCH_ROWS, HIDDEN, device=DEVICE).bfloat16()
    residual = torch.empty_like(table)
    ids = torch.arange(BATCH_ROWS, device=DEVICE)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        normalized, sums = norm(OPS.token_embedding(ids, table), residual)

    for has_special_values in (False, True):
        table.normal_()
        residual.normal_()
        if has_special_values:
            special_values = [*SPECIAL_VALUES[:3], -0.0, 0.0, 1.0, -1.0, torch.finfo(torch.bfloat16).tiny]
            table[:BLOCK, 0] = table.new_tensor(special_values)
        ids.copy_(ids.flip(0))
        # vLLM's fused add and norm over each request's rows alone
        want_normalized, want_sums = table[ids], residual.clone()
        for rows, skip in zip(want_normalized.split(BLOCK), want_sums.split(BLOCK), strict=True):
            torch.ops._C.fused_add_rms_norm(rows, skip, norm.weight, EPSILON)
        graph.replay()
        assert torch.equal(sums.view(torch.int16), want_sums.view(torch.int16))
        assert torch.equal(normalized.view(torch.int16), want_normalized.view(torch.int16))


def test_the_bound_swiglu_replays_vllms_rounding_for_every_gate_bit_pattern():
    layer = SiluAndMul.__new__(SiluAndMul)
    torch.nn.Module.__init__(layer)
    layer.op, layer._forward_method = torch.ops._C.silu_and_mul, layer.forward_cuda
    dflash.Tp1DraftSwiGlu.bind(layer)
    assert layer._forward_method.func is dflash.Tp1DraftSwiGlu.forward
    gate = torch.arange(BF16_PATTERNS, device=DEVICE).to(torch.int16).view(torch.bfloat16)
    projections = torch.cat((gate, gate.flip(0))).reshape(1, -1)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        activation = layer(projections)

    # every gate against every other bit pattern, then against one up projection each
    for up_value in (None, 1.0, -0.0, *SPECIAL_VALUES[:3]):
        if up_value is not None:
            projections[:, BF16_PATTERNS:] = up_value
        graph.replay()
        want_activation = layer.forward_cuda(projections)
        assert torch.equal(activation.view(torch.int16), want_activation.view(torch.int16))


@pytest.mark.parametrize("num_rows", [1, BLOCK, 2 * BLOCK + 3])
@pytest.mark.parametrize("has_strides", [False, True])
def test_the_bound_convolution_replays_each_side_without_crossing_requests(num_rows, has_strides):
    group, taps = dflash.Tp1DraftConvolution.GROUP_SIZE, dflash.Tp1DraftConvolution.TAPS
    width = STRIDED_WIDTH if has_strides else HIDDEN
    layer = DFlashGroupedConv.__new__(DFlashGroupedConv)
    torch.nn.Module.__init__(layer)
    layer.block_size, layer.taps, layer.group_size, layer.num_groups = BLOCK, taps, group, width // group
    # a sublayer's input and output convolutions
    layer.base_kernel = torch.nn.Parameter(torch.randn(2, taps, width, device=DEVICE).bfloat16(), False)
    dflash.Tp1DraftConvolution.bind(layer)
    assert "_convolve" in vars(layer)
    hidden = torch.randn(num_rows, width + int(has_strides), device=DEVICE).bfloat16()[:, int(has_strides) :]
    delta = torch.randn(num_rows, 2, taps, width // group, device=DEVICE).bfloat16()
    layer.finish(layer._convolve(hidden, delta[:, 0], 0), delta[:, 1])  # compiles the Triton kernels
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        first = layer._convolve(hidden, delta[:, 0], 0)
        second = layer.finish(first, delta[:, 1])

    for value in (1.0, *SPECIAL_VALUES[:3]):
        hidden.normal_()
        delta.normal_()
        hidden[min(num_rows, BLOCK) - 1, 0] = value
        delta[::BLOCK, :, 1, 0] = torch.nan
        graph.replay()
        want_first = DraftModules.convolution(hidden, delta[:, 0], layer.base_kernel[0])
        want_second = DraftModules.convolution(want_first, delta[:, 1], layer.base_kernel[1])
        torch.testing.assert_close(first, want_first, rtol=0, atol=0, equal_nan=True)
        torch.testing.assert_close(second, want_second, rtol=0, atol=0, equal_nan=True)


@pytest.mark.parametrize(
    "num_rows, query_heads, key_heads, num_scales",
    [(1, 1, 1, 0), (19, 6, 2, 0), (512, 32, 8, 0), (19, 4, 2, 1), (19, 4, 2, 2)],
)
def test_embedded_rows_replay_into_rotated_bf16_or_fp8_heads(num_rows, query_heads, key_heads, num_scales):
    weights = torch.randn(num_rows + 1, (query_heads + 2 * key_heads) * HEAD_WIDTH, device=DEVICE).bfloat16()
    token_ids = torch.arange(num_rows, device=DEVICE, dtype=torch.int32)
    positions = torch.arange(num_rows, device=DEVICE) % POSITIONS
    gains = torch.randn(2, HEAD_WIDTH, device=DEVICE).bfloat16()
    cache = torch.randn(POSITIONS, HEAD_WIDTH, device=DEVICE).bfloat16()
    # the FP8 query's static scale: one for the tensor or one a KV head's query group
    scales = torch.linspace(0.5, 1, num_scales, device=DEVICE) if num_scales else None
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        qkv = OPS.token_embedding(token_ids, weights)
        query, key = OPS.draft_qk_rope.default(qkv, positions, *gains, cache, query_heads, EPSILON, scales)

    special = torch.tensor(SPECIAL_BITS, device=DEVICE, dtype=torch.int16)
    gains[:, : special.numel()].view(torch.int16).copy_(special)
    for value in (0.0, *SPECIAL_VALUES[:3]):
        token_ids.random_(weights.shape[0])
        token_ids[0] = 0
        positions.random_(POSITIONS)
        weights[0, 0] = value
        gains.neg_()
        graph.replay()

        # vLLM's head norms and rotation of the gathered rows, then its static FP8 quantization of the query
        want_qkv = weights.index_select(0, token_ids)
        q, k, _ = want_qkv.view(num_rows, -1, HEAD_WIDTH).split((query_heads, key_heads, key_heads), dim=1)
        want_query, want_key = torch.empty_like(q).flatten(1), torch.empty_like(key)
        vllm_ops.rms_norm(want_query.view_as(q), q, gains[0], EPSILON)
        vllm_ops.rms_norm(want_key.view_as(k), k, gains[1], EPSILON)
        vllm_ops.rotary_embedding(positions, want_query, want_key, HEAD_WIDTH, cache, True)
        if num_scales:
            group_width = -1 if num_scales == 1 else query_heads * HEAD_WIDTH // num_scales
            want_query, _ = vllm_ops.scaled_fp8_quant(want_query, scales, group_shape=(-1, group_width))
        assert torch.equal(qkv.view(torch.int16), want_qkv.view(torch.int16))
        assert torch.equal(query.view(torch.uint8), want_query.view(torch.uint8))
        assert torch.equal(key.view(torch.int16), want_key.view(torch.int16))


@pytest.mark.parametrize("cache_format", ["auto", "fp8_e4m3"])
@pytest.mark.parametrize(
    "is_context, num_rows, layers, heads",
    [(True, 1, 1, 1), (True, 19, 9, 3), (True, 512, 5, 8), (False, 33, 2, 1), (False, 33, 2, 8)],
)
def test_context_and_decoder_heads_replay_into_live_cache_slots(cache_format, is_context, num_rows, layers, heads):
    model = DraftModules.model(num_rows, layers, heads, cache_format)
    binder = dflash.Tp1DraftContext if is_context else dflash.Tp1DraftCache
    binder.bind(SimpleNamespace(model=model))
    positions = torch.zeros(num_rows, dtype=torch.int64, device=DEVICE)
    slots = torch.full((num_rows, 2), -1, dtype=torch.int64, device=DEVICE)[:, -1]
    indices = torch.arange(num_rows, device=DEVICE, dtype=torch.int32)
    # each layer's K and V heads side by side in a row of states
    table = torch.randn(num_rows, layers * 2 * heads * HEAD_WIDTH, device=DEVICE).bfloat16()
    shape = (num_rows, layers, 2, heads, HEAD_WIDTH)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        states = OPS.token_embedding(indices, table)
        if is_context:
            model.precompute_and_store_context_kv(states, positions, slots)
        else:
            for layer, kv in zip(model._attn_layers, states.view(shape).unbind(1), strict=True):
                layer.impl.do_kv_cache_update(layer, *kv.unbind(1), layer.kv_cache, slots)

    special = torch.tensor(SPECIAL_BITS, device=DEVICE, dtype=torch.int16)
    for operand in (table, model._k_norm_weights, model._rope_cos_sin_cache):
        operand[:, : special.numel()].view(torch.int16).copy_(special)
    for scale in (1.0, 0.3, 2.0**-130, torch.inf):
        positions.random_(model._rope_cos_sin_cache.size(0))
        indices.random_(num_rows)
        slots.copy_(torch.randperm(num_rows, device=DEVICE))
        slots[1::2] = -1
        for layer in model._attn_layers:
            layer.kv_cache.fill_(1)
            layer._k_scale.fill_(scale)
            layer._v_scale.fill_(scale)
            layer._v_scale[1:] = 0.75
        graph.replay()

        # vLLM's grouped norm, rotation and cache writer on the same rows, into the same pages
        pages = [layer.kv_cache.clone() for layer in model._attn_layers]
        for layer in model._attn_layers:
            layer.kv_cache.fill_(1)
        want_states, want_slots = table[indices.long()], slots.contiguous()
        if is_context:
            DFlash2Qwen3Model.precompute_and_store_context_kv(model, want_states, positions, want_slots)
        else:
            for layer, kv in zip(model._attn_layers, want_states.view(shape).unbind(1), strict=True):
                key, value = kv.unbind(1)
                FlashAttentionImpl.do_kv_cache_update(layer.impl, layer, key, value, layer.kv_cache, want_slots)
        for page, layer in zip(pages, model._attn_layers, strict=True):
            assert torch.equal(page.view(torch.uint8), layer.kv_cache.view(torch.uint8))


def test_candidates_edge_scores_and_the_walk_replay_as_vllms_kernels_do():
    shape = (REQUESTS, STEPS, CANDIDATES)
    raw_ids = torch.randint(VOCAB, (shape[0] * shape[1], CANDIDATES), dtype=torch.int32, device=DEVICE)
    raw_scores = torch.randn(raw_ids.shape, device=DEVICE)
    hidden = torch.randn(REQUESTS, STEPS, RANK, device=DEVICE).bfloat16()
    anchors = torch.zeros(REQUESTS, BLOCK, dtype=torch.int32, device=DEVICE)[:, 0]  # a request's first token
    selector = CandidateSelector.__new__(CandidateSelector)
    torch.nn.Module.__init__(selector)
    selector.do_not_compile, selector.hidden_projection = True, torch.nn.Identity()
    codebooks = torch.randn(2, VOCAB, RANK, device=DEVICE).bfloat16().unbind()
    selector.predecessor_codebook, selector.successor_codebook = codebooks
    dflash.Tp1DraftSelector.bind(selector)
    vllm_sampler, sampler = (CandidateSampler(*shape, torch.device(DEVICE)) for _ in range(2))
    dflash.Tp1DraftSampler.bind(sampler)
    assert "forward" in vars(selector) and type(sampler) is dflash.Tp1DraftSampler
    positions = torch.arange(REQUESTS * STEPS, device=DEVICE)
    mapping = torch.zeros_like(positions)
    temperature = torch.zeros(REQUESTS, device=DEVICE)
    seeds = torch.zeros(REQUESTS, dtype=torch.int64, device=DEVICE)
    tokens, want_tokens = (torch.empty(shape[:2], dtype=torch.int64, device=DEVICE) for _ in range(2))
    sampling = (REQUESTS, positions, mapping, temperature, seeds)
    selector(raw_ids.long().view(shape), raw_scores.view(shape), hidden, anchors)  # compiles the Triton kernel
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        ids, unary = (candidates.view(shape) for candidates in OPS.finish_draft_candidates(raw_ids, raw_scores))
        scores = selector(ids, unary, hidden, anchors)
        sampler.sample(ids, scores, *sampling, tokens, None, False)

    special = torch.tensor(SCORE_BITS, device=DEVICE, dtype=torch.int32)
    for idle_request in range(2):
        raw_ids.random_(VOCAB)
        raw_scores.normal_()
        raw_scores[0].view(torch.int32).copy_(special.repeat(CANDIDATES // special.numel()))
        hidden.normal_()
        hidden[2, -1, 0] = -torch.inf
        anchors.copy_(torch.arange(REQUESTS, device=DEVICE) * VOCAB - 1)
        # a request without a state slot keeps its row of tokens and scores
        mapping.zero_()
        mapping[idle_request * STEPS] = -1
        for buffer in (tokens, want_tokens, sampler.scores, vllm_sampler.scores):
            buffer.fill_(-1)
        graph.replay()

        # the candidates by the radix order of their score words (negative ones reversed), ties in input order
        words = raw_scores.view(torch.int32).cpu()
        unsigned_words = words.long() & WORD_MASK
        keys = torch.where(words < 0, ~unsigned_words & WORD_MASK, unsigned_words ^ (1 << 31))
        order = keys.argsort(dim=1, descending=True, stable=True)
        assert torch.equal(ids.flatten(0, 1).cpu(), raw_ids.cpu().gather(1, order).long())
        assert torch.equal(unary.flatten(0, 1).view(torch.int32).cpu(), words.gather(1, order))
        # vLLM's edge scores and greedy walk over those candidates
        want_scores = torch.ops.vllm.dflash2_score_edges(*codebooks, ids, unary, hidden, anchors)
        vllm_sampler.sample(ids, want_scores, *sampling, want_tokens, None, False)
        assert torch.equal(scores.view(torch.int32), want_scores.view(torch.int32))
        assert torch.equal(tokens, want_tokens)
        assert torch.equal(sampler.scores.view(torch.int32), vllm_sampler.scores.view(torch.int32))


def test_draft_nvfp4_quantizes_fc_and_mlp_in_place_and_replays_in_cudagraph(monkeypatch):
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    from vllm.model_executor.models.qwen3_dflash2 import DFlash2Qwen3DecoderLayer

    BlackwellTp1Extension.load()
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "0")
    generator = torch.Generator(DEVICE).manual_seed(7)
    # Toy linear modules matching the DFlash2 fc / MLP forward interface: (x) -> (y, None)
    fc_w = (torch.randn(256, 512, generator=generator, device=DEVICE) * 0.1).bfloat16()
    gu_w = (torch.randn(512, 256, generator=generator, device=DEVICE) * 0.1).bfloat16()
    dn_w = (torch.randn(256, 256, generator=generator, device=DEVICE) * 0.1).bfloat16()

    class LinearStandIn(torch.nn.Module):
        def __init__(self, weight: torch.Tensor):
            super().__init__()
            self.weight = torch.nn.Parameter(weight.clone(), requires_grad=False)
            self.quant_method = UnquantizedLinearMethod()
            self.bias = None
            self.skip_bias_add = False

        def forward(self, x: torch.Tensor):
            return self.quant_method.apply(self, x, self.bias), None

    class MlpStandIn(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_up_proj = LinearStandIn(gu_w)
            self.down_proj = LinearStandIn(dn_w)
            self.act_fn = SiluAndMul.__new__(SiluAndMul)
            torch.nn.Module.__init__(self.act_fn)
            self.act_fn.op = torch.ops._C.silu_and_mul
            self.act_fn._forward_method = self.act_fn.forward_cuda

        def forward(self, x: torch.Tensor):
            gate_up, _ = self.gate_up_proj(x)
            out, _ = self.down_proj(self.act_fn(gate_up))
            return out

    layer = DFlash2Qwen3DecoderLayer.__new__(DFlash2Qwen3DecoderLayer)
    torch.nn.Module.__init__(layer)
    layer.mlp = MlpStandIn()
    model = DFlash2Qwen3Model.__new__(DFlash2Qwen3Model)
    torch.nn.Module.__init__(model)
    model.fc = LinearStandIn(fc_w)
    model.layers = torch.nn.ModuleList([layer])

    dflash.Tp1DraftNvfp4.bind(SimpleNamespace(model=model))

    assert isinstance(model.fc.quant_method, dflash.Tp1DraftNvfp4Method) and "weight" not in model.fc._parameters
    assert isinstance(layer.mlp.gate_up_proj.quant_method, dflash.Tp1DraftNvfp4Method)
    assert isinstance(layer.mlp.down_proj.quant_method, dflash.Tp1DraftNvfp4Method)
    assert "forward" in vars(layer.mlp)

    x_fc = torch.randn(64, 512, generator=generator, device=DEVICE).bfloat16()
    # Warmup CuTeDSL before CUDA graph capture and verify bit-identical graph replay
    fc_eager, _ = model.fc(x_fc)
    mlp_eager = layer.mlp(fc_eager)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fc_out, _ = model.fc(x_fc)
        mlp_out = layer.mlp(fc_out)
    graph.replay()
    assert torch.equal(fc_out, fc_eager) and torch.equal(mlp_out, mlp_eager)

    # Exact parity against CUTLASS NVFP4 reference on the same BF16 inputs proves scales, swizzle and fused SwiGLU match
    a_fc, s_fc = vllm_ops.scaled_fp4_quant(x_fc, model.fc.nvfp4_act_gs, backend="cutlass")
    ref_fc = vllm_ops.cutlass_scaled_fp4_mm(
        a_fc, model.fc.nvfp4_w, s_fc, model.fc.nvfp4_ws, model.fc.nvfp4_alpha, torch.bfloat16
    )
    torch.testing.assert_close(fc_out, ref_fc, atol=2e-2, rtol=2e-2)

    gate_up_got, _ = layer.mlp.gate_up_proj(fc_out)
    # swiglu_quant_tp1 computes FP32 SiLU*up directly (unlike vLLM's silu_and_mul which rounds SiLU to BF16 first);
    # verify its BF16 activation against FP64 reference and its fused NVFP4 output against CUTLASS on that activation
    ref_act, _ = OPS.swiglu_quant_tp1(gate_up_got, ActivationFormat.BF16.value)
    gate_f64, up_f64 = gate_up_got.double().chunk(2, dim=-1)
    want_act = (gate_f64 * gate_f64.sigmoid() * up_f64).bfloat16()
    torch.testing.assert_close(ref_act, want_act, atol=2e-2, rtol=2e-2)
    a_dn, s_dn = vllm_ops.scaled_fp4_quant(ref_act, layer.mlp.down_proj.nvfp4_act_gs, backend="cutlass")
    ref_mlp = vllm_ops.cutlass_scaled_fp4_mm(
        a_dn,
        layer.mlp.down_proj.nvfp4_w,
        s_dn,
        layer.mlp.down_proj.nvfp4_ws,
        layer.mlp.down_proj.nvfp4_alpha,
        torch.bfloat16,
    )
    torch.testing.assert_close(mlp_out, ref_mlp, atol=2e-2, rtol=2e-2)

    want_fc = x_fc.float() @ fc_w.float().t()
    fc_rel = (fc_out.float() - want_fc).norm() / want_fc.norm()
    assert fc_rel < 0.18, fc_rel.item()
    want_gu = fc_out.float() @ gu_w.float().t()
    want_gate, want_up = want_gu.chunk(2, dim=-1)
    want_mlp = (want_gate * want_gate.sigmoid() * want_up) @ dn_w.float().t()
    mlp_rel = (mlp_out.float() - want_mlp).norm() / want_mlp.norm()
    assert mlp_rel < 0.25, mlp_rel.item()
