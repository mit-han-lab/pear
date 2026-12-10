import types

import pytest
import torch
from vllm import _custom_ops as vllm_ops
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.quantization.utils.nvfp4_utils import swizzle_blockscale
from vllm.model_executor.layers.quantization.utils.quant_utils import kFp8StaticTensorSym
from vllm.platforms import current_platform

from pear.models.qwen3_5.deploy.blackwell.batched.extension import ActivationFormat, BlackwellTp1Extension, NormQuantOps
from pear.models.qwen3_5.deploy.blackwell.batched.fp8_gemm import Fp8Gemm, Fp8LinearKernel
from pear.models.qwen3_5.deploy.blackwell.batched.gemm import Tp1GemmTableLinearMethod
from pear.models.qwen3_5.deploy.blackwell.batched.norm_quant import Tp1CutlassNormKernel, Tp1Nvfp4Head
from pear.models.qwen3_5.gpu_generation import GpuGeneration

# the TP=1 kernels' own tests run on the GPUs whose backends select them
pytestmark = pytest.mark.skipif(
    not GpuGeneration.DATACENTER_BLACKWELL.includes(current_platform.get_device_capability()),
    reason="the datacenter Blackwell TP=1 kernels",
)

DEVICE = "cuda"
HIDDEN = Tp1CutlassNormKernel.HIDDEN  # the model's hidden size, K of its input projections
INTERMEDIATE = Tp1CutlassNormKernel.INTERMEDIATE  # the MLP's channels in each half of the gate and up projection
HEAD = 256  # the attention layers' head size
EPS = 1e-6  # the norms' epsilon
WEIGHT_SCALE = 0.05  # the random weights' scale
BF16_ULP = 2**-7  # a bf16 value's last mantissa bit, relative to its exponent
E4M3_ULP = 2**-3  # an e4m3 value's last mantissa bit, relative to its exponent
E4M3_MIN_EXPONENT = -6  # the exponent of e4m3's smallest normal value, whose spacing its subnormals keep
E4M3_MAX = torch.finfo(torch.float8_e4m3fn).max  # where the kernels' e4m3 codes saturate
ACCUMULATION_TOLERANCE = 1e-5  # the fp32 arithmetic's error, relative to the magnitude it adds up
STREAM_CANDIDATE, STREAM_MAX_ROWS = -1, 512  # kStreamCandidate of csrc/gemm_lt.cpp, kMaxTokens of csrc/stream_gemm.cu
REPLAYS = 2  # replays of a captured graph, each on new inputs
# N of the TP1 projections the stream GEMM serves: the attention's qkv, the GDN's merged qkvzba (a last tile past N)
# and its ba
STORE_COLUMNS = (14336, 16480, 96)
# rows of x: decode, the verify steps' rows, one CTA and CTA pairs (from 65 rows), two token tiles (past 256 rows)
STORE_ROWS = (1, 8, 64, 65, 256, 300, STREAM_MAX_ROWS)
# csrc/stream_gemm.cu's two-wave grid: CTA pairs run the first SM wave's weight tiles in TOKEN_TILES token tiles
# and the weight tiles past that wave in more, narrower token tiles
WEIGHT_ROWS, PAIR_CTAS, TOKEN_TILES = 128, 2, 2  # kRows, kPairCtas and StreamGemm::kTokenTiles
TWO_WAVE_ROWS = (257, 300, STREAM_MAX_ROWS)  # rows of x a two-wave grid serves: past one token tile, ragged, the cap
FP8_INPUT_SHAPES = ((14336, HIDDEN), (16384, HIDDEN))  # N, K of the attention's qkv and of the GDN's qkvz projection
# a step's rows on the FP8 kernel's routes: single CTAs, a verify step's direct stores, alone and paired, prefill pairs
FP8_ROUTE_ROWS = (1, 16, 96, 384, 8512, 16384)
FP8_MAX_CODE = 4  # |x| and |w| at most: every partial sum is an integer that fp32 holds
FP8_WEIGHT_SCALE = 0.25  # the FP8 layer's weight scale
FP8_ACTIVATION_SCALES = (0.5, float("nan"), 1.0)  # the packet's scale at each replay
# NVFP4 shapes (M, N, K): single-CTA splits, paired tiles and several persistent iterations with an incomplete tile
NVFP4_SHAPES = ((1, 257, 1088), (128, 513, 832), (256, 519, 1280), (513, 19584, 832))
ONE_PAIR, TWO_PAIR = 0x22, 0x44  # a byte's two E2M1 nibbles of 1, and of 2
GLOBAL_SCALE = 1.0031  # exposes a bf16 rounding ahead of the global dequantization
VOCAB, VOCAB_WIDTH = 127, 256  # the head's logits (one padded weight row past them) and its hidden channels
VOCAB_ROWS = (1, 64, 127, 512)  # hidden rows of a decode step, a verify step, a ragged one and the widest
NORM_ROWS = (1, 8, 17, 129)  # a row cluster's rows, its last, then single blocks within and past a scale atom
SWIGLU_ROWS = (1, 64, 65, 129)  # the three group layouts and a row past a scale atom
FP8_SCALE = 0.5  # a static FP8 input scale, a divisor
NVFP4_GAIN, SWIGLU_SEED = 17.0, 193  # an NVFP4 global scale, a multiplier, and the gate and up projections' seed
GATE_SCALES = (0.017, 0.5, 2.0)  # the output projection's input scale at each replay
WARP = 32  # lanes of a warp: a scale atom stores its rows' low five bits ahead of the high two
ROTARY_ROWS, PAGE = 8, 64  # the rotary writer's tokens, and a cache page's


class Fp64:
    """The kernels' FP64 references and the bounds of one correct rounding of them."""

    @staticmethod
    def product(x: torch.Tensor, w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """x @ w^T in fp64 and the sum of |x w| each entry adds up, the scale of the fp32 accumulation's error."""
        return x.double() @ w.double().t(), x.double().abs() @ w.double().abs().t()

    @staticmethod
    def bf16_errors(out: torch.Tensor, want: torch.Tensor, magnitude: torch.Tensor) -> torch.Tensor:
        """Each row's largest error against want, in half a bf16 ulp plus the fp32 arithmetic's error."""
        ulp = want.abs().clamp_min(1e-30).log2().floor().exp2() * BF16_ULP
        return ((out.double() - want).abs() / (0.5 * ulp + ACCUMULATION_TOLERANCE * magnitude)).amax(dim=-1)

    @staticmethod
    def e4m3_errors(codes: torch.Tensor, want: torch.Tensor, scale: float) -> torch.Tensor:
        """Each row's largest error of the codes against a bf16 rounding of want over scale, in half an e4m3 step."""
        quotient = (want / scale).clamp(-E4M3_MAX, E4M3_MAX)
        step = quotient.abs().clamp_min(1e-30).log2().floor().clamp_min(E4M3_MIN_EXPONENT).exp2() * E4M3_ULP
        bf16_ulp = want.abs().clamp_min(1e-30).log2().floor().exp2() * BF16_ULP
        bound = 0.5 * step + 0.5 * bf16_ulp / scale + ACCUMULATION_TOLERANCE * quotient.abs()
        return ((codes.double() - quotient).abs() / bound).amax(dim=-1)


class StreamProduct:
    """lt_mm on a table row (M, N, K, -1): the stream GEMM's x @ w^T, with the shapes it set to that candidate."""

    def __init__(self):
        self.ops = torch.ops.pear_deploy_blackwell_tp1
        self.shapes = set()

    def __call__(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        self.shapes.add((x.shape[0], w.shape[0], x.shape[1]))
        self.ops.lt_set(x.shape[0], w.shape[0], x.shape[1], STREAM_CANDIDATE)
        return self.ops.lt_mm(x, w)

    def restore(self) -> None:
        """Put every shape it set back on cuBLASLt's default candidate."""
        for shape in self.shapes:
            self.ops.lt_set(*shape, Tp1GemmTableLinearMethod.DEFAULT_CANDIDATE)

    @staticmethod
    def operands(M: int, N: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Random bf16 x [M, HIDDEN] and w [N, HIDDEN] of the given seed."""
        generator = torch.Generator(DEVICE).manual_seed(seed)
        w = (torch.randn(N, HIDDEN, generator=generator, device=DEVICE) * WEIGHT_SCALE).bfloat16()
        return torch.randn(M, HIDDEN, generator=generator, device=DEVICE).bfloat16(), w


class Nvfp4Operand:
    """A packed NVFP4 operand whose codes and group scales follow its row and K coordinates."""

    @staticmethod
    def of(rows: int, k: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Packed codes [rows, k / 2], their group scales and the values both unpack to."""
        row = torch.arange(rows, device=DEVICE)[:, None]
        byte = torch.arange(k // 2, device=DEVICE)[None, :]
        # a three-byte period makes adjacent K panels differ
        has_two = (row + byte) % 3 == 0
        codes = torch.where(has_two, TWO_PAIR, ONE_PAIR).byte()
        group = NormQuantOps.NVFP4_GROUP
        scales = (1 + (row + torch.arange(k // group, device=DEVICE)[None, :]) % 4).to(torch.float8_e4m3fn)
        values = (1 + has_two).repeat_interleave(2, dim=1) * scales.float().repeat_interleave(group, dim=1)
        return codes, scales, values


class CutlassPacking:
    """vLLM's CUTLASS NVFP4 converter, the reference of the fused kernels' packed codes and live group scales."""

    @staticmethod
    def matches(codes, group_scales, activation, gain) -> bool:
        """Whether the codes and live group scales are the converter's of the kernel's own bf16 activation."""
        want_codes, want_scales = vllm_ops.scaled_fp4_quant(activation, gain, backend="cutlass")
        rows, columns = activation.shape[0], activation.shape[1] // NormQuantOps.NVFP4_GROUP
        atom = (WARP, NormQuantOps.SCALE_ATOM_ROWS // WARP, NormQuantOps.SCALE_ATOM_GROUPS)
        live_scales = [
            scales.view(torch.uint8).view(-1, columns // atom[-1], *atom).permute(0, 3, 2, 1, 4).reshape(-1, columns)
            for scales in (group_scales, want_scales)
        ]

        return torch.equal(codes, want_codes) and torch.equal(live_scales[0][:rows], live_scales[1][:rows])


@pytest.fixture
def stream_product():
    """lt_mm with x's shape set to the stream candidate, each shape back on cuBLASLt's default afterwards."""
    BlackwellTp1Extension.load()
    product = StreamProduct()

    yield product

    product.restore()


@pytest.mark.parametrize("N", STORE_COLUMNS)
def test_the_stream_gemm_s_product_is_within_a_bf16_rounding_of_fp64(stream_product, N):
    x_all, w = StreamProduct.operands(STREAM_MAX_ROWS, N, N)

    for M in STORE_ROWS:
        out = stream_product(x_all[:M], w)
        assert out.dtype == torch.bfloat16 and Fp64.bf16_errors(out, *Fp64.product(x_all[:M], w)).max() <= 1, M


@pytest.mark.parametrize("remainder_tiles", (3, 4))
def test_a_two_wave_launch_rounds_each_row_once_and_replays_a_non_finite_input_apart(stream_product, remainder_tiles):
    # N whose weight tiles past the first SM wave of CTA pairs run in remainder_tiles token tiles each
    sm_count = torch.cuda.get_device_properties(DEVICE).multi_processor_count
    wave_pairs = sm_count // (TOKEN_TILES * PAIR_CTAS) + sm_count // (remainder_tiles * PAIR_CTAS)
    N = wave_pairs * PAIR_CTAS * WEIGHT_ROWS
    x_all, w = StreamProduct.operands(STREAM_MAX_ROWS, N, remainder_tiles)
    kernel = f"stream_gemm_kernel_partitioned<{TOKEN_TILES}, {remainder_tiles}>"  # as the profiler lists it

    for M in TWO_WAVE_ROWS:
        x = x_all[:M]
        stream_product(x, w)
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as profile:
            out = stream_product(x, w)
            torch.cuda.synchronize()

        assert any(kernel in event.name for event in profile.events() if event.device_type.name == "CUDA"), M
        assert Fp64.bf16_errors(out, *Fp64.product(x, w)).max().item() <= 1, M
        for row in (0, M - 1):
            assert torch.equal(stream_product(x[row : row + 1], w), out[row : row + 1]), (M, row)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        poisoned_product = torch.ops.pear_deploy_blackwell_tp1.lt_mm(x_all, w)
    # the last row and weight row: the last token tile, and a weight tile of the second wave
    x_all[-1, 0], w[-1, 0] = float("nan"), float("inf")
    graph.replay()

    assert poisoned_product[-1].isnan().all() and not poisoned_product[:, -1].isfinite().any()
    assert torch.equal(poisoned_product[:-1, :-1], out[:-1, :-1])


@pytest.mark.skipif(
    not GpuGeneration.BLACKWELL_ULTRA.includes(current_platform.get_device_capability()),
    reason="the native FP8 projection is SM 10.3's",
)
@pytest.mark.parametrize("rows", FP8_ROUTE_ROWS)
@pytest.mark.parametrize("shape", FP8_INPUT_SHAPES)
def test_an_exact_packet_replays_the_fp64_product_at_its_live_scale(shape, rows):
    BlackwellTp1Extension.load()
    channels, depth = shape
    generator = torch.Generator(DEVICE).manual_seed(rows + channels)
    weight, x = (
        torch.randint(
            -FP8_MAX_CODE, FP8_MAX_CODE + 1, (count, depth), generator=generator, device=DEVICE, dtype=torch.int8
        ).to(torch.float8_e4m3fn)
        for count in (channels, rows)
    )
    key, names = kFp8StaticTensorSym, ("weight", "weight_scale")
    config = types.SimpleNamespace(weight_shape=shape, weight_quant_key=key, out_dtype=torch.bfloat16)
    kernel = types.SimpleNamespace(config=config, layer_param_names=names, input_quant_key=lambda: key)
    adapter = Fp8LinearKernel(Fp8Gemm(DEVICE, [(rows, channels, depth, Fp8Gemm.NATIVE_BACKEND)]), kernel)
    layer = types.SimpleNamespace(weight=weight.T, weight_scale=torch.full((1,), FP8_WEIGHT_SCALE, device=DEVICE))
    packet = QuantizedActivation(x, torch.ones_like(layer.weight_scale), torch.bfloat16, x.shape, key)
    sums = x.double() @ weight.double().t()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        product = adapter.apply_weights(layer, packet)

    assert adapter.plans[(rows, channels, depth)].backend == Fp8Gemm.NATIVE_BACKEND
    for activation_scale in FP8_ACTIVATION_SCALES:
        packet.scale.fill_(activation_scale)
        graph.replay()
        want = (sums * (activation_scale * FP8_WEIGHT_SCALE)).bfloat16()
        torch.testing.assert_close(product, want, rtol=0, atol=0, equal_nan=True)


@pytest.mark.parametrize("shape", NVFP4_SHAPES)
def test_every_nvfp4_output_is_the_unpacked_fp64_dot(shape):
    BlackwellTp1Extension.load()
    ops = torch.ops.pear_deploy_blackwell_tp1
    m, n, k = shape
    x, x_scales, x_values = Nvfp4Operand.of(m, k)
    w, w_scales, w_values = Nvfp4Operand.of(n, k)
    alpha = torch.tensor([GLOBAL_SCALE], device=DEVICE)
    args = (x, w, *(swizzle_blockscale(scales).view(torch.uint8) for scales in (x_scales, w_scales)), alpha)
    dot = (x_values.double() @ w_values.double().T).float()
    output = torch.empty((m, n), dtype=torch.bfloat16, device=DEVICE)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        ops.nvfp4_gemm_out(*args, output)
    graph.replay()

    torch.testing.assert_close(ops.nvfp4_gemm(*args), dot * alpha, rtol=0, atol=0)
    torch.testing.assert_close(output, (dot * alpha).bfloat16(), rtol=0, atol=0)
    # CUTLASS's summation order adds the same exact sums, which a unit scale leaves to one bf16 rounding
    ordered_product = ops.nvfp4_cutlass_gemm(*args[:-1], torch.ones_like(alpha))
    torch.testing.assert_close(ordered_product, dot.bfloat16(), rtol=0, atol=0)


@pytest.mark.parametrize("rows", VOCAB_ROWS)
def test_the_head_replays_fp32_logits_at_the_current_global_scale(rows):
    BlackwellTp1Extension.load()
    weights = torch.full((VOCAB + 1, VOCAB_WIDTH // 2), ONE_PAIR, dtype=torch.uint8, device=DEVICE)
    scales = weights.new_ones((weights.shape[0], VOCAB_WIDTH // NormQuantOps.NVFP4_GROUP), dtype=torch.float8_e4m3fn)
    alpha = torch.full((1,), GLOBAL_SCALE, device=DEVICE)
    head = types.SimpleNamespace(weight=weights, weight_scale=swizzle_blockscale(scales), alpha=alpha)
    head.input_global_scale_inv, head.output_size_per_partition = torch.ones_like(alpha), VOCAB
    # each group's maximum is six, E2M1's largest value: the quantizer's codes are six at a block scale of one
    hidden_states = torch.full((rows, 2, VOCAB_WIDTH), 6.0, dtype=torch.bfloat16, device=DEVICE)[:, :1]
    bias = torch.arange(VOCAB, device=DEVICE, dtype=torch.float32)
    Tp1Nvfp4Head.project(head, hidden_states, bias)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        logits = Tp1Nvfp4Head.project(head, hidden_states, bias)

    for sign, scale in ((1, GLOBAL_SCALE), (-1, GLOBAL_SCALE), (1, float("inf")), (1, float("nan"))):
        hidden_states.fill_(sign * 6)
        alpha.fill_(scale)
        graph.replay()
        want = (alpha.double() * (sign * 6 * VOCAB_WIDTH)).float() + bias
        torch.testing.assert_close(logits, want.expand(rows, 1, -1), rtol=0, atol=0, equal_nan=True)


@pytest.mark.parametrize("residual_dtype", (torch.float32, torch.bfloat16))
@pytest.mark.parametrize("rows", NORM_ROWS)
def test_the_norm_replays_within_a_rounding_of_fp64_in_each_format(rows, residual_dtype):
    BlackwellTp1Extension.load()
    ops = torch.ops.pear_deploy_blackwell_tp1
    generator = torch.Generator(DEVICE).manual_seed(rows)
    x = torch.randn(rows, HIDDEN, generator=generator, device=DEVICE).bfloat16()
    residual = torch.randn(rows, HIDDEN, generator=generator, device=DEVICE).to(residual_dtype)
    weight = (torch.randn(HIDDEN, generator=generator, device=DEVICE) * WEIGHT_SCALE).bfloat16()
    scale, gain = (torch.full((1,), value, device=DEVICE) for value in (FP8_SCALE, NVFP4_GAIN))
    args = (x, residual, weight, EPS)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        activation, skip, _ = ops.norm_quant_tp1(*args, ActivationFormat.BF16.value)
        codes, _, _ = ops.norm_quant_tp1(*args, ActivationFormat.FP8.value, scale)
        packed_codes, _, group_scales = ops.norm_quant_tp1(*args, ActivationFormat.CUTLASS_NVFP4.value, gain)

    for _ in range(REPLAYS):
        x.normal_(generator=generator)
        residual.normal_(generator=generator)
        graph.replay()
        stream = x.double() + residual.double()
        want = stream * (stream.square().mean(-1, keepdim=True) + EPS).rsqrt() * (1 + weight.double())
        assert Fp64.bf16_errors(activation, want, want.abs()).max().item() <= 1
        assert torch.equal(skip, stream.to(residual_dtype))
        assert Fp64.e4m3_errors(codes, want, FP8_SCALE).max().item() <= 1
        assert CutlassPacking.matches(packed_codes, group_scales, activation, gain)


@pytest.mark.parametrize("activation_format", (ActivationFormat.NVFP4, ActivationFormat.CUTLASS_NVFP4))
@pytest.mark.parametrize("rows", SWIGLU_ROWS)
def test_the_swiglu_replays_within_a_rounding_of_fp64_and_packs_it(rows, activation_format):
    BlackwellTp1Extension.load()
    ops = torch.ops.pear_deploy_blackwell_tp1
    generator = torch.Generator(DEVICE).manual_seed(SWIGLU_SEED)
    gate_up = torch.randint(-8, 9, (rows, 2 * INTERMEDIATE), generator=generator, device=DEVICE).bfloat16()
    gain = torch.full((1,), NVFP4_GAIN, device=DEVICE)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        activation, _ = ops.swiglu_quant_tp1(gate_up, ActivationFormat.BF16.value)
        packed_codes, group_scales = ops.swiglu_quant_tp1(gate_up, activation_format.value, gain)

    for sign in (1, -1):
        gate_up.mul_(sign)
        graph.replay()
        gate, up = gate_up.double().chunk(2, dim=-1)
        want = gate * gate.sigmoid() * up
        assert Fp64.bf16_errors(activation, want, want.abs()).max().item() <= 1
        assert CutlassPacking.matches(packed_codes, group_scales, activation, gain)


@pytest.mark.parametrize("has_heads", (True, False))
def test_the_output_gate_replays_the_fp64_gate_in_bf16_and_at_the_live_fp8_scale(has_heads):
    BlackwellTp1Extension.load()
    ops = torch.ops.pear_deploy_blackwell_tp1
    generator = torch.Generator(DEVICE).manual_seed(int(has_heads))
    x = (torch.randn(HEAD // 2, 2 * HEAD, generator=generator, device=DEVICE) * 2).bfloat16()
    # the gates beside their queries in the packed projection's heads, or a strided row of them
    projection = torch.randn(x.shape[0], 2, 2 * HEAD, generator=generator, device=DEVICE).bfloat16()
    gate = projection[:, :, HEAD:] if has_heads else projection.flatten(1)[:, : x.shape[1]]
    scale = torch.ones(1, device=DEVICE)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        gate_output = ops.output_gate(x, gate)
        codes = ops.output_gate(x, gate, scale)

    for value in GATE_SCALES:
        scale.fill_(value)
        gate.neg_()
        graph.replay()
        want = x.double() * gate.reshape_as(x).double().sigmoid()
        assert Fp64.bf16_errors(gate_output, want, want.abs()).max().item() <= 1
        assert Fp64.e4m3_errors(codes, want, value).max().item() <= 1


@pytest.mark.parametrize("rotary_half", (32, 5, 48))
@pytest.mark.parametrize("dtype", (torch.bfloat16, torch.float8_e4m3fn))
def test_the_rotary_writer_turns_each_pair_and_writes_its_token_s_cache_slot(rotary_half, dtype):
    BlackwellTp1Extension.load()
    rows = ROTARY_ROWS
    # q, its gate, k and v: unit projections have a unit norm, and a quarter turn exchanges the rotary partners
    projections = torch.ones(rows, 4, HEAD, device=DEVICE, dtype=torch.bfloat16)
    projections[:, :, rotary_half : 2 * rotary_half] = -1
    projections[:, 1] = projections[:, -1] = torch.arange(rows, device=DEVICE)[:, None]
    projections[-1, -1, 0] = float("inf")
    weights = torch.zeros(HEAD, device=DEVICE, dtype=torch.bfloat16)
    trig = torch.cat([torch.full((1, rotary_half), value, device=DEVICE) for value in (0.0, 1.0)], dim=1)
    positions = torch.zeros(rows, device=DEVICE, dtype=torch.long)
    # the first token has no slot, the others' are in reverse, and an FP8 page's values saturate
    slots = torch.arange(rows - 1, -1, -1, device=DEVICE)
    slots[0] = -1
    cache = torch.zeros(1, 1, PAGE, 2 * HEAD, dtype=dtype, device=DEVICE)
    query = torch.empty(rows, 1, HEAD, device=DEVICE, dtype=dtype)
    gate = torch.empty_like(query, dtype=torch.bfloat16)

    torch.ops.pear_deploy_blackwell_tp1.rope_kv_write(
        projections.flatten(1), weights, weights, trig, positions, slots, cache, query, gate, EPS, 0, 0
    )

    limit = E4M3_MAX if dtype == torch.float8_e4m3fn else torch.inf
    values = projections[1:, -1].flip((0,)).double().clamp(max=limit)
    assert (query.double() == 1).all() and torch.equal(gate[:, 0], projections[:, 1])
    assert (cache[0, 0, : rows - 1, :HEAD].double() == 1).all() and (cache[0, 0, rows - 1 :].double() == 0).all()
    assert torch.equal(cache[0, 0, : rows - 1, HEAD:].double(), values)
