import inspect
import json
import re
import types
from contextlib import nullcontext
from pathlib import Path

import pytest
import torch
from vllm.model_executor.kernels.linear.nvfp4.cutlass import CutlassNvFp4LinearKernel
from vllm.model_executor.kernels.linear.nvfp4.flashinfer import FlashInferCuteDslNvFp4LinearKernel
from vllm.model_executor.kernels.linear.scaled_mm.flashinfer import FlashInferFP8ScaledMMLinearKernel
from vllm.model_executor.layers.fusion.quant_activation import expose_input_quant_key
from vllm.model_executor.layers.quantization.modelopt import ModelOptLinearMethod
from vllm.model_executor.layers.quantization.utils.quant_utils import kFp8StaticTensorSym, kNvfp4Dynamic, kNvfp4Static

from pear.models.qwen3_5.deploy.blackwell.batched import extension
from pear.models.qwen3_5.deploy.blackwell.batched.extension import ActivationFormat, NormQuantOps
from pear.models.qwen3_5.deploy.blackwell.batched.fp8_gemm import Fp8Gemm, Fp8LinearKernel
from pear.models.qwen3_5.deploy.blackwell.batched.gemm import Tp1GemmTableLinearMethod
from pear.models.qwen3_5.deploy.blackwell.batched.norm_quant import (
    LinearInput,
    Tp1CuteDslNormKernel,
    Tp1CutlassNormKernel,
    Tp1Nvfp4Head,
    Tp1Qwen3_5Attention,
)
from pear.models.qwen3_5.rollout.attention import Qwen3_5RolloutAttention
from pear.models.qwen3_5.rollout.blackwell.gemm import GemmTableLinearMethod

STREAM_CANDIDATE = -1  # kStreamCandidate of csrc/gemm_lt.cpp: the table's candidate for the stream GEMM
EVERY_M = Tp1GemmTableLinearMethod.EVERY_M  # the M of a table row for every batch width
# rows of a stand-in TP1 table: an exact row ahead of the every-M stream row of its shape, and an every-M cuBLASLt row
EVERY_M_ROWS = [[8, 14336, 5120, 3], [EVERY_M, 14336, 5120, STREAM_CANDIDATE], [EVERY_M, 34816, 5120, 2]]
PREFILL_ROWS = (513, 1031, 16384)  # past a verify step's widest: the first, a partial tile, a whole step
SHAPE = (8, 32, 128)  # M, N and K of an FP8 projection every backend serves
# the table's preference for a shape, the device, an operator of torch.ops the process lacks, the weight's N and K,
# then the backend of the shape's plan: the native kernel on SM 10.3 for a K in whole tiles, else the first of the
# preference and the two fallbacks, the library ahead of the native kernel, that the shape's alignment allows
FP8_SELECTIONS = (
    ("tcgen05", (10, 3), None, 32, 128, "tcgen05"),
    ("tcgen05", (10, 3), "pear_deploy_blackwell_tp1.fp8_mm", 32, 128, "cublaslt"),
    ("tcgen05", (10, 0), None, 32, 128, "cublaslt"),
    ("tcgen05", (10, 3), None, 32, 144, "cublaslt"),
    (("cutlass", "tcgen05"), (10, 3), None, 32, 128, "cutlass"),
    ("cutlass", (10, 3), "_C.cutlass_scaled_mm", 32, 128, "cublaslt"),
    ("cublaslt", (10, 3), None, 17, 128, "tcgen05"),
    ("cublaslt", (10, 3), "pear_deploy_blackwell_tp1.fp8_mm", 17, 128, None),
)
GATE_UP = (2 * Tp1CutlassNormKernel.INTERMEDIATE, Tp1CutlassNormKernel.HIDDEN)  # N, K of the gate and up projection
NATIVE_ROWS = {GATE_UP: (8,)}  # a stand-in table of the CuTe DSL router: one batch's rows of the projection
# the kernel vLLM loaded, batch invariance and the CuTe DSL router's native rows, then the kernel bound
NVFP4_BINDINGS = (
    (CutlassNvFp4LinearKernel, True, {}, Tp1CutlassNormKernel),
    (FlashInferCuteDslNvFp4LinearKernel, False, NATIVE_ROWS, Tp1CuteDslNormKernel),
    (FlashInferCuteDslNvFp4LinearKernel, True, NATIVE_ROWS, FlashInferCuteDslNvFp4LinearKernel),
    (FlashInferCuteDslNvFp4LinearKernel, False, {}, FlashInferCuteDslNvFp4LinearKernel),
)
# the head's dtype, its K and whether a CUTLASS kernel packed its weights, then whether it takes the FP32 projection
NVFP4_HEADS = (
    (torch.float32, Tp1Nvfp4Head.K_STEP, True, True),
    (torch.float32, Tp1Nvfp4Head.K_STEP, False, True),
    (torch.bfloat16, Tp1Nvfp4Head.K_STEP, True, False),
    (torch.float32, Tp1Nvfp4Head.K_STEP + 1, True, False),
)
FAKE_SOURCES = ("norm_quant_tp1.cu", "swiglu_quant_tp1.cu")  # the kernel sources that declare the faked ops' schemas
ROWS, WIDTH, PARTS = 3, 64, 2  # a norm step's rows, a hidden width in whole NVFP4 groups, split-K partial sums
SCALE_SHAPE = (NormQuantOps.SCALE_ATOM_ROWS, NormQuantOps.SCALE_ATOM_GROUPS)  # ROWS and WIDTH in whole scale atoms
# the format and whether the layer has a static scale, then the activation's dtype and columns and its scales
ACTIVATIONS = (
    (ActivationFormat.BF16, False, torch.bfloat16, WIDTH, None),
    (ActivationFormat.FP8, True, torch.float8_e4m3fn, WIDTH, None),
    (ActivationFormat.FP8, False, torch.float8_e4m3fn, WIDTH, ((ROWS, 1), torch.float32)),
    (ActivationFormat.NVFP4, True, torch.uint8, WIDTH // 2, (SCALE_SHAPE, torch.uint8)),
    (ActivationFormat.CUTLASS_NVFP4, True, torch.uint8, WIDTH // 2, (SCALE_SHAPE, torch.uint8)),
)
EPS = 1e-6  # the norms' epsilon
RESIDUAL_DTYPES = (torch.bfloat16, torch.float32)  # the residual stream's storage dtypes


class Calls:
    """A stand-in callable that keeps each call's arguments and gives one result."""

    def __init__(self, result: object = None) -> None:
        self.result = result
        self.arguments = []

    def __call__(self, *arguments: object) -> object:
        self.arguments.append(arguments)
        return self.result


class QueryKeyProjection:
    """A full attention layer's q / k projection without vLLM's constructor, its Triton kernel's launches kept."""

    TOKENS = 3  # rows of the projected batch
    HEADS = 4  # q heads
    KV_HEADS = 2  # k and v heads
    HEAD = 8  # channels of a head
    ROTARY = 4  # of them rotated

    def __init__(self, monkeypatch, layer_cls: type) -> None:
        self.layer = layer_cls.__new__(layer_cls)
        torch.nn.Module.__init__(self.layer)
        norm = types.SimpleNamespace(weight=torch.zeros(self.HEAD, dtype=torch.bfloat16), variance_epsilon=EPS)
        rope = types.SimpleNamespace(cos_sin_cache=torch.zeros(1), rotary_dim=self.ROTARY, mrope_section=(2, 1, 1))
        vars(self.layer).update(
            q_size=self.HEADS * self.HEAD,
            kv_size=self.KV_HEADS * self.HEAD,
            num_heads=self.HEADS,
            num_kv_heads=self.KV_HEADS,
            head_dim=self.HEAD,
            q_norm=norm,
            k_norm=norm,
            rotary_emb=rope,
        )
        # a row is [q | gate] per q head, then k, then v
        self.qkv = torch.zeros(self.TOKENS, 2 * (self.HEADS + self.KV_HEADS) * self.HEAD, dtype=torch.bfloat16)
        self.positions = torch.zeros(3, self.TOKENS, dtype=torch.int64)
        self.launches = []
        if hasattr(layer_cls, "_qk_norm_rope_gate_kernel"):
            monkeypatch.setattr(layer_cls, "_qk_norm_rope_gate_kernel", self)
        else:
            import pear.models.qwen3_5.rollout.attention as rollout_attention

            monkeypatch.setattr(rollout_attention, "_qk_norm_rope_gate_kernel", self)

    def __getitem__(self, grid: tuple[int, int]):
        return lambda *operands, **options: self.launches.append((grid, operands, options))

    def project(self, *arguments: object) -> tuple:
        """The projection's q, k, v and gate, and its one launch's operands and options."""
        outputs = self.layer._project_qkv_gate(self.qkv, self.positions, *arguments)
        ((grid, operands, options),) = self.launches
        assert grid == (self.TOKENS, self.HEADS + self.KV_HEADS)

        return *outputs, operands, options


class TableChoice:
    """The candidate csrc/gemm_lt.cpp's lt_mm takes for a shape once a table's rows are set in order."""

    @staticmethod
    def of(rows: list[list[int]], M: int, N: int, K: int) -> int:
        """The candidate of x [M, K] @ w [N, K]^T: its exact row's, else its every-M row's, else the default."""
        choices = {(m, n, k): candidate for m, n, k, candidate in rows}
        return choices.get((M, N, K), choices.get((EVERY_M, N, K), Tp1GemmTableLinearMethod.DEFAULT_CANDIDATE))


class LoadedFp8Kernel:
    """vLLM's FlashInfer FP8 kernel as ModelOpt loads it for a static tensorwise projection."""

    @staticmethod
    def of(weight_shape: tuple[int, int]) -> FlashInferFP8ScaledMMLinearKernel:
        """The kernel of a projection [N, K], its own GEMM recorded."""
        kernel = FlashInferFP8ScaledMMLinearKernel.__new__(FlashInferFP8ScaledMMLinearKernel)
        kernel.layer_param_names = ("weight", "weight_scale", "input_scale", "input_scale_ub")
        key = kFp8StaticTensorSym
        kernel.config = types.SimpleNamespace(
            weight_shape=weight_shape, weight_quant_key=key, activation_quant_key=key, out_dtype=torch.bfloat16
        )
        kernel.apply_weights = Calls(result=object())

        return kernel


class ModelOptHead:
    """A ModelOpt NVFP4 vocabulary head and the logits processor that projects through it."""

    @staticmethod
    def of(head_dtype: torch.dtype, depth: int, has_cutlass_kernel: bool) -> tuple:
        """The head of depth input channels, with a CUTLASS kernel or another, and its processor of head_dtype."""
        method = ModelOptLinearMethod.__new__(ModelOptLinearMethod)
        method.spec = types.SimpleNamespace(weight=kNvfp4Static, activation=kNvfp4Dynamic)
        method.kernel = CutlassNvFp4LinearKernel.__new__(CutlassNvFp4LinearKernel) if has_cutlass_kernel else object()
        head = types.SimpleNamespace(quant_method=method, input_size_per_partition=depth)

        return head, types.SimpleNamespace(head_dtype=head_dtype, _apply_head=None)


@pytest.fixture
def lt_set_rows(monkeypatch):
    """The (M, N, K, candidate) rows handed to the extension's lt_set, recorded instead of set."""
    rows = []
    for namespace in (torch.ops.pear_rollout_blackwell, torch.ops.pear_deploy_blackwell_tp1):
        monkeypatch.setattr(namespace, "lt_set", lambda *row: rows.append(list(row)), raising=False)
    return rows


@pytest.fixture
def fp8_device(monkeypatch):
    """torch.cuda and the FP8 operators as an adapter reaches them, without a device: SM 10.3, every backend."""
    operator = types.SimpleNamespace(default=Calls())  # an operator's packet: the plans bind its overload
    dispatchers = types.SimpleNamespace(cutlass_scaled_mm=operator, cutlass_scaled_mm_supports_fp8=lambda sm: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: Fp8Gemm.NATIVE_CAPABILITY)
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.ops, "pear_deploy_blackwell_tp1", types.SimpleNamespace(fp8_mm=operator))
    monkeypatch.setattr(torch.ops, "_C", dispatchers)
    monkeypatch.setattr(Fp8Gemm, "register_fakes", Calls())


@pytest.fixture
def ops(monkeypatch):
    """The fakes NormQuantOps registers, captured by operator name and standing in for the ops they call."""
    fakes = {}
    monkeypatch.setattr(
        torch.library, "register_fake", lambda name: lambda fake: fakes.setdefault(name.split("::")[1], fake)
    )
    monkeypatch.setattr(torch.library, "impl", lambda name, key: lambda function: function)
    NormQuantOps.register_fakes()
    packets = {name: fake for name, fake in fakes.items() if "." not in name}
    namespace = types.SimpleNamespace(fakes=fakes, **packets)
    monkeypatch.setattr(torch.ops, "pear_deploy_blackwell_tp1", namespace)

    return namespace


@pytest.fixture
def step():
    """One norm step's inputs: x, its split-K partial sums, the weight, a scale and the drafter's anchor."""
    x = torch.empty(ROWS, WIDTH, dtype=torch.bfloat16)
    partials, scale = torch.empty(PARTS, ROWS, WIDTH), torch.empty(1)
    return types.SimpleNamespace(x=x, partials=partials, weight=x[0], scale=scale, anchor=x.clone())


@pytest.mark.parametrize("is_batch_invariant", (False, True))
def test_an_every_m_stream_row_keeps_the_stream_gemm_through_the_verify_rows_alone(
    lt_set_rows, monkeypatch, tmp_path, is_batch_invariant
):
    table = tmp_path / "gemm_tp1_table.json"
    table.write_text(json.dumps({"rows": EVERY_M_ROWS}))
    monkeypatch.setattr(Tp1GemmTableLinearMethod, "TABLE", table)
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", str(int(is_batch_invariant)))

    Tp1GemmTableLinearMethod.load_table()

    (exact_M, N, K, exact_candidate), _, (_, library_N, library_K, library_candidate) = EVERY_M_ROWS
    widths = (1, exact_M, exact_M + 1, Tp1GemmTableLinearMethod.STREAM_MAX_ROWS, *PREFILL_ROWS)
    prefill_candidate = STREAM_CANDIDATE if is_batch_invariant else Tp1GemmTableLinearMethod.DEFAULT_CANDIDATE
    verify_choices = [STREAM_CANDIDATE, exact_candidate, STREAM_CANDIDATE, STREAM_CANDIDATE]
    prefill_choices = [prefill_candidate] * len(PREFILL_ROWS)
    assert (lt_set_rows == EVERY_M_ROWS) == is_batch_invariant
    assert [TableChoice.of(lt_set_rows, M, N, K) for M in widths] == verify_choices + prefill_choices
    assert {TableChoice.of(lt_set_rows, M, library_N, library_K) for M in widths} == {library_candidate}


def test_the_tp2_method_still_loads_its_own_table_through_the_shared_lt_mm(lt_set_rows):
    GemmTableLinearMethod.load_table()

    assert lt_set_rows == json.loads(GemmTableLinearMethod.TABLE.read_text())["rows"]
    assert Tp1GemmTableLinearMethod.TABLE.is_file() and GemmTableLinearMethod.TABLE.is_file()
    assert issubclass(Tp1GemmTableLinearMethod, GemmTableLinearMethod)


@pytest.mark.parametrize(("preference", "capability", "absent_op", "channels", "depth", "backend"), FP8_SELECTIONS)
def test_a_shape_s_plan_takes_the_first_backend_that_serves_it(
    fp8_device, monkeypatch, preference, capability, absent_op, channels, depth, backend
):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: capability)
    if absent_op:
        monkeypatch.delattr(f"torch.ops.{absent_op}")
    shape = (SHAPE[0], channels, depth)
    gemm = Fp8Gemm("cuda:0", [(*shape, preference)])
    kernel = LoadedFp8Kernel.of((channels, depth))

    if backend is None:
        with pytest.raises(ValueError, match="no available aligned backend"):
            Fp8LinearKernel(gemm, kernel)
    else:
        assert Fp8LinearKernel(gemm, kernel).plans[shape].backend == backend
        assert len(Fp8Gemm.register_fakes.arguments) == (backend == Fp8Gemm.CUTLASS_BACKEND)


def test_a_loaded_projection_binds_native_plans_at_its_rows_outside_batch_invariance(fp8_device, monkeypatch):
    (channels, depth), rows = next(iter(Fp8LinearKernel.NATIVE_ROWS.items()))
    kernel = LoadedFp8Kernel.of((channels, depth))
    weight = types.SimpleNamespace(device=torch.device("cuda:0"))
    layer = types.SimpleNamespace(weight=weight, quant_method=types.SimpleNamespace(kernel=kernel))

    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    Fp8LinearKernel.bind_layer(layer)
    assert layer.quant_method.kernel is kernel
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "0")
    Fp8LinearKernel.bind_layer(layer)

    adapter = layer.quant_method.kernel
    assert type(adapter) is Fp8LinearKernel and adapter.config is kernel.config
    assert set(adapter.plans) == {(count, channels, depth) for count in rows}
    cublas_rows = Fp8LinearKernel.CUBLASLT_ROWS.get((channels, depth), frozenset())
    for (count, _, _), plan in adapter.plans.items():
        expected = Fp8Gemm.DEFAULT_BACKEND if count in cublas_rows else Fp8Gemm.NATIVE_BACKEND
        assert plan.backend == expected
    # an activation that is no FP8 packet stays the loaded kernel's
    plain_activation = torch.zeros(rows[0], depth, dtype=torch.bfloat16)
    assert adapter.apply_weights(layer, plain_activation) is kernel.apply_weights.result
    (arguments,) = kernel.apply_weights.arguments
    assert arguments[0] is layer and arguments[1] is plain_activation and arguments[2] is None


def test_unbucketed_fp8_shapes_route_through_native_fp8_mm_and_foreign_shapes_delegate(fp8_device, monkeypatch):
    (channels, depth) = next(iter(Fp8LinearKernel.NATIVE_ROWS))
    kernel = LoadedFp8Kernel.of((channels, depth))
    gemm = Fp8Gemm("cuda:0", [(8, channels, depth, Fp8Gemm.NATIVE_BACKEND)])
    adapter = Fp8LinearKernel(gemm, kernel)
    native_result = object()
    native_calls = Calls(result=native_result)
    monkeypatch.setattr(Fp8Gemm, "validate", classmethod(lambda cls, *args: None))
    monkeypatch.setattr(torch.ops.pear_deploy_blackwell_tp1.fp8_mm, "default", native_calls)

    weight_row_major = types.SimpleNamespace(shape=(channels, depth), is_contiguous=lambda: True)
    weight = types.SimpleNamespace(shape=(depth, channels), t=lambda: weight_row_major)
    scale = torch.ones(1, dtype=torch.float32)
    layer = types.SimpleNamespace(weight=weight, weight_scale=scale)

    # unbucketed chunked prefills above PREFILL_NATIVE_MIN_ROWS on an input projection run native fp8_mm
    prefill_rows = Fp8LinearKernel.PREFILL_NATIVE_MIN_ROWS + 310
    prefill_data = types.SimpleNamespace(shape=(prefill_rows, depth))
    prefill_packet = types.SimpleNamespace(
        data=prefill_data, scale=scale, orig_dtype=torch.bfloat16, orig_shape=(prefill_rows, depth)
    )
    monkeypatch.setattr(
        "pear.models.qwen3_5.deploy.blackwell.batched.fp8_gemm.as_quantized_activation",
        lambda x, key: x if x is prefill_packet else None,
    )
    assert adapter.apply_weights(layer, prefill_packet) is native_result
    assert len(native_calls.arguments) == 1
    assert len(kernel.apply_weights.arguments) == 0

    # unbucketed sizes within piecewise CUDA graph range still delegate to the loaded kernel
    graph_data = types.SimpleNamespace(shape=(1280, depth))
    graph_packet = types.SimpleNamespace(
        data=graph_data, scale=scale, orig_dtype=torch.bfloat16, orig_shape=(1280, depth)
    )
    monkeypatch.setattr(
        "pear.models.qwen3_5.deploy.blackwell.batched.fp8_gemm.as_quantized_activation",
        lambda x, key: x if x is graph_packet else None,
    )
    assert adapter.apply_weights(layer, graph_packet) is kernel.apply_weights.result
    assert len(kernel.apply_weights.arguments) == 1

    # an output projection (5120, 6144) above 512 rows still delegates so warmup autotunes FlashInfer for plain-BF16 GDN
    out_channels, out_depth = 5120, 6144
    out_kernel = LoadedFp8Kernel.of((out_channels, out_depth))
    out_adapter = Fp8LinearKernel(Fp8Gemm("cuda:0", [(8, out_channels, out_depth, Fp8Gemm.NATIVE_BACKEND)]), out_kernel)
    out_weight = types.SimpleNamespace(shape=(out_depth, out_channels), t=lambda: weight_row_major)
    out_layer = types.SimpleNamespace(weight=out_weight, weight_scale=scale)
    out_packet = types.SimpleNamespace(
        data=types.SimpleNamespace(shape=(16384, out_depth)),
        scale=scale,
        orig_dtype=torch.bfloat16,
        orig_shape=(16384, out_depth),
    )
    monkeypatch.setattr(
        "pear.models.qwen3_5.deploy.blackwell.batched.fp8_gemm.as_quantized_activation",
        lambda x, key: x if x is out_packet else None,
    )
    assert out_adapter.apply_weights(out_layer, out_packet) is out_kernel.apply_weights.result
    assert len(out_kernel.apply_weights.arguments) == 1


@pytest.mark.parametrize(("loaded_type", "is_batch_invariant", "native_rows", "bound_type"), NVFP4_BINDINGS)
def test_a_projection_binds_the_kernel_that_takes_the_converter_s_bits(
    monkeypatch, loaded_type, is_batch_invariant, native_rows, bound_type
):
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", str(int(is_batch_invariant)))
    monkeypatch.setattr(Tp1CuteDslNormKernel, "NATIVE_ROWS", native_rows)
    monkeypatch.setattr(FlashInferCuteDslNvFp4LinearKernel, "input_quant_key", lambda self: kNvfp4Dynamic)
    for kernel_type in (loaded_type, Tp1CutlassNormKernel, Tp1CuteDslNormKernel):
        monkeypatch.setattr(kernel_type, "is_supported", staticmethod(lambda: (True, None)))
    outputs, inputs = GATE_UP
    kernel = loaded_type.__new__(loaded_type)
    kernel.config = object()
    layer = types.SimpleNamespace(
        weight=torch.empty(outputs, inputs // 2, device="meta"),
        quant_method=types.SimpleNamespace(kernel=kernel),
        input_size_per_partition=inputs,
        input_global_scale_inv=torch.ones(1),
    )
    expose_input_quant_key(layer, kernel)

    Tp1CutlassNormKernel.bind(layer)

    linear_input = LinearInput(layer)
    assert type(layer.quant_method.kernel) is bound_type
    for formats in (LinearInput.NORM_FORMATS, LinearInput.SWIGLU_FORMATS):
        assert linear_input.format(formats) is ActivationFormat.CUTLASS_NVFP4
    assert linear_input.quant_scale(ActivationFormat.CUTLASS_NVFP4) is layer.input_global_scale_inv
    layer.requires_unquantized_input = True
    assert LinearInput(layer).format(LinearInput.NORM_FORMATS) is ActivationFormat.BF16


def test_a_cutlass_projection_whose_weight_pads_its_input_takes_bf16_rows():
    # K short of the packed weight's columns: vLLM's CUTLASS kernel names its packed input itself and pads one
    outputs, inputs = GATE_UP
    kernel = CutlassNvFp4LinearKernel.__new__(CutlassNvFp4LinearKernel)
    layer = types.SimpleNamespace(
        weight=torch.empty(outputs, inputs // 2, device="meta"),
        quant_method=types.SimpleNamespace(kernel=kernel),
        input_size_per_partition=inputs - WIDTH,
        input_global_scale_inv=torch.ones(1),
    )
    expose_input_quant_key(layer, kernel)
    assert LinearInput(layer).format(LinearInput.NORM_FORMATS) is ActivationFormat.CUTLASS_NVFP4

    Tp1CutlassNormKernel.bind(layer)

    # vLLM's kernel stays, on bf16 rows: the fused kernels write no packed input short of the weight's columns
    assert layer.quant_method.kernel is kernel
    for formats in (LinearInput.NORM_FORMATS, LinearInput.SWIGLU_FORMATS):
        assert LinearInput(layer).format(formats) is ActivationFormat.BF16


@pytest.mark.parametrize(("head_dtype", "depth", "has_cutlass_kernel", "is_bound"), NVFP4_HEADS)
def test_an_fp32_modelopt_head_takes_the_fp32_projection(monkeypatch, head_dtype, depth, has_cutlass_kernel, is_bound):
    monkeypatch.setattr(CutlassNvFp4LinearKernel, "is_supported", staticmethod(lambda: (True, None)))
    head, processor = ModelOptHead.of(head_dtype, depth, has_cutlass_kernel)

    Tp1Nvfp4Head.bind(types.SimpleNamespace(lm_head=head, logits_processor=processor))

    assert (processor._apply_head is Tp1Nvfp4Head.project) == is_bound
    assert isinstance(head.quant_method.kernel, CutlassNvFp4LinearKernel) == (has_cutlass_kernel or is_bound)


def test_every_fake_takes_the_arguments_its_kernel_source_declares(ops):
    csrc = Path(extension.__file__).with_name("csrc")
    definitions = [
        torch._C.parse_schema("".join(re.findall(r'"([^"]*)"', literals)))
        for source in FAKE_SOURCES
        for literals in re.findall(r'm\.def\(((?:\s*"[^"]*")+)\)', (csrc / source).read_text())
    ]

    assert len(definitions) == len(ops.fakes)
    for schema in definitions:
        name = f"{schema.name}.{schema.overload_name}" if schema.overload_name else schema.name
        parameters = inspect.signature(ops.fakes[name]).parameters.values()
        assert [parameter.name for parameter in parameters] == [argument.name for argument in schema.arguments]
        default_flags = [parameter.default is not parameter.empty for parameter in parameters]
        assert default_flags == [argument.has_default_value() for argument in schema.arguments], name


@pytest.mark.parametrize(("activation_format", "has_scale", "dtype", "columns", "scales"), ACTIVATIONS)
def test_a_norm_and_a_swiglu_write_their_format_s_activation_and_scales(
    ops, step, activation_format, has_scale, dtype, columns, scales
):
    mode, quant_scale = activation_format.value, step.scale if has_scale else None

    activation, _, norm_scales = ops.norm_quant_tp1(step.x, None, step.weight, EPS, mode, quant_scale)
    outputs = [(activation, norm_scales)]
    if activation_format is not ActivationFormat.FP8:
        outputs.append(ops.swiglu_quant_tp1(torch.empty(ROWS, 2 * WIDTH), mode, quant_scale))

    for activation, activation_scales in outputs:
        assert activation.shape == (ROWS, columns) and activation.dtype == dtype
        layout = None if activation_scales is None else (tuple(activation_scales.shape), activation_scales.dtype)
        assert layout == scales


@pytest.mark.parametrize(("residual_dtype", "other_dtype"), (RESIDUAL_DTYPES, RESIDUAL_DTYPES[::-1]))
def test_a_norm_starts_its_stream_in_the_requested_dtype_and_every_later_norm_keeps_it(
    ops, step, residual_dtype, other_dtype
):
    bf16, fp8, nvfp4 = (ActivationFormat[name].value for name in ("BF16", "FP8", "CUTLASS_NVFP4"))
    norm = types.SimpleNamespace(weight=step.weight, variance_epsilon=EPS)

    skip = ops.norm_quant_tp1(step.x, None, step.weight, EPS, nvfp4, step.scale, residual_dtype)[1]
    args = (skip, step.weight, EPS)
    residuals = (
        skip,
        ops.norm_quant_fp8_bf16_tp1(step.x, None, step.weight, EPS, step.scale, residual_dtype)[1],
        ops.norm_quant_tp1(step.partials, *args, nvfp4, step.scale)[1],
        ops.norm_quant_anchor_tp1(step.x, *args, fp8, step.scale, step.anchor)[1],
        ops.norm_quant_fp8_bf16_anchor_tp1(step.x, *args, step.scale, step.anchor)[1],
        ops.final_norm_out(step.x, *args, torch.empty_like(step.x)),
        LinearInput(None).normed(step.x, skip, norm, step.anchor, residual_dtype)[1],
    )

    assert {(tuple(residual.shape), residual.dtype) for residual in residuals} == {((ROWS, WIDTH), residual_dtype)}
    assert ops.norm_quant_tp1(step.x, None, step.weight, EPS, bf16)[1].dtype == torch.float32
    with pytest.raises(ValueError, match="must agree"):
        ops.norm_quant_tp1(step.x, *args, bf16, None, other_dtype)


@pytest.mark.parametrize(
    ("scale_groups", "query_dtype", "is_per_kv_head"),
    [
        (None, torch.bfloat16, False),
        (1, torch.float8_e4m3fn, False),
        (QueryKeyProjection.KV_HEADS, torch.float8_e4m3fn, True),
    ],
    ids=["bf16", "one_scale", "a_scale_per_kv_head"],
)
def test_the_tp1_projection_reads_its_gate_in_place_and_encodes_q_under_a_query_scale(
    monkeypatch, scale_groups, query_dtype, is_per_kv_head
):
    case = QueryKeyProjection(monkeypatch, Tp1Qwen3_5Attention)
    scale = None if scale_groups is None else torch.ones(scale_groups)

    q, k, v, gate, operands, options = case.project(*(() if scale is None else (scale,)))

    # no gate operand: the kernel writes q and k alone, as a programmatic dependent launch
    assert [id(operand) for operand in operands[:4]] == [id(case.qkv), id(q), id(k), id(case.layer.q_norm.weight)]
    assert options["launch_pdl"] is True and options["PER_KV_HEAD"] is is_per_kv_head
    assert options["QUERY_SCALE"] is scale and q.dtype == query_dtype and k.dtype == torch.bfloat16
    # the gate is each q head's second half of the projected row itself
    heads, head = QueryKeyProjection.HEADS, QueryKeyProjection.HEAD
    assert gate.shape == (QueryKeyProjection.TOKENS, heads, head)
    assert gate.data_ptr() == case.qkv[0, head:].data_ptr() and gate.stride() == (case.qkv.stride(0), 2 * head, 1)
    assert v.data_ptr() == case.qkv[0, 2 * heads * head + case.layer.kv_size :].data_ptr()


def test_the_shared_projection_copies_its_gate_and_launches_origin_s_kernel(monkeypatch):
    # Hopper's and the TP=2 Blackwell's: neither a query scale nor a dependent launch reaches their kernel
    assert "_qk_norm_rope_gate_kernel" in vars(Tp1Qwen3_5Attention)
    assert list(inspect.signature(Qwen3_5RolloutAttention._project_qkv_gate).parameters) == ["self", "qkv", "positions"]
    case = QueryKeyProjection(monkeypatch, Qwen3_5RolloutAttention)

    q, k, _, gate, operands, options = case.project()

    assert [id(operand) for operand in operands[:4]] == [id(case.qkv), id(q), id(k), id(gate)]
    assert not {"launch_pdl", "QUERY_SCALE", "PER_KV_HEAD"} & set(options)
    assert q.dtype == k.dtype == gate.dtype == torch.bfloat16
    assert gate.shape == (QueryKeyProjection.TOKENS, case.layer.q_size)
    assert gate.untyped_storage().data_ptr() != case.qkv.untyped_storage().data_ptr()
