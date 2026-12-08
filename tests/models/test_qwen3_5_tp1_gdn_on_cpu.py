import gc
import inspect
from functools import partial
from types import SimpleNamespace

import pytest
import torch
from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import QwenGatedDeltaNetAttention
from vllm.v1.engine.core import EngineCore, EngineCoreProc
from vllm.v1.worker.gpu import model_runner

from pear.models.qwen3_5.deploy.blackwell.batched import norm_quant
from pear.models.qwen3_5.deploy.blackwell.batched.async_step_scheduler import (
    AsyncStepScheduler,
    GpuShadowQueue,
    ShadowDrainingOutput,
)
from pear.models.qwen3_5.deploy.blackwell.batched.gdn import (
    ScaledGatedNorm,
    Tp1FusedGDN,
    Tp1GDNCore,
    Tp1GDNVerifyCore,
)
from pear.models.qwen3_5.deploy.blackwell.batched.norm_quant import Tp1GDNAttention
from pear.models.qwen3_5.rollout.blackwell.gdn.core import GDNCore, GDNLayout, GDNScratch, LayerConstants
from pear.models.qwen3_5.rollout.blackwell.gdn.kernels import GDNLaunchers
from pear.models.qwen3_5.rollout.blackwell.gdn.layer import BlackwellGDNAttention
from pear.models.qwen3_5.rollout.blackwell.gdn.replay import ReplayMetadata, ReplayStep
from pear.models.qwen3_5.rollout.gdn_dims import GDNDims
from pear.models.qwen3_5.rollout.nonfinite_logits import NonfiniteCheckedOutput

SHARDED_DIMS = GDNDims(H=8, HV=24, K=128, V=128)  # Qwen3.8-27B's Gated DeltaNet heads on one of two ranks
BINDING = (Tp1FusedGDN.DIMS, "cuda:0", torch.int32)  # the heads, device and row-offset dtype of a compiled chunk
# the case's object, its attribute and a value the fused kernel does not take
DEVIATIONS = [
    ("layer", "tp_size", 2),
    ("layer", "gqa_interleaved_layout", True),
    ("norm", "activation", "sigmoid"),
    ("projection", "dtype", torch.float32),
    ("projection", "is_cuda", False),
    ("out", "dtype", torch.float8_e4m3fn),
    ("state", "dtype", torch.bfloat16),
    ("gpu", "capability", (10, 0)),
]
GC_THRESHOLDS = (700, 10, 10)  # CPython's collection thresholds, youngest generation first
# what an install replaces in vLLM: the step output's class, the engine core's idle notification and its shutdown
VLLM_HOOKS = ((model_runner, "AsyncOutput"), (EngineCoreProc, "_notify_idle_state_callbacks"), (EngineCore, "shutdown"))


class FusedCase:
    """A layer, its packed projections and its output as Tp1FusedGDN.eligible reads them on the fused kernel's GPU."""

    def __init__(self, monkeypatch):
        dims = Tp1FusedGDN.DIMS
        self.gpu = SimpleNamespace(capability=Tp1FusedGDN.CAPABILITY)
        self.projection = SimpleNamespace(dtype=torch.bfloat16, is_cuda=True, device=torch.device("cuda"))
        self.out = SimpleNamespace(dtype=torch.bfloat16)
        self.norm = SimpleNamespace(activation="silu")
        self.state = SimpleNamespace(dtype=torch.float32)
        self.layer = SimpleNamespace(
            tp_size=1,
            num_k_heads=dims.H,
            num_v_heads=dims.HV,
            head_k_dim=dims.K,
            head_v_dim=dims.V,
            gqa_interleaved_layout=False,
            fused_gdn=Tp1FusedGDN,
            norm=self.norm,
            kv_cache=(SimpleNamespace(dtype=torch.bfloat16), self.state),
            out_proj=SimpleNamespace(input_scale=None),
            replay_record=None,
            replay_group=0,
        )
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: self.gpu.capability)


class UnshardedLayer:
    """A TP=1 Gated DeltaNet layer without vLLM's constructor, with where its forward and its core send a step: the
    base's merged GEMM, vLLM's own layer, its two projections, the fused step, the base's cores and the quantizer."""

    ROWS = 4  # rows of a padded batch
    TOKENS = 2  # its live rows
    WIDTH = 8  # channels of a stand-in projection
    PREFIX = "model.layers.0.linear_attn"  # the layer's name in a step's metadata
    DECODE_STEP = SimpleNamespace(
        num_prefills=0,
        num_decodes=TOKENS,
        spec_sequence_masks=None,
        num_actual_tokens=TOKENS,
        non_spec_state_indices_tensor=torch.arange(ROWS),
    )

    def __init__(self, monkeypatch, step: object = None, is_fused: bool = False):
        self.layer = Tp1GDNAttention.__new__(Tp1GDNAttention)
        torch.nn.Module.__init__(self.layer)
        self.scale = torch.ones(1)
        self.hidden_states = torch.zeros(self.ROWS, self.WIDTH, dtype=torch.bfloat16)
        self.codes = torch.zeros(self.ROWS, self.WIDTH, dtype=torch.uint8)  # the rows pre-quantized, as bytes here
        vars(self.layer).update(
            prefix=self.PREFIX,
            gdn_decode_kernel="cuda",
            gqa_interleaved_layout=False,
            fused_gdn=Tp1FusedGDN,
            tp_size=1,
            num_v_heads=1,
            head_v_dim=self.WIDTH,
            norm=SimpleNamespace(weight=SimpleNamespace(dtype=torch.bfloat16)),
            out_proj=SimpleNamespace(input_scale=self.scale),
            in_proj_qkvz=lambda rows: (("qkvz", rows), None),
            in_proj_ba=lambda rows: (("ba", rows), None),
            project_core=lambda *arguments: ("projected", arguments),
        )

        self.fused_runs, self.base_outputs, self.quantizations = [], [], []
        context = SimpleNamespace(attn_metadata={self.PREFIX: step})
        monkeypatch.setattr(norm_quant, "get_forward_context", lambda: context)
        monkeypatch.setattr(Tp1FusedGDN, "eligible", lambda layer, qkvz, ba, out, scale=None: is_fused)
        monkeypatch.setattr(
            Tp1FusedGDN, "run", lambda *arguments, **options: self.fused_runs.append((arguments, options))
        )
        monkeypatch.setattr(
            BlackwellGDNAttention,
            "_forward_core_fused_norm_packed",
            lambda layer, qkvz, ba, out: self.base_outputs.append(out),
        )
        monkeypatch.setattr(
            Tp1GDNAttention,
            "replay_core",
            lambda layer, qkvz, ba, out, step: self.base_outputs.append(out),
        )
        monkeypatch.setattr(
            Tp1GDNCore,
            "mixed_step",
            lambda layer, qkvz, ba, out, layout: self.base_outputs.append(out),
        )
        monkeypatch.setattr(Tp1GDNAttention, "forward_merged", lambda layer, rows: ("merged", rows))
        monkeypatch.setattr(
            QwenGatedDeltaNetAttention, "forward_cuda", lambda layer, rows, qkvz_input=None: ("vllm", rows, qkvz_input)
        )
        monkeypatch.setattr(
            norm_quant.ops,
            "scaled_fp8_quant",
            lambda heads, scale, output: self.quantizations.append((heads, scale, output)),
        )

    def core_output(self, is_encoded: bool) -> torch.Tensor:
        """The layer's core run on a batch's packed projections, and the output it was given: bf16 heads or codes."""
        output = torch.empty(self.ROWS, 1, self.WIDTH, dtype=torch.uint8 if is_encoded else torch.bfloat16)
        output = output.view(torch.float8_e4m3fn) if is_encoded else output
        self.layer._forward_core_fused_norm_packed(self.hidden_states, self.hidden_states, output)

        return output


class PrefillCodes:
    """A stand-in for Tp1GDNCore.mixed_step that takes a step's gathered prefill rows and writes their FP8 codes."""

    def __init__(self, layout, projection: torch.Tensor, codes: torch.Tensor):
        self.layout = layout
        self.projection = projection
        self.codes = codes

    def __call__(self, layer, qkvz, ba, output, layout) -> None:
        assert layout is self.layout and torch.equal(qkvz, self.projection)
        output.view(torch.uint8).copy_(self.codes)


class ScriptedEvent:
    """A GPU event whose query is False for its first pending_queries calls, then True."""

    def __init__(self, pending_queries: int):
        self.pending_queries = pending_queries
        self.queries = 0

    def query(self) -> bool:
        self.queries += 1
        return self.queries > self.pending_queries


@pytest.fixture
def scheduler(monkeypatch):
    """A first install's scheduler, with what it replaces in vLLM and CPython's collection restored afterwards."""
    callbacks, is_enabled = list(gc.callbacks), gc.isenabled()
    for owner, name in VLLM_HOOKS:
        monkeypatch.setattr(owner, name, getattr(owner, name))
    monkeypatch.setattr(AsyncStepScheduler, "instance", None)
    AsyncStepScheduler.install()

    yield AsyncStepScheduler.instance

    gc.callbacks[:] = callbacks
    (gc.enable if is_enabled else gc.disable)()


@pytest.mark.parametrize(
    "other_binding",
    [(SHARDED_DIMS, *BINDING[1:]), (BINDING[0], "cuda:1", BINDING[2]), (*BINDING[:2], torch.int64)],
    ids=["heads", "device", "offset_dtype"],
)
def test_prefill_layouts_share_a_chunk_only_for_the_same_heads_device_and_offset_dtype(monkeypatch, other_binding):
    monkeypatch.setattr(Tp1GDNCore, "chunks", {})
    chunks = [
        Tp1GDNCore.chunk_for(dims, torch.device(device), offset_dtype)
        for dims, device, offset_dtype in (BINDING, other_binding, BINDING)
    ]

    assert chunks[0] is chunks[2] and chunks[1] is not chunks[0]
    assert set(Tp1GDNCore.chunks.values()) == set(chunks)


@pytest.mark.parametrize("is_encoded", [False, True], ids=["bf16", "fp8"])
def test_tp1_mixed_step_forwards_exact_layout_scratch_and_constants_to_every_kernel(monkeypatch, is_encoded):
    dims = GDNDims(H=1, HV=1, K=4, V=4)
    scale = torch.ones(1)
    qkvz = torch.zeros(3, dims.C + dims.HV * dims.V, dtype=torch.bfloat16)
    ba = torch.zeros(3, 2 * dims.HV, dtype=torch.bfloat16)
    out = torch.empty(3, dims.HV, dims.V, dtype=torch.float8_e4m3fn if is_encoded else torch.bfloat16)
    constants = LayerConstants(
        conv_state=torch.zeros(2, dims.C, 3, dtype=torch.bfloat16),
        state_pool=torch.zeros(2, dims.HV, dims.V, dims.K, dtype=torch.float32),
        stride_sb=dims.C * 3,
        stride_sc=3,
        stride_sk=1,
        stride_pool=dims.state_size,
        conv_weight=torch.zeros(dims.C, 4, dtype=torch.bfloat16),
        a_log=torch.zeros(dims.HV, dtype=torch.float32),
        dt_bias=torch.zeros(dims.HV, dtype=torch.float32),
        norm_weight=torch.zeros(dims.V, dtype=torch.bfloat16),
        norm_eps=1e-6,
        scale=dims.K**-0.5,
        dims=dims,
    )
    layout = GDNLayout.__new__(GDNLayout)
    layout.T, layout.D, layout.P, layout.num_prefills = 3, 1, 2, 1
    layout.conv_programs = 2
    layout.batch_ptr = torch.tensor([0, 1], dtype=torch.int32)
    layout.chunk_ptr = torch.tensor([0, 0], dtype=torch.int32)
    layout.qsl = torch.tensor([0, 1, 3], dtype=torch.int32)
    layout.idx = torch.tensor([0, 1], dtype=torch.int32)
    layout.has_initial_state = torch.tensor([1, 0], dtype=torch.int32)
    layout.pf_qsl = torch.tensor([0, 2], dtype=torch.int32)
    layout.pf_idx = layout.idx[1:]
    layout.pf_has_initial_state = torch.tensor([0], dtype=torch.int32)
    layout.dims = None
    layer = SimpleNamespace(out_proj=SimpleNamespace(input_scale=scale))

    calls = {}
    for name in ("conv", "prep", "gather", "scatter", "decode", "norm"):
        monkeypatch.setattr(GDNLaunchers, name, lambda *a, _n=name, **kw: calls.__setitem__(_n, (a, kw)))
    monkeypatch.setattr(ScaledGatedNorm, "launch", lambda *a, **kw: calls.__setitem__("scaled_norm", (a, kw)))
    monkeypatch.setattr(Tp1GDNCore, "constants", lambda _layer: constants)
    monkeypatch.setattr(Tp1GDNCore, "chunk_for", lambda *a: lambda *ca: calls.__setitem__("chunk", ca))
    monkeypatch.setattr(Tp1FusedGDN, "eligible", lambda *a: False)
    monkeypatch.setattr(GDNScratch, "key", None)
    monkeypatch.setattr("pear.models.qwen3_5.deploy.blackwell.batched.gdn.SideStream.of_process", lambda: None)

    Tp1GDNCore.mixed_step(layer, qkvz, ba, out, layout)

    expected = {"conv", "prep", "gather", "chunk", "scatter", "decode", "scaled_norm" if is_encoded else "norm"}
    assert set(calls) == expected
    assert calls["conv"][0][-3:] == (constants.stride_sb, constants.stride_sc, constants.stride_sk)
    assert calls["prep"][0][11:13] == (layout.P, layout.D)
    assert calls["gather"][0][4] is layout.pf_has_initial_state
    assert calls["gather"][0][5] is layout.scratch.s_in
    assert calls["chunk"][5:9] == (layout.scratch.prefill_out, layout.pf_qsl, layout.scratch.s_in, layout.scratch.s_out)
    assert calls["scatter"][0][2:5] == (layout.scratch.s_out, layout.pf_idx, constants.state_pool)


@pytest.mark.parametrize(("owner", "attribute", "value"), DEVIATIONS)
def test_only_the_unsharded_layer_on_the_fused_kernels_gpu_is_eligible(monkeypatch, owner, attribute, value):
    case = FusedCase(monkeypatch)
    arguments = (case.layer, case.projection, case.projection, case.out)
    assert Tp1FusedGDN.eligible(*arguments)

    setattr(getattr(case, owner), attribute, value)

    assert not Tp1FusedGDN.eligible(*arguments)


@pytest.mark.parametrize(
    ("tp_size", "max_tokens"), [(1, Tp1FusedGDN.VERIFY_STEPS), (2, Tp1FusedGDN.VERIFY_STEPS), (1, 1)]
)
@pytest.mark.parametrize("scale_source", ["bf16", "argument", "projection"])
def test_verify_rows_take_the_recorded_kernel_only_for_an_unsharded_block_of_eight(
    monkeypatch, tp_size, max_tokens, scale_source
):
    case = FusedCase(monkeypatch)
    case.layer.tp_size = tp_size
    scale = None if scale_source == "bf16" else torch.ones(1)
    case.layer.out_proj.input_scale = scale
    case.out.dtype = torch.bfloat16 if scale is None else torch.float8_e4m3fn
    step = ReplayStep(**dict.fromkeys(ReplayStep._fields) | {"max_tokens": max_tokens})
    constants = LayerConstants(**dict.fromkeys(LayerConstants._fields) | {"dims": GDNDims.of_layer(case.layer)})
    recorded_calls, generic_calls = [], []
    monkeypatch.setattr(GDNCore, "constants", lambda layer: constants)
    monkeypatch.setattr(Tp1FusedGDN, "recorded", lambda *args: recorded_calls.append(args))
    monkeypatch.setattr(
        torch.ops.pear_deploy_blackwell_tp1, "gdn_verify", lambda *args: generic_calls.append(args), raising=False
    )
    arguments = (case.layer, case.projection, case.projection, case.out, step, 1)

    Tp1GDNVerifyCore.run(*arguments, scale if scale_source == "argument" else None)

    if tp_size == 1 and max_tokens == Tp1FusedGDN.VERIFY_STEPS:
        assert recorded_calls == [(*arguments, scale)] and not generic_calls
    else:
        ((*_, output_scale),) = generic_calls
        assert output_scale is scale and not recorded_calls


def test_the_two_rank_layer_takes_bf16_rows_alone_and_names_no_unsharded_step():
    # the TP=1 projections and fused step are Tp1GDNAttention's: the TP=2 layer keeps one GEMM on bf16 rows
    assert list(inspect.signature(BlackwellGDNAttention.forward_cuda).parameters) == ["self", "hidden_states"]
    assert "forward" not in vars(BlackwellGDNAttention)
    source = inspect.getsource(BlackwellGDNAttention)
    assert not any(name in source for name in ("Tp1", "tp_size == 1", "qkvz_input"))


@pytest.mark.parametrize("has_codes", [False, True])
@pytest.mark.parametrize(
    ("has_merged_weight", "decode_kernel", "is_interleaved", "destination"),
    [
        (True, "cuda", False, "merged"),
        (False, "cuda", False, "projected"),
        (False, "triton", False, "vllm"),
        (False, "cuda", True, "vllm"),
    ],
)
def test_an_unsharded_layer_projects_on_two_gemms_where_it_has_no_merged_weight_and_its_core_computes(
    monkeypatch, has_codes, has_merged_weight, decode_kernel, is_interleaved, destination
):
    case = UnshardedLayer(monkeypatch)
    vars(case.layer).update(gdn_decode_kernel=decode_kernel, gqa_interleaved_layout=is_interleaved)
    if has_merged_weight:
        case.layer.qkvzba_weight = torch.zeros(1)
    codes = case.codes if has_codes else None

    output = case.layer.forward_cuda(case.hidden_states, codes)

    if destination == "merged":
        assert output == ("merged", case.hidden_states)
    elif destination == "vllm":
        assert output == ("vllm", case.hidden_states, codes)
    else:
        # only in_proj_qkvz takes the pre-quantized rows: in_proj_ba reads the bf16 ones
        qkvz_rows = case.codes if has_codes else case.hidden_states
        shape = (UnshardedLayer.ROWS, 1, UnshardedLayer.WIDTH)
        assert output == ("projected", (("qkvz", qkvz_rows), ("ba", case.hidden_states), shape))


def test_pre_quantized_rows_go_straight_to_the_cuda_path(monkeypatch):
    case = UnshardedLayer(monkeypatch)

    output = case.layer.forward(case.hidden_states, case.codes)

    shape = (UnshardedLayer.ROWS, 1, UnshardedLayer.WIDTH)
    assert output == ("projected", (("qkvz", case.codes), ("ba", case.hidden_states), shape))


@pytest.mark.parametrize("is_encoded", [False, True], ids=["bf16", "fp8"])
def test_a_decode_step_runs_on_the_fused_step_in_the_output_projection_s_format(monkeypatch, is_encoded):
    case = UnshardedLayer(monkeypatch, UnshardedLayer.DECODE_STEP, is_fused=True)

    output = case.core_output(is_encoded)

    # the step's live rows and their state slots, with the output projection's scale for the codes
    (((layer, qkvz, ba, heads, slots), options),) = case.fused_runs
    tokens = UnshardedLayer.TOKENS
    assert layer is case.layer and len(qkvz) == len(ba) == len(heads) == tokens
    assert heads.dtype == output.dtype and heads.data_ptr() == output.data_ptr()
    assert torch.equal(slots, UnshardedLayer.DECODE_STEP.non_spec_state_indices_tensor[:tokens])
    assert options == {"output_scale": case.scale if is_encoded else None}
    assert not case.base_outputs and not case.quantizations


@pytest.mark.parametrize("is_encoded", [False, True], ids=["bf16", "fp8"])
@pytest.mark.parametrize(
    "step",
    [ReplayMetadata(num_rows=UnshardedLayer.TOKENS), SimpleNamespace(_pear_layout=SimpleNamespace())],
    ids=["verify", "mixed"],
)
def test_the_base_s_cores_take_a_verify_and_a_mixed_step_in_either_format(monkeypatch, step, is_encoded):
    # the fused step would take them otherwise: it is never asked
    case = UnshardedLayer(monkeypatch, step, is_fused=True)

    output = case.core_output(is_encoded)

    assert [base_output.data_ptr() for base_output in case.base_outputs] == [output.data_ptr()]
    assert case.base_outputs[0].dtype == output.dtype
    assert not case.fused_runs and not case.quantizations


@pytest.mark.parametrize("step", [UnshardedLayer.DECODE_STEP, None], ids=["decode", "no_metadata"])
@pytest.mark.parametrize("is_encoded", [False, True], ids=["bf16", "fp8"])
def test_a_step_off_the_fused_kernel_runs_on_the_base_s_bf16_heads(monkeypatch, step, is_encoded):
    case = UnshardedLayer(monkeypatch, step, is_fused=False)

    output = case.core_output(is_encoded)

    (heads,) = case.base_outputs
    assert not case.fused_runs and heads.dtype == torch.bfloat16 and heads.shape == output.shape
    if is_encoded:
        # the base's heads in a buffer of their own, quantized into the codes at the output projection's scale
        ((quantized_heads, scale, codes),) = case.quantizations
        assert heads.data_ptr() != output.data_ptr() and quantized_heads.data_ptr() == heads.data_ptr()
        assert scale is case.scale and codes.data_ptr() == output.data_ptr() and codes.dtype == torch.float8_e4m3fn
    else:
        assert heads.data_ptr() == output.data_ptr() and not case.quantizations


def test_interleaved_prefill_rows_keep_every_fp8_code_and_their_neighbours(monkeypatch):
    width = Tp1FusedGDN.DIMS.V
    codes = torch.arange(2 * width, dtype=torch.uint8).view(2, 1, width)
    prefill_rows = torch.tensor([2, 0])
    # the heads are every second byte of a buffer whose other bytes and middle row no prefill row may write
    buffer = torch.full((3, 1, 2 * width), torch.iinfo(torch.uint8).max, dtype=torch.uint8)
    heads = buffer[..., ::2].view(torch.float8_e4m3fn)
    expected = buffer.clone()
    expected[prefill_rows, :, ::2] = codes
    layout = SimpleNamespace()
    metadata = SimpleNamespace(num_rows=0, prefill_tokens=prefill_rows, prefill=SimpleNamespace(_pear_layout=layout))
    projection = torch.arange(len(buffer))[:, None]
    monkeypatch.setattr(Tp1GDNCore, "mixed_step", PrefillCodes(layout, projection[prefill_rows], codes))

    Tp1GDNAttention.replay_core(SimpleNamespace(), projection, projection, heads, metadata)

    assert torch.equal(buffer, expected)


def test_tasks_run_in_order_while_the_gpu_is_busy():
    shadow = GpuShadowQueue()
    runs = []
    for task in range(3):
        shadow.defer(partial(runs.append, task))

    shadow.drain(ScriptedEvent(pending_queries=2))
    assert runs == [0, 1] and len(shadow.tasks) == 1

    shadow.drain(ScriptedEvent(pending_queries=2))
    assert runs == [0, 1, 2] and not shadow.tasks


def test_a_task_runs_on_the_launch_path_once_overdue_and_a_later_one_waits():
    shadow = GpuShadowQueue()
    runs = []
    shadow.defer(partial(runs.append, "overdue"))
    for _ in range(GpuShadowQueue.MAX_DEFER_WAITS - 1):
        shadow.drain(ScriptedEvent(pending_queries=0))
    shadow.defer(partial(runs.append, "later"))
    assert not runs

    shadow.drain(ScriptedEvent(pending_queries=0))

    assert runs == ["overdue"] and len(shadow.tasks) == 1


def test_an_install_keeps_one_scheduler_its_tasks_and_its_engine_hooks(scheduler):
    engine_hooks = [getattr(owner, name) for owner, name in VLLM_HOOKS]
    scheduler.shadow.defer(gc.collect)
    assert model_runner.AsyncOutput is ShadowDrainingOutput

    AsyncStepScheduler.install()

    assert AsyncStepScheduler.instance is scheduler and len(scheduler.shadow.tasks) == 1
    assert [getattr(owner, name) for owner, name in VLLM_HOOKS] == engine_hooks


# whether the middle and the oldest generation are past their thresholds too, and the generation that is due
@pytest.mark.parametrize(("older_due", "due_generation"), [((0, 0), 0), ((1, 0), 1), ((1, 1), 2), ((0, 1), 2)])
def test_the_output_wait_runs_deferred_tasks_and_the_due_collection_before_the_checked_wait(
    scheduler, monkeypatch, older_due, due_generation
):
    counts = tuple(threshold + is_due for threshold, is_due in zip(GC_THRESHOLDS, (1, *older_due)))
    calls = []
    monkeypatch.setattr(NonfiniteCheckedOutput, "get_output", lambda output: calls.append("checked") or "tokens")
    monkeypatch.setattr(gc, "get_threshold", lambda: GC_THRESHOLDS)
    monkeypatch.setattr(gc, "get_count", lambda: counts)
    monkeypatch.setattr(gc, "collect", lambda generation: calls.append(("collection", generation)))
    scheduler.shadow.defer(partial(calls.append, "task"))
    output = object.__new__(ShadowDrainingOutput)
    output.copy_event = ScriptedEvent(pending_queries=2)

    assert output.get_output() == "tokens"

    assert calls == ["task", ("collection", due_generation), "checked"]
    assert not gc.isenabled()
