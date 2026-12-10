import dataclasses
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch
from vllm import ir
from vllm.config import CompilationConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.model_executor.layers.activation import SiluAndMul
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.rotary_embedding.base import RotaryEmbedding
from vllm.model_executor.model_loader import base_loader
from vllm.model_executor.models import ModelRegistry, qwen3_dflash2
from vllm.model_executor.models.qwen3_dflash import DFlashQwen3Attention
from vllm.platforms import current_platform
from vllm.platforms.interface import DeviceCapability
from vllm.v1.attention.backend import AttentionType
from vllm.v1.attention.backends.flash_attn import FlashAttentionImpl
from vllm.v1.attention.backends.utils import PAD_SLOT_ID
from vllm.v1.core.kv_cache_planning import get_kv_cache_config_from_groups, get_kv_cache_groups
from vllm.v1.core.single_type_kv_cache_manager import DFlashSlidingWindowManager, FullAttentionManager, MambaManager
from vllm.v1.kv_cache_interface import AttentionSpec, MambaSpec
from vllm.v1.kv_cache_layout import KVCacheLayout
from vllm.v1.worker.gpu import cudagraph_utils
from vllm.v1.worker.gpu.spec_decode import speculator_config
from vllm.v1.worker.gpu.spec_decode.dflash.speculator import DFlashSpeculator
from vllm.v1.worker.gpu.spec_decode.dflash2.speculator import DFlash2Speculator

from pear.deploy.server.main import DeployServer
from pear.models.kernels import DeployKernels, RolloutKernels
from pear.models.qwen3_5.deploy.batched_deploy_kernels import Qwen3_5BatchedDeployKernels
from pear.models.qwen3_5.deploy.blackwell.batched import dflash, dflash_speculator
from pear.models.qwen3_5.deploy.blackwell.batched import gpu_backend as tp1_backend
from pear.models.qwen3_5.deploy.blackwell.batched import model as tp1_model
from pear.models.qwen3_5.deploy.blackwell.batched.dflash_speculator import (
    BudgetedGraphCapture,
    ContextCommitGraphs,
    DraftConcurrencyGate,
    PDLStepGraphs,
    Tp1DFlash2Speculator,
    Tp1DFlash2SpeculatorConfig,
)
from pear.models.qwen3_5.deploy.blackwell.batched.pdl_cudagraph import GraphMemoryBudget, GraphRecording, Tp1GraphSizes
from pear.models.qwen3_5.rollout.rollout_kernels import Qwen3_5RolloutKernels
from pear.rollout.vllm_patches import Fp32Modules
from server_recipe import ServerRecipeConfig

GB300 = DeviceCapability(10, 3)  # the single-rank target's GPU
MODELOPT = {"quant_method": "modelopt", "quant_algo": "MIXED_PRECISION"}  # ModelOpt's mixed export's config.json
DRAFT_TOKENS = 7  # drafts a request in a DFlash2 step
DRAFT_CUTOFF = Tp1GraphSizes.SPECULATIVE_REQUESTS[-1]  # requests of the widest verify graph: none drafts above
SERVED_REQUESTS = Tp1GraphSizes.DECODE_REQUESTS[-1]  # max_num_seqs of a served replica
METHOD = Tp1DFlash2SpeculatorConfig.METHOD  # the TP=1 replicas' speculative method
HEAD_WIDTH = dflash.Tp1DraftAttention.HEAD_WIDTH  # channels of a draft head
QUERY_ROWS = DRAFT_TOKENS + 1  # a request's token and its drafts: the context rows of a one-request graph
# each backend with the KV cache dtype and the checkpoint quantization it serves
BACKENDS = [
    (tp1_backend.BlackwellTp1Bf16GpuBackend, "auto", None),
    (tp1_backend.BlackwellTp1ModelOptBf16KvGpuBackend, "bfloat16", MODELOPT),
    (tp1_backend.BlackwellTp1ModelOptFp8KvGpuBackend, "fp8_e4m3", MODELOPT),
]


class EngineConfig:
    """The parts of a TP=1 engine's vLLM config that a backend's checks and a worker's install read."""

    @staticmethod
    def of(backend: type, cache_dtype: str, quantization: dict | None, speculative_config: object = None):
        """The config of an engine on the backend's checkpoint format and KV cache, with or without a drafter."""
        parallel = {"tensor_parallel_size": 1, "pipeline_parallel_size": 1, "enable_batch_sharded_sampling": False}
        # the recurrent states in fp32, without vLLM's ReplaySSM rings beside them
        cache = {"cache_dtype": cache_dtype, "mamba_cache_dtype": "auto", "mamba_ssm_cache_dtype": "float32"}
        cache["use_replayssm"] = False
        hf_config = SimpleNamespace(quantization_config=quantization)
        model_config = SimpleNamespace(hf_config=hf_config, architectures=[backend.ARCHITECTURE], dtype=torch.bfloat16)

        return SimpleNamespace(
            parallel_config=SimpleNamespace(**parallel),
            cache_config=SimpleNamespace(**cache),
            # vLLM's FlashInfer attention on its TRT-LLM kernels, which the backends' attention launches itself
            attention_config=SimpleNamespace(flashinfer_paged_backend="trtllm-gen"),
            model_config=model_config,
            scheduler_config=SimpleNamespace(max_num_seqs=SERVED_REQUESTS),
            lora_config=None,
            speculative_config=speculative_config,
        )


class PoolLayers:
    """The layers of the 27B target and of its drafter on an FP8 KV cache, as vLLM groups their KV cache configs."""

    BLOCK_SIZE = 1664  # tokens of a block: an FP8 KV attention page no smaller than a Gated DeltaNet state's
    NUM_LAYERS = 64  # the target's, every FULL_ATTENTION_INTERVAL-th a full attention layer, the others Gated DeltaNet
    FULL_ATTENTION_INTERVAL = 4  # layers from one full attention layer to the next
    NUM_DRAFT_LAYERS = 5  # the drafter's sliding-window layers
    DRAFT_WINDOW = 2048  # tokens a drafter layer attends
    IN_FLIGHT_STEPS = 2  # steps the engine schedules before the first one's tokens settle
    POOL_PAGES = 2680  # pool pages of a request of the model's length in the packed groups
    VLLM_POOL_PAGES = 2752  # and in vLLM's, which pads the drafter's group to the target's sixteen layers a group
    PLACED_BLOCKS = 4  # blocks of a pool vLLM places the packed groups in
    # the parts of a TP=1 engine's vLLM config that its KV cache grouping and sizing read
    VLLM_CONFIG = SimpleNamespace(
        model_config=SimpleNamespace(max_model_len=260096),
        parallel_config=SimpleNamespace(decode_context_parallel_size=1),
        cache_config=SimpleNamespace(
            block_size=BLOCK_SIZE,
            get_resolved_kv_cache_layout=lambda: KVCacheLayout.LBHNC,
            prefix_cache_retention_interval=None,
        ),
        scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=False),
        attention_config=SimpleNamespace(hisparse_config=None),
        max_in_flight_tokens=IN_FLIGHT_STEPS * 8192,
    )

    @classmethod
    def configs(cls) -> dict:
        """The KV cache config of each layer of the target and of its drafter, by layer name."""
        block, fp8 = cls.BLOCK_SIZE, torch.float8_e4m3fn
        full = AttentionSpec(block_size=block, num_kv_heads=4, head_size=256, dtype=fp8)
        state = MambaSpec(
            block_size=block,
            shapes=((10, 8192), (48, 128, 128)),
            dtypes=(torch.bfloat16, torch.float32),
            page_size_padded=full.page_size_bytes,
            mamba_type="gdn_attention",
        )
        full_layer = FullAttentionManager.layer_config(full)
        # the states of a replica with prefix caching: the block a step reads and the one it writes
        state_layer = MambaManager.layer_config(state, enable_prefix_caching=True)
        layer_configs = {
            f"model.layers.{index}.attn": full_layer if index % cls.FULL_ATTENTION_INTERVAL == 3 else state_layer
            for index in range(cls.NUM_LAYERS)
        }
        draft = AttentionSpec(block_size=block, num_kv_heads=8, head_size=HEAD_WIDTH, dtype=fp8)
        # vLLM's manager of a DFlash drafter's layers: its window, and the drafts of the steps in flight behind it
        draft_layer = DFlashSlidingWindowManager.layer_config(
            draft,
            sliding_window=cls.DRAFT_WINDOW,
            num_speculative_tokens=DRAFT_TOKENS,
            max_in_flight_steps=cls.IN_FLIGHT_STEPS,
        )
        # as vLLM marks a drafter's layers, whose windowed group it leaves out of its group sizing
        draft_layer = dataclasses.replace(draft_layer, is_draft=True)

        return layer_configs | {f"draft.layers.{index}.attn": draft_layer for index in range(cls.NUM_DRAFT_LAYERS)}


class GraphCaptureProcess:
    """A worker's CUDA graph capture on a CPU: one stream, graphs that record nothing with torch's hooks around each,
    under vLLM's own capture loop, and a PDL runner that warms up then records each size, the widest first."""

    MAX_BATCHED_TOKENS = 1024  # the engine's token budget: its widest mixed graph

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.stream = SimpleNamespace(cuda_stream=1, device_index=0, device=torch.device("cpu"))
        self.is_recording = False
        self.start_hooks, self.end_hooks = [], []
        self.forwards = []  # each forward of a factory's: its bucket's mode, tokens and requests, then the mode it ran in
        no_reserved_bytes = {"reserved_bytes": {"all": {"current": 0}}, "reserved_bytes_by_private_pools": {}}
        cuda = {
            "CUDAGraph": lambda: SimpleNamespace(reset=lambda: None),
            "graph": self.record,
            "current_stream": lambda *device: self.stream,
            "stream": lambda stream: self.scope([], None),
            "set_stream": lambda stream: None,
            "synchronize": lambda *device: None,
            "memory_stats_as_nested_dict": lambda *device: no_reserved_bytes,
        }
        for name, stand_in in cuda.items():
            monkeypatch.setattr(torch.cuda, name, stand_in)
        hooks = {"start": self.start_hooks, "end": self.end_hooks}
        for name, registered_hooks in hooks.items():
            register = f"register_graph_capture_{name}_hook"
            monkeypatch.setattr(
                torch.cuda.graphs, register, lambda hook, hooks=registered_hooks: self.scope(hooks, hook)
            )
        monkeypatch.setattr(GraphRecording, "is_recording", staticmethod(lambda stream: self.is_recording))
        # vLLM's loop: on this stream, in the worker's pool, without its progress bar
        monkeypatch.setattr(cudagraph_utils, "graph_capture", lambda device, stream=None: self.scope([], self))
        monkeypatch.setattr(cudagraph_utils, "current_stream", lambda: self.stream)
        monkeypatch.setattr(cudagraph_utils, "is_global_first_rank", lambda: False)
        pipeline_group = SimpleNamespace(is_first_rank=True, is_last_rank=True)
        monkeypatch.setattr(cudagraph_utils, "get_pp_group", lambda: pipeline_group)
        monkeypatch.setattr(cudagraph_utils.current_platform, "get_global_graph_pool", lambda: (0, 1))
        monkeypatch.setattr(dflash_speculator, "PDLGraphRunner", self.run_steps)
        monkeypatch.setattr(BudgetedGraphCapture, "budget", GraphMemoryBudget())

    def vllm_config(self) -> SimpleNamespace:
        """The parts of a served replica's vLLM config that its graph managers read, on the TP=1 grids."""
        compilation_config = {}
        Tp1GraphSizes.configure(compilation_config, SERVED_REQUESTS, self.MAX_BATCHED_TOKENS)
        compilation_config = CompilationConfig(**compilation_config)
        compilation_config.max_cudagraph_capture_size = self.MAX_BATCHED_TOKENS

        return SimpleNamespace(
            scheduler_config=SimpleNamespace(
                max_num_seqs=SERVED_REQUESTS, max_num_batched_tokens=self.MAX_BATCHED_TOKENS
            ),
            compilation_config=compilation_config,
            parallel_config=SimpleNamespace(tensor_parallel_size=1, data_parallel_size=1),
            model_config=SimpleNamespace(max_model_len=PoolLayers.VLLM_CONFIG.model_config.max_model_len),
            use_cumem_cudagraph_pool=False,
        )

    def forward_of(self, desc):
        """A forward factory as vLLM's managers make them: the bucket's inputs prepared, its forward returned."""
        bucket = (desc.cg_mode.name, desc.num_tokens, desc.num_reqs)

        return lambda mode: self.forwards.append((*bucket, mode.name))

    @contextmanager
    def scope(self, hooks: list, entered: object):
        """A context of torch's or vLLM's that this process only enters: a hook registered within it, or none."""
        hooks.append(entered)
        try:
            yield entered
        finally:
            hooks.remove(entered)

    @contextmanager
    def record(self, graph, pool=None, stream=None):
        """torch.cuda.graph: the start and end hooks around a recording."""
        self.is_recording = True
        for hook in self.start_hooks:
            hook(graph)
        try:
            yield
        finally:
            self.is_recording = False
            for hook in self.end_hooks:
                hook(graph)

    def run_steps(self, step, request_sizes, budget, *, capture_pool, owns_capture_tracebacks) -> SimpleNamespace:
        """The PDL runner's capture: each size's warmup step, then its recorded step in the worker's pool."""
        for size in sorted(set(request_sizes), reverse=True):
            step(size)
            with capture_pool():
                self.is_recording = True
                try:
                    step(size)
                finally:
                    self.is_recording = False

        return SimpleNamespace(close=lambda: None)


class ContextSpeculator:
    """A TP=1 speculator with what its context commits read: distinct slots a group, toy anchors that double."""

    MAX_TOKENS = 4 * QUERY_ROWS  # the speculator's token budget
    DRAFT_KV_GROUPS = 2  # the drafter's KV cache groups, a row of slots each
    HIDDEN = 4  # channels of the toy anchors

    @classmethod
    def build(cls) -> Tp1DFlash2Speculator:
        """The speculator, without vLLM's constructor."""
        speculator = Tp1DFlash2Speculator.__new__(Tp1DFlash2Speculator)
        speculator.num_speculative_steps = DRAFT_TOKENS
        speculator.max_num_tokens = cls.MAX_TOKENS
        speculator._num_rejected = None
        slots = torch.arange(cls.DRAFT_KV_GROUPS * cls.MAX_TOKENS)
        speculator._context_slot_mappings = slots.view(cls.DRAFT_KV_GROUPS, cls.MAX_TOKENS)
        speculator._layer_group_idx = [1, 0, 1]
        speculator.context_positions = torch.arange(cls.MAX_TOKENS)
        speculator.anchors = SimpleNamespace(buffer=torch.rand(cls.MAX_TOKENS, cls.HIDDEN))
        speculator.hidden_states = torch.zeros(cls.MAX_TOKENS, cls.HIDDEN, dtype=torch.bfloat16)
        speculator.model = SimpleNamespace(combine_hidden_states=lambda anchors: 2 * anchors)

        return speculator


class DraftLayers:
    """vLLM's layers of a draft as the speculator's bindings find them, for a test to fill in."""

    @staticmethod
    def module(module_cls: type) -> torch.nn.Module:
        """A vLLM layer of the class without its constructor's weights."""
        module = module_cls.__new__(module_cls)
        torch.nn.Module.__init__(module)

        return module


@pytest.fixture
def gb300_process(monkeypatch):
    # a process on a GB300 with vLLM's registries and the kernels' variables of the test's own
    monkeypatch.setattr(current_platform, "get_device_capability", lambda device_id=0: GB300)
    monkeypatch.setattr(ModelRegistry, "models", dict(ModelRegistry.models))
    monkeypatch.setattr(speculator_config, "_CUSTOM_CONFIGS", {})
    for variable in (DeployKernels.ENV, RolloutKernels.ENV, Fp32Modules.ENV):
        monkeypatch.setenv(variable, "")


@pytest.mark.parametrize("max_num_seqs", [1, DRAFT_CUTOFF, SERVED_REQUESTS])
def test_the_server_names_the_tp1_kernels_and_drafts_up_to_the_widest_verify_graph(
    monkeypatch, gb300_process, max_num_seqs
):
    overrides = ["+qwen3_5=deploy_batched", "model=target", "draft=drafter", f"engine.max_num_seqs={max_num_seqs}"]
    config = ServerRecipeConfig.of_arguments(overrides)
    for variable in config.env:
        monkeypatch.setenv(variable, "")
    server = DeployServer(config)
    engine_args = server.engine_args()
    server.prepare(engine_args)

    assert DeployKernels.from_env() is Qwen3_5BatchedDeployKernels
    assert RolloutKernels.from_env() is None
    # the TP=1 request and token grids in place of the single-session recipe's capture sizes, and none of its
    # arguments of the megakernels' vLLM alone
    assert "mamba_cache_mode" not in engine_args
    compilation_config = engine_args["compilation_config"]
    assert "cudagraph_capture_sizes" not in compilation_config
    assert compilation_config["decode_cudagraph_capture_request_sizes"][-1] == max_num_seqs
    spec = engine_args["speculative_config"]
    gate = DraftConcurrencyGate(spec["num_speculative_tokens"], DRAFT_CUTOFF)
    assert spec["method"] == METHOD == Qwen3_5BatchedDeployKernels.SPECULATIVE_METHOD
    assert spec["num_speculative_tokens_per_batch_size"] == gate.schedule(max_num_seqs)

    # and vLLM's own parser takes the server's command line of them
    args = server.parse_args(engine_args)
    assert args.compilation_config.cudagraph_capture_sizes is None
    assert args.compilation_config.decode_cudagraph_capture_request_sizes[-1] == max_num_seqs
    assert args.speculative_config["num_speculative_tokens_per_batch_size"] == [
        list(entry) for entry in gate.schedule(max_num_seqs)
    ]


@pytest.mark.parametrize("backend, cache_dtype, quantization", BACKENDS)
def test_the_plugin_and_a_worker_take_the_backend_of_the_checkpoint_and_kv_cache(
    monkeypatch, gb300_process, backend, cache_dtype, quantization
):
    DeployKernels.export(f"{Qwen3_5BatchedDeployKernels.__module__}.{Qwen3_5BatchedDeployKernels.__qualname__}")
    monkeypatch.setenv(Fp32Modules.ENV, "visual")
    model = torch.nn.ModuleDict({name: torch.nn.Linear(1, 1, dtype=torch.bfloat16) for name in ("visual", "mlp")})
    monkeypatch.setattr(base_loader, "initialize_model", lambda: model)
    installs = []
    monkeypatch.setattr(backend, "install", classmethod(lambda cls, config: installs.append((cls, config))))
    vllm_config = EngineConfig.of(backend, cache_dtype, quantization)

    Qwen3_5BatchedDeployKernels.register()
    Qwen3_5BatchedDeployKernels.install_worker(vllm_config)

    # the engine process builds the TP=1 model with DFlash2 registered, its worker installs the one backend
    assert ModelRegistry._try_load_model_cls(backend.ARCHITECTURE) is backend.model_cls
    assert METHOD in speculator_config.registered_speculative_methods()
    assert installs == [(backend, vllm_config)]
    # and its loader keeps the named weights in fp32 from the model's construction
    assert base_loader.initialize_model() is model
    assert model["visual"].weight.dtype == torch.float32 and model["mlp"].weight.dtype == torch.bfloat16


@pytest.mark.parametrize("backend, cache_dtype, quantization", BACKENDS)
def test_a_worker_that_built_another_model_than_its_backend_s_fails_the_check(
    monkeypatch, gb300_process, backend, cache_dtype, quantization
):
    DeployKernels.export(f"{Qwen3_5BatchedDeployKernels.__module__}.{Qwen3_5BatchedDeployKernels.__qualname__}")
    vllm_config = EngineConfig.of(backend, cache_dtype, quantization)
    # the backend's model without its constructor, and the model a vLLM without PEAR's plugin builds in its place
    backend_model = backend.model_cls.__new__(backend.model_cls)
    vllm_model = torch.nn.Identity()

    Qwen3_5BatchedDeployKernels.check_model(backend_model, vllm_config)
    with pytest.raises(
        RuntimeError, match="built Identity, not Tp1Qwen3_5ForConditionalGeneration: PEAR's vLLM plugin"
    ):
        Qwen3_5BatchedDeployKernels.check_model(vllm_model, vllm_config)


@pytest.mark.parametrize(
    "max_num_seqs, schedule",
    [
        (SERVED_REQUESTS, [(1, DRAFT_CUTOFF, DRAFT_TOKENS), (DRAFT_CUTOFF + 1, SERVED_REQUESTS, 0)]),
        (DRAFT_CUTOFF, [(1, DRAFT_CUTOFF, DRAFT_TOKENS)]),
        (DRAFT_CUTOFF // 4, [(1, DRAFT_CUTOFF // 4, DRAFT_TOKENS)]),
    ],
)
def test_the_schedule_drafts_up_to_the_cutoff_and_none_above(max_num_seqs, schedule):
    assert DraftConcurrencyGate(DRAFT_TOKENS, DRAFT_CUTOFF).schedule(max_num_seqs) == schedule

    # vLLM's config of that schedule gives the gate back, and one without a schedule drafts every batch
    spec = SimpleNamespace(num_speculative_tokens=DRAFT_TOKENS, num_speculative_tokens_per_batch_size=schedule)
    assert DraftConcurrencyGate.of_config(spec, max_num_seqs).schedule(max_num_seqs) == schedule
    spec.num_speculative_tokens_per_batch_size = None
    assert DraftConcurrencyGate.of_config(spec, max_num_seqs).max_draft_concurrency == max_num_seqs


@pytest.mark.parametrize(
    "method, gdn_kernel, cutoff, reason",
    [
        (METHOD, "cuda", DRAFT_CUTOFF, None),
        ("dflash2", "cuda", DRAFT_CUTOFF, f"the speculative method {METHOD}, not dflash2"),
        (Qwen3_5RolloutKernels.SPECULATIVE_METHOD, "cuda", DRAFT_CUTOFF, f"the speculative method {METHOD}, not"),
        (METHOD, "triton", DRAFT_CUTOFF, "VLLM_GDN_DECODE_KERNEL=cuda, not triton"),
        (METHOD, "cuda", 2 * DRAFT_CUTOFF, f"draft up to {DRAFT_CUTOFF} requests and none above"),
        (METHOD, "cuda", None, f"draft up to {DRAFT_CUTOFF} requests and none above"),
    ],
)
@pytest.mark.parametrize("backend, cache_dtype, quantization", BACKENDS)
def test_a_backend_drafts_with_dflash2_on_a_schedule_that_stops_at_the_widest_graph(
    monkeypatch, backend, cache_dtype, quantization, method, gdn_kernel, cutoff, reason
):
    monkeypatch.setenv("VLLM_GDN_DECODE_KERNEL", gdn_kernel)
    # vLLM parses a schedule's entries as lists; no schedule drafts every batch
    gate = DraftConcurrencyGate(DRAFT_TOKENS, cutoff or SERVED_REQUESTS)
    schedule = [list(entry) for entry in gate.schedule(SERVED_REQUESTS)] if cutoff else None
    spec = SimpleNamespace(method=method, custom_method=None, num_speculative_tokens=DRAFT_TOKENS)
    spec.num_speculative_tokens_per_batch_size = schedule

    drafts, refusal = backend.can_implement(EngineConfig.of(backend, cache_dtype, quantization, spec))

    assert drafts == (reason is None) and (refusal is None if drafts else reason in refusal)


@pytest.mark.parametrize("backend, cache_dtype, quantization", BACKENDS)
def test_a_backend_refuses_vllm_s_cake_attention(backend, cache_dtype, quantization):
    # --attention-backend CAKE: vLLM's FlashInfer attention on Cake's kernels, which the TRT-LLM launchers bypass
    vllm_config = EngineConfig.of(backend, cache_dtype, quantization)
    assert backend.can_implement(vllm_config) == (True, None)
    vllm_config.attention_config.flashinfer_paged_backend = "cake"

    is_implementable, refusal = backend.can_implement(vllm_config)

    assert not is_implementable and "FlashInfer's trtllm-gen, not cake" in refusal


def test_the_tp1_backends_draft_with_dflash2_and_register_independently_of_rollout():
    import pkgutil

    import tomllib

    from repository import REPO

    plugins = tomllib.loads((REPO / "pyproject.toml").read_text())["project"]["entry-points"]["vllm.general_plugins"]
    assert pkgutil.resolve_name(plugins["pear_qwen3_5_batched_deploy_kernels"]) == Qwen3_5BatchedDeployKernels.register
    assert all(
        backend.speculative_method == METHOD != Qwen3_5RolloutKernels.SPECULATIVE_METHOD for backend, _, _ in BACKENDS
    )


def test_the_target_and_its_drafter_pack_into_nine_groups():
    layer_configs = PoolLayers.configs()
    vllm_groups = get_kv_cache_groups(PoolLayers.VLLM_CONFIG, dict(layer_configs))
    model = tp1_model.Tp1Qwen3_5ForConditionalGeneration
    groups = model.get_kv_cache_groups(PoolLayers.VLLM_CONFIG, dict(layer_configs))

    # every layer in one group of its own config; vLLM's 3 + 1 + 1 groups of 16 slots become 6 + 2 + 1 of 8
    assert sorted(name for group in groups for name in group.layer_names) == sorted(layer_configs)
    for group in groups:
        group_configs = {(layer_configs[name].manager_config, layer_configs[name].spec) for name in group.layer_names}
        assert group_configs == {(group.manager_config, spec) for spec in group.distinct_specs}
        assert len(group.distinct_specs) == 1
    assert [(group.manager_cls, len(group.layer_names)) for group in groups] == [
        *[(MambaManager, 8)] * 6,
        *[(FullAttentionManager, 8)] * 2,
        (DFlashSlidingWindowManager, PoolLayers.NUM_DRAFT_LAYERS),
    ]
    assert [(group.manager_cls, len(group.layer_names)) for group in vllm_groups] == [
        *[(MambaManager, 16)] * 3,
        (FullAttentionManager, 16),
        (DFlashSlidingWindowManager, PoolLayers.NUM_DRAFT_LAYERS),
    ]
    assert tp1_model.PoolPageGroups.pages_per_request(PoolLayers.VLLM_CONFIG, groups) == PoolLayers.POOL_PAGES
    vllm_pages = tp1_model.PoolPageGroups.pages_per_request(PoolLayers.VLLM_CONFIG, vllm_groups)
    assert vllm_pages == PoolLayers.VLLM_POOL_PAGES

    # and vLLM places them: a pool block of the widest group's eight pages, where its own groups take sixteen
    page_bytes = groups[0].distinct_specs[0].page_size_bytes
    placed = get_kv_cache_config_from_groups(PoolLayers.VLLM_CONFIG, groups, PoolLayers.PLACED_BLOCKS)
    assert {tensor.size for tensor in placed.kv_cache_tensors} == {PoolLayers.PLACED_BLOCKS * 8 * page_bytes}
    vllm_placed = get_kv_cache_config_from_groups(PoolLayers.VLLM_CONFIG, vllm_groups, PoolLayers.PLACED_BLOCKS)
    assert {tensor.size for tensor in vllm_placed.kv_cache_tensors} == {PoolLayers.PLACED_BLOCKS * 16 * page_bytes}


def test_a_target_without_a_drafter_keeps_vllm_s_groups():
    layer_configs = {name: config for name, config in PoolLayers.configs().items() if not config.is_draft}
    vllm_groups = get_kv_cache_groups(PoolLayers.VLLM_CONFIG, dict(layer_configs))
    model = tp1_model.Tp1Qwen3_5ForConditionalGeneration

    # the full attention layers size the groups, as in vLLM's own: no smaller group saves a page
    assert model.get_kv_cache_groups(PoolLayers.VLLM_CONFIG, dict(layer_configs)) == vllm_groups
    assert [len(group.layer_names) for group in vllm_groups] == [16] * 4


def test_vllm_s_capture_loop_warms_up_then_records_each_context_commit_past_the_cutoff(monkeypatch):
    process = GraphCaptureProcess(monkeypatch)
    graphs = ContextCommitGraphs(
        process.vllm_config(), torch.device("cpu"), CUDAGraphMode.FULL_DECODE_ONLY, DRAFT_CUTOFF
    )
    commits = []

    graphs.capture(lambda start, end: commits.append((start, end)))

    # vLLM calls the forward factory with a bucket alone, warms its forward up and records the next: a row a request
    # of each decode size above the cutoff, the widest first
    sizes = [size for size in reversed(Tp1GraphSizes.DECODE_REQUESTS) if size > DRAFT_CUTOFF]
    assert commits == [(0, size) for size in sizes for _ in ("warmup", "recording")]
    assert sorted((desc.num_reqs for desc in graphs.graphs), reverse=True) == sizes


@pytest.mark.parametrize(("failing_pass", "joins"), [(1, 0), (2, 1)], ids=["warmup", "recording"])
def test_a_commit_that_fails_joins_the_offloader_s_prefetch_only_in_its_recording(monkeypatch, failing_pass, joins):
    process = GraphCaptureProcess(monkeypatch)
    offloader = SimpleNamespace(joins=0, passes=0)
    offloader.join_after_forward = lambda: setattr(offloader, "joins", offloader.joins + 1)
    monkeypatch.setattr(dflash_speculator, "get_offloader", lambda: offloader)
    graphs = ContextCommitGraphs(
        process.vllm_config(), torch.device("cpu"), CUDAGraphMode.FULL_DECODE_ONLY, DRAFT_CUTOFF
    )

    def commit(start: int, end: int) -> None:
        offloader.passes += 1
        if offloader.passes == failing_pass:
            raise RuntimeError("the commit failed")

    with pytest.raises(RuntimeError, match="the commit failed"):
        graphs.capture(commit)

    # the recording alone forks the offloader's copy stream inside a graph: only its failure joins it, and no graph
    # of the capture stays published
    assert offloader.joins == joins
    with pytest.raises(AssertionError, match="No captured FULL graph"):
        graphs.run_fullgraph(None)


def test_the_target_s_graphs_record_the_verify_steps_on_the_pdl_runner_and_the_others_in_vllm_s_loop(monkeypatch):
    process = GraphCaptureProcess(monkeypatch)
    decode_query_lens = {QUERY_ROWS: DRAFT_CUTOFF, 1: SERVED_REQUESTS}
    graphs = PDLStepGraphs(
        process.vllm_config(),
        torch.device("cpu"),
        CUDAGraphMode.FULL_AND_PIECEWISE,
        decode_query_lens=decode_query_lens,
    )

    graphs.capture(process.forward_of, "the target's graphs")

    # every bucket's forward runs twice, in NONE for its warmup and then in the mode vLLM records its kind of graph in
    for index in range(0, len(process.forwards), 2):
        (*bucket, warmup_mode), (*recorded_bucket, recorded_mode) = process.forwards[index : index + 2]
        assert bucket == recorded_bucket and (warmup_mode, recorded_mode) == ("NONE", bucket[0])
    # the verify steps of a token and its drafts a request, up to the cutoff, on the PDL runner
    verify_steps = [bucket for *bucket, mode in process.forwards if mode == "FULL" and bucket[1] != bucket[2]]
    step_sizes = [size for size in reversed(Tp1GraphSizes.DECODE_REQUESTS) if size <= DRAFT_CUTOFF]
    assert verify_steps == [["FULL", QUERY_ROWS * size, size] for size in step_sizes]
    assert sorted(graphs.step_descs, reverse=True) == step_sizes
    # and vLLM publishes the single-token decode graphs, with the mixed steps' piecewise graphs recorded beside them
    assert sorted(desc.num_tokens for desc in graphs.graphs) == list(Tp1GraphSizes.DECODE_REQUESTS)
    mixed_tokens = {bucket[1] for *bucket, mode in process.forwards if mode == "PIECEWISE"}
    assert mixed_tokens == {size for size in Tp1GraphSizes.MIXED_TOKENS if size <= process.MAX_BATCHED_TOKENS}


@pytest.mark.parametrize("live_rows, is_dummy_run", [(QUERY_ROWS, False), (3, False), (QUERY_ROWS, True)])
def test_a_replay_pads_the_graph_rows_past_the_live_batch_in_every_group(live_rows, is_dummy_run):
    speculator = ContextSpeculator.build()
    want_slots = speculator._context_slot_mappings.clone()
    want_slots[:, 0 if is_dummy_run else live_rows : QUERY_ROWS] = PAD_SLOT_ID
    batch = SimpleNamespace(num_reqs=1, num_tokens=live_rows)

    speculator._prepare_graph_replay(batch, 1, None, None, None, is_dummy_run)

    assert torch.equal(speculator._context_slot_mappings, want_slots)


def test_a_prefill_tail_past_the_graph_rows_is_committed_with_each_layers_slots():
    speculator = ContextSpeculator.build()
    slots = speculator._context_slot_mappings.clone()
    writes = []
    speculator.model.precompute_and_store_context_kv = lambda *args: writes.append(args)
    start, end = QUERY_ROWS, QUERY_ROWS + 5

    speculator._prepare_graph_replay(SimpleNamespace(num_reqs=1, num_tokens=end), 1, None, None, None, False)

    # the anchors' projection straight to the K/V writer, the persistent hidden states and the slots left alone
    ((states, positions, layer_slots),) = writes
    assert torch.equal(states, (2 * speculator.anchors.buffer[start:end]).bfloat16())
    assert torch.equal(positions, speculator.context_positions[start:end])
    assert [group_slots.tolist() for group_slots in layer_slots] == [
        slots[group, start:end].tolist() for group in speculator._layer_group_idx
    ]
    assert speculator.hidden_states.count_nonzero() == 0
    assert torch.equal(speculator._context_slot_mappings, slots)


@pytest.mark.parametrize("is_dummy_run", [False, True])
def test_a_commit_past_the_draft_cutoff_replays_its_context_graph_over_padded_rows(monkeypatch, is_dummy_run):
    speculator = ContextSpeculator.build()
    desc = SimpleNamespace(cg_mode=CUDAGraphMode.FULL, num_tokens=QUERY_ROWS)
    replays, eager_commits = [], []
    speculator.context_cudagraph_manager = SimpleNamespace(dispatch=lambda *args: desc, run_fullgraph=replays.append)
    monkeypatch.setattr(DFlashSpeculator, "_precompute_context_kv", lambda *args: eager_commits.append(args[1:]))
    want_slots = speculator._context_slot_mappings.clone()
    want_slots[:, 0 if is_dummy_run else 3 : QUERY_ROWS] = PAD_SLOT_ID

    speculator._precompute_context_kv(0, 3, is_dummy_run)
    assert replays == [desc] and eager_commits == []
    assert torch.equal(speculator._context_slot_mappings, want_slots)

    # a commit of later rows, and one whose row count has no FULL graph, stay vLLM's eager commit
    speculator._precompute_context_kv(3, 5, is_dummy_run)
    desc.cg_mode = CUDAGraphMode.NONE
    speculator._precompute_context_kv(0, 3, is_dummy_run)
    assert replays == [desc] and eager_commits == [(3, 5, is_dummy_run), (0, 3, is_dummy_run)]


def test_loading_the_draft_binds_its_compatible_layers_and_takes_the_targets_anchors(monkeypatch):
    taps, group_size = dflash.Tp1DraftConvolution.TAPS, dflash.Tp1DraftConvolution.GROUP_SIZE
    cuda_activation, native_activation = DraftLayers.module(SiluAndMul), DraftLayers.module(SiluAndMul)
    cuda_activation._forward_method = cuda_activation.forward_cuda
    native_activation._forward_method = native_activation.forward_native
    convolutions = [DraftLayers.module(qwen3_dflash2.DFlashGroupedConv) for _ in range(2)]
    for layer, layer_taps in zip(convolutions, (taps, taps + 1), strict=True):
        layer.taps, layer.group_size, layer.num_groups, layer.block_size = layer_taps, group_size, 1, taps
        layer.base_kernel = torch.ones(2, layer_taps, group_size, dtype=torch.bfloat16)
    selectors = [DraftLayers.module(qwen3_dflash2.CandidateSelector) for _ in range(2)]
    codebook = torch.empty(group_size, group_size, dtype=torch.bfloat16)
    for selector, successor_codebook in zip(selectors, (codebook, codebook.T), strict=True):
        selector.do_not_compile = True
        selector.predecessor_codebook, selector.successor_codebook = codebook, successor_codebook
    draft = torch.nn.ModuleList([cuda_activation, native_activation, *convolutions, *selectors])
    draft.compute_candidates = object()
    anchors = SimpleNamespace(buffer=object())
    language_model = SimpleNamespace(model=SimpleNamespace(anchors=anchors))
    language_model.logits_processor = SimpleNamespace(_apply_head=None)
    monkeypatch.setattr(DFlash2Speculator, "load_model", lambda worker, target: setattr(worker, "model", draft))
    speculator = Tp1DFlash2Speculator.__new__(Tp1DFlash2Speculator)
    speculator.device, speculator.has_graph_staging = torch.device("cpu"), True

    speculator.load_model(SimpleNamespace(get_language_model=lambda: language_model))

    # vLLM's CUDA activation, two-tap convolution and packed BF16 codebooks, not their neighbours
    assert cuda_activation._forward_method.func is dflash.Tp1DraftSwiGlu.forward
    assert native_activation._forward_method == native_activation.forward_native
    assert ["_convolve" in vars(layer) for layer in convolutions] == [True, False]
    assert ["forward" in vars(selector) for selector in selectors] == [True, False]
    assert speculator.compute_candidates is draft.compute_candidates
    # the FULL graphs stage the drafter's input in the target's anchor buffer itself
    assert speculator.anchors is anchors and speculator._aux_staging is anchors.buffer


@pytest.mark.parametrize(
    ("norm_providers", "rotation_providers", "is_bound"),
    [
        (["vllm_c", "native"], ["vllm_c", "native"], True),
        (["vllm_c"], ["native"], False),
        (["native"], ["vllm_c"], False),
    ],
    ids=["vllm_c", "native_rotation", "native_norm"],
)
def test_a_draft_attention_layer_binds_where_vllm_runs_its_own_c_head_norms_and_rotation(
    monkeypatch, norm_providers, rotation_providers, is_bound
):
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "0")
    monkeypatch.setattr(ir.ops.rms_norm, "get_priority", lambda: norm_providers)
    monkeypatch.setattr(ir.ops.rotary_embedding, "get_priority", lambda: rotation_providers)
    # a draft attention layer of BF16 heads on vLLM's CUDA NeoX rotation, without a quantized query
    layer, rope = DraftLayers.module(DFlashQwen3Attention), DraftLayers.module(RotaryEmbedding)
    rope._forward_method, rope.is_neox_style, rope.use_flashinfer = rope.forward_cuda, True, False
    rope.rotary_dim, rope.cos_sin_cache = HEAD_WIDTH, torch.empty(1, HEAD_WIDTH, dtype=torch.bfloat16)
    norms = [DraftLayers.module(RMSNorm) for _ in range(2)]
    for norm in norms:
        norm.pass_weight, norm.variance_size_override, norm.variance_epsilon = True, None, 1e-6
        norm.weight = torch.nn.Parameter(torch.ones(HEAD_WIDTH, dtype=torch.bfloat16), requires_grad=False)
    layer.head_dim, layer.v_scale, layer.rotary_emb, (layer.q_norm, layer.k_norm) = HEAD_WIDTH, None, rope, norms
    layer.attn, layer.q_size, layer.num_kv_heads = SimpleNamespace(query_quant=None), HEAD_WIDTH, 1

    dflash.Tp1DraftAttention.bind(torch.nn.ModuleList([layer]))

    # the kernel reproduces vLLM's C kernels of both: another provider of either keeps vLLM's forward
    assert ("forward" in vars(layer)) == is_bound


@pytest.mark.parametrize(
    "cache_dtype, is_decoder, has_binding",
    [("auto", True, True), ("fp8_e4m3", True, True), ("fp8_e5m2", True, False), ("auto", False, False)],
)
def test_the_context_and_cache_writers_bind_bf16_and_e4m3_decoder_caches(cache_dtype, is_decoder, has_binding):
    model = DraftLayers.module(qwen3_dflash2.DFlash2Qwen3Model)
    model._head_dim = model._rope_head_size = HEAD_WIDTH
    model._rope_is_neox = True
    model._rope_cos_sin_cache = model._k_norm_weights = torch.ones(1, HEAD_WIDTH, dtype=torch.bfloat16)
    model.layers = [SimpleNamespace(self_attn=SimpleNamespace(v_scale=None))]
    impl = FlashAttentionImpl.__new__(FlashAttentionImpl)
    impl.attn_type = AttentionType.DECODER if is_decoder else AttentionType.ENCODER
    impl.kv_cache_dtype, impl.head_size = cache_dtype, HEAD_WIDTH
    model._attn_layers = [SimpleNamespace(impl=impl)]

    dflash.Tp1DraftContext.bind(SimpleNamespace(model=model))
    dflash.Tp1DraftCache.bind(SimpleNamespace(model=model))

    assert ("precompute_and_store_context_kv" in vars(model)) == has_binding
    assert ("do_kv_cache_update" in vars(impl)) == has_binding


def test_fp8_kv_backend_accepts_fp8_alias_and_rejects_incompatible_spec_configs(monkeypatch):
    monkeypatch.setenv("VLLM_GDN_DECODE_KERNEL", "cuda")
    backend = tp1_backend.BlackwellTp1ModelOptFp8KvGpuBackend

    assert backend.can_implement(EngineConfig.of(backend, "fp8", MODELOPT)) == (True, None)

    no_prefix = EngineConfig.of(
        backend,
        "fp8_e4m3",
        MODELOPT,
        SimpleNamespace(
            method=METHOD, custom_method=None, num_speculative_tokens=7, num_speculative_tokens_per_batch_size=None
        ),
    )
    no_prefix.cache_config.enable_prefix_caching = False
    ok, reason = backend.can_implement(no_prefix)
    assert not ok and "prefix caching" in reason

    too_many = EngineConfig.of(
        backend,
        "fp8_e4m3",
        MODELOPT,
        SimpleNamespace(
            method=METHOD, custom_method=None, num_speculative_tokens=8, num_speculative_tokens_per_batch_size=None
        ),
    )
    ok, reason = backend.can_implement(too_many)
    assert not ok and "at most 7" in reason

    replayssm = EngineConfig.of(
        backend,
        "fp8_e4m3",
        MODELOPT,
        SimpleNamespace(
            method=METHOD, custom_method=None, num_speculative_tokens=7, num_speculative_tokens_per_batch_size=None
        ),
    )
    replayssm.cache_config.use_replayssm = True
    ok, reason = backend.can_implement(replayssm)
    assert not ok and "use_replayssm" in reason

    monkeypatch.setenv("VLLM_GDN_DECODE_KERNEL", "triton")
    ok, reason = backend.can_implement(EngineConfig.of(backend, "fp8_e4m3", MODELOPT))
    assert not ok and "VLLM_GDN_DECODE_KERNEL=cuda" in reason


def test_budgeted_graph_capture_install_is_idempotent(monkeypatch):
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    monkeypatch.setattr(GPUModelRunner, "capture_model", lambda runner, *, profile_only=False: 0)
    BudgetedGraphCapture.install()
    first_wrapper = GPUModelRunner.capture_model
    BudgetedGraphCapture.install()
    assert GPUModelRunner.capture_model is first_wrapper


def test_draft_nvfp4_skips_batch_invariant_cpu_and_quantized_layers(monkeypatch):
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod

    model = DraftLayers.module(qwen3_dflash2.DFlash2Qwen3Model)
    fc = torch.nn.Linear(128, 128, bias=False, dtype=torch.bfloat16)
    fc.quant_method = UnquantizedLinearMethod()
    model.fc = fc
    model.layers = torch.nn.ModuleList()
    draft = SimpleNamespace(model=model)

    # CPU weights and batch-invariance mode leave the BF16 parameter untouched
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "0")
    dflash.Tp1DraftNvfp4.bind(draft)
    assert isinstance(fc.quant_method, UnquantizedLinearMethod) and "weight" in fc._parameters

    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    dflash.Tp1DraftNvfp4.bind(draft)
    assert isinstance(fc.quant_method, UnquantizedLinearMethod) and "weight" in fc._parameters
