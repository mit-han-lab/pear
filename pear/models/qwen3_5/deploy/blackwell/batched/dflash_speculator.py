from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager, nullcontext
from enum import Enum, auto
from functools import partial
from threading import local
from typing import ClassVar

import torch
from cuda.bindings import runtime
from vllm.compilation.cudagraph_pool import capture_pool
from vllm.config.compilation import CUDAGraphMode
from vllm.model_executor.offloader.base import get_offloader
from vllm.v1.attention.backends.utils import PAD_SLOT_ID
from vllm.v1.worker.gpu import model_runner
from vllm.v1.worker.gpu.cudagraph_utils import (
    BatchExecutionDescriptor,
    CreateForwardFn,
    CudaGraphManager,
    ModelCudaGraphManager,
)
from vllm.v1.worker.gpu.model_runner import GPUModelRunner
from vllm.v1.worker.gpu.spec_decode.dflash.cudagraph import DFlashCudaGraphManager
from vllm.v1.worker.gpu.spec_decode.dflash2.config import DFlash2SpeculatorConfig
from vllm.v1.worker.gpu.spec_decode.dflash2.speculator import DFlash2Speculator

from pear.models.qwen3_5.deploy.blackwell.batched.dflash import (
    Tp1DraftAttention,
    Tp1DraftCache,
    Tp1DraftCandidates,
    Tp1DraftContext,
    Tp1DraftConvolution,
    Tp1DraftFinalNorm,
    Tp1DraftNvfp4,
    Tp1DraftSampler,
    Tp1DraftSelector,
    Tp1DraftSwiGlu,
    Tp1TokenEmbedding,
)
from pear.models.qwen3_5.deploy.blackwell.batched.norm_quant import Tp1FinalNorm, Tp1Nvfp4Head
from pear.models.qwen3_5.deploy.blackwell.batched.pdl_cudagraph import (
    CaptureTracebacks,
    GraphMemoryBudget,
    GraphRecording,
    PDLGraphRunner,
    Tp1GraphSizes,
)


class AnchorBuffers:
    """The target's residual stream at the drafter's anchor layers, written in place by the target's forward into one
    [tokens, anchors * hidden] buffer whose rows are the drafter's concatenated input as they stand."""

    def __init__(
        self, layer_ids: tuple[int, ...], max_tokens: int, hidden_size: int, dtype: torch.dtype, device: torch.device
    ) -> None:
        # vLLM's anchor ids: the stream after that many decoder layers, in the drafter's column order
        self.slots = {layer_id: slot for slot, layer_id in enumerate(layer_ids)}
        self.hidden_size = hidden_size
        self.buffer = torch.empty(max_tokens, len(layer_ids) * hidden_size, dtype=dtype, device=device)

    def store(self, layer_id: int, hidden_states: torch.Tensor, residual: torch.Tensor | None) -> torch.Tensor:
        """Write hidden_states + residual into layer_id's columns of the step's rows, and return those columns."""
        start = self.slots[layer_id] * self.hidden_size
        columns = self.buffer[: hidden_states.shape[-2], start : start + self.hidden_size]
        if hidden_states.ndim == 3:
            if hidden_states.is_cuda and columns.dtype == torch.bfloat16:
                torch.ops.pear_deploy_blackwell_tp1.store_split_anchor(hidden_states, residual, columns)

                return columns

            projection, *partial_sums = hidden_states.unbind()
            for partial_sum in partial_sums:
                projection = projection + partial_sum
            hidden_states = projection.bfloat16()

        # the operator also stands for the write into a strided anchor when a graph is functionalized
        if (
            columns.is_cuda
            and columns.dtype == hidden_states.dtype == torch.bfloat16
            and residual is not None
            and residual.dtype in (torch.float32, torch.bfloat16)
        ):
            torch.ops.pear_deploy_blackwell_tp1.store_anchor(hidden_states, residual, columns)

            return columns

        return columns.copy_(hidden_states if residual is None else hidden_states + residual)

    def columns(self) -> tuple[torch.Tensor, ...]:
        """Every anchor's columns of the buffer, in the drafter's order."""
        return self.buffer.split(self.hidden_size, dim=1)


class DraftConcurrencyGate:
    """The batch sizes a DFlash2 replica drafts at, as vLLM's dynamic speculative decoding schedule: K drafts a request
    up to max_draft_concurrency requests and none above, where a step stores the drafter's context K/V alone so that
    the next drafting step starts in sync."""

    def __init__(self, num_speculative_tokens: int, max_draft_concurrency: int) -> None:
        self.num_speculative_tokens = num_speculative_tokens
        self.max_draft_concurrency = max_draft_concurrency

    @classmethod
    def of_config(cls, speculative_config, max_num_seqs: int) -> "DraftConcurrencyGate":
        """The gate of an engine's speculative config: its schedule's first range drafts, every batch without one."""
        schedule = speculative_config.num_speculative_tokens_per_batch_size
        if schedule is None:
            max_draft_concurrency = max_num_seqs
        elif not schedule:
            max_draft_concurrency = 0
        else:
            max_draft_concurrency = schedule[0][1]

        return cls(speculative_config.num_speculative_tokens, max_draft_concurrency)

    def schedule(self, max_num_seqs: int) -> list[tuple[int, int, int]]:
        """vLLM's num_speculative_tokens_per_batch_size of an engine of max_num_seqs requests."""
        drafting_range = (1, min(self.max_draft_concurrency, max_num_seqs), self.num_speculative_tokens)
        if self.max_draft_concurrency >= max_num_seqs:
            return [drafting_range]

        return [drafting_range, (self.max_draft_concurrency + 1, max_num_seqs, 0)]


class BudgetedGraphCapture:
    """vLLM's V2 runner's CUDA graph capture, the memory of every graph it takes (the target's verify and the drafter's
    step graphs on the PDL runner, the target's plain decode and mixed graphs) charged to the worker's graph budget."""

    budget: ClassVar[GraphMemoryBudget | None] = None  # the worker's, made as its GPU backend installs

    @classmethod
    def install(cls) -> None:
        """Patch vLLM's capture_model to charge the graph memory it measures to a budget made for the worker."""
        cls.budget = GraphMemoryBudget()
        if getattr(GPUModelRunner.capture_model, "_pear_budgeted_capture", False):
            return
        vllm_capture_model = GPUModelRunner.capture_model

        def capture_model(runner, *, profile_only=False):
            # a profiling capture's graphs are released before the engine captures its own: they charge a throwaway
            # budget
            worker_budget = cls.budget
            cls.budget = GraphMemoryBudget() if profile_only else worker_budget

            try:
                charged_bytes = worker_budget.used_bytes
                torch.cuda.empty_cache()
                eager_bytes = cls.default_pool_bytes()
                graph_bytes = vllm_capture_model(runner, profile_only=profile_only)
            finally:
                cls.budget = worker_budget

            # vLLM measures the device's free memory, which also drops by the eager tensors its warmups and eager breaks
            # leave in the default pool; the PDL runners charged their own pools as they captured
            if not profile_only:
                eager_bytes = cls.default_pool_bytes() - eager_bytes
                step_graph_bytes = worker_budget.used_bytes - charged_bytes
                graph_bytes_left = graph_bytes - eager_bytes - step_graph_bytes
                worker_budget.charge("vLLM's decode and mixed graphs", max(graph_bytes_left, 0))

            return graph_bytes

        capture_model._pear_budgeted_capture = True
        GPUModelRunner.capture_model = capture_model

    @staticmethod
    def default_pool_bytes() -> int:
        """The bytes the current device's allocator reserves outside every private pool."""
        stats = torch.cuda.memory_stats_as_nested_dict()
        if not stats:
            return 0

        private_pools = stats.get("reserved_bytes_by_private_pools", {}).values()

        return stats["reserved_bytes"]["all"]["current"] - sum(pool["all"]["current"] for pool in private_pools)


class CaptureGuardedGraphs(CudaGraphManager):
    """vLLM's CUDA graph manager that withdraws a failed capture from dispatch before it cleans the capture up."""

    def capture(self, create_forward_fn: CreateForwardFn, progress_bar_desc: str, *, stream: torch.cuda.Stream) -> None:
        """Run vLLM's capture, claiming the FULL recording it has not published yet so that a failure can reset it."""
        recording = self.recording = local()  # the bucket vLLM last chose a capture stream for, in this thread
        pending_bucket = None
        origin = None
        forward_error = None

        def capture_start(graph):
            nonlocal pending_bucket, origin
            # the hook is the process's: it takes only the bucket armed in this worker thread, on its capture stream
            bucket = getattr(recording, "bucket", None)
            if bucket is not None and GraphRecording.is_recording(bucket[1]):
                # vLLM has published the bucket before this one, and publishes this one after the forward
                pending_bucket = bucket[0], graph
                origin = bucket[1]
                del recording.bucket

        def capture_end(graph):
            nonlocal origin
            if pending_bucket is not None and graph is pending_bucket[1]:
                origin = None

        def retire_recording():
            if pending_bucket is not None:
                desc, graph = pending_bucket
                self.graphs[desc] = graph
                # a failure in the start hook skips torch's exit of the graph context and leaves CUDA in capture
                if origin is not None:
                    GraphRecording.end_interrupted(graph, origin)

        def prepare(desc):
            forward = create_forward_fn(desc)

            def run(mode):
                nonlocal forward_error
                # vLLM records a FULL bucket in FULL mode, after its warmup in NONE
                needs_prefetch_join = mode == CUDAGraphMode.FULL

                # the forward and vLLM's prefetch join after it both belong on the recording stream
                if origin is not None:
                    torch.cuda.set_stream(origin)

                # the next bucket stages on this stream, also where vLLM reuses the forward for a piecewise graph
                with (
                    self.capture_guard(get_offloader().join_after_forward) if needs_prefetch_join else nullcontext(),
                    torch.cuda.stream(torch.cuda.current_stream()),
                ):
                    try:
                        return forward(mode)
                    except BaseException as error:
                        forward_error = error
                        raise

            return run

        try:
            with (
                self.capture_guard(retire_recording),
                torch.cuda.graphs.register_graph_capture_start_hook(capture_start),
                torch.cuda.graphs.register_graph_capture_end_hook(capture_end),
            ):
                super().capture(prepare, progress_bar_desc, stream=stream)
        finally:
            del self.recording
            # the exit of the capture can replace the forward's error while its traceback still holds the private pool's
            # tensors
            if forward_error is not None:
                CaptureTracebacks.clear(forward_error)

    def run_fullgraph(self, desc: BatchExecutionDescriptor):
        """Replay a published FULL graph, refusing a descriptor dispatched before the graphs were withdrawn."""
        if not self._graphs_captured:
            raise AssertionError(f"No captured FULL graph for {desc}")

        return super().run_fullgraph(desc)

    def release_graphs(self) -> None:
        """Withdraw the graphs from dispatch before resetting them, and keep the ones not reset for a retry."""
        # a traceback can hold the graphs, and their reset callbacks can enter this manager again
        graphs, self.graphs = self.graphs, {}

        try:
            super().release_graphs()

            for desc in tuple(graphs):
                graphs[desc].reset()
                del graphs[desc]
        except BaseException:
            self.graphs.update(graphs)
            raise

    @contextmanager
    def capture_guard(self, cleanup: Callable[[], None], *, retires_capture: bool = False) -> Iterator[None]:
        """Withdraw the graphs when the guarded capture fails, run cleanup and re-raise the capture's own error, with a
        note of a cleanup that failed too."""
        try:
            yield
        except BaseException as capture_error:
            self._graphs_captured = False

            try:
                cleanup()
            except Exception as cleanup_error:
                capture_error.add_note(f"CUDA graph cleanup failed: {cleanup_error}")
            finally:
                # a kept traceback must let go of the forward's scratch even when retiring the graphs needs a retry
                if retires_capture:
                    CaptureTracebacks.clear(capture_error)
            raise

    def _capture_stream(self, desc: BatchExecutionDescriptor) -> torch.cuda.Stream:
        # arms the recording hook as vLLM chooses the stream of a FULL bucket
        stream = super()._capture_stream(desc)
        self.recording.bucket = desc, stream

        return stream


class WorkerGraphRelease(Enum):
    """The state of the worker's most recent graph release."""

    IDLE = auto()  # no release under way
    DRAINING = auto()  # a release is retiring the graphs
    INTERRUPTED = auto()  # a release failed part-way: the next capture finishes it first


class PDLStepGraphs(CaptureGuardedGraphs):
    """vLLM's CUDA graph manager whose speculative step graphs, the FULL graphs of its widest uniform decode query (one
    a speculative request bucket), are captured and replayed by the PDL graph runner on the worker stream, every other
    graph by vLLM, all of their memory charged to the worker's graph budget."""

    def needs_capture(self) -> bool:
        return super().needs_capture() or bool(self.step_descs)

    def captured_token_counts(self) -> list[int]:
        # both owners' graphs, for the worker's adaptive verification profiler
        if not self._graphs_captured:
            return []

        counts = super().captured_token_counts()
        if self.runner is None:
            return counts

        return sorted(set(counts).union(desc.num_tokens for desc in self.step_descs.values()))

    def capture(self, create_forward_fn: CreateForwardFn, progress_bar_desc: str) -> None:
        """Capture the wider family of graphs first, so that vLLM's and the speculative steps reuse its scratch."""
        self.finish_pending_release()

        def prepare(desc):
            # the staging stream is restored before a warmup, the choice of a capture stream or the offloader's wait
            with torch.cuda.stream(torch.cuda.current_stream()):
                return create_forward_fn(desc)

        budget = BudgetedGraphCapture.budget
        stream = budget.capture_stream()
        capture_vllm = partial(super().capture, prepare, progress_bar_desc, stream=stream)
        worker_pool = partial(capture_pool, self.pool, self.vllm_config)
        step_width = max((desc.num_tokens for desc in self.step_descs.values()), default=0)
        vllm_width = max((desc.num_tokens for descs in self._capture_descs.values() for desc in descs), default=0)

        with self.capture_guard(self.release_graphs, retires_capture=True):
            if 0 < step_width < vllm_width:
                with worker_pool() as pool:
                    usage = budget.capture_usage(stream.device_index, pool)

                # the pool is observed across vLLM's capture, whose eager staging stays out of its allocation context
                with usage:
                    capture_vllm()
                budget.check("vLLM's decode and mixed graphs", 0)
                self.capture_steps(prepare, worker_pool, stream)
            else:
                if step_width:
                    self.capture_steps(prepare, worker_pool, stream)
                capture_vllm()

    def dispatch(
        self,
        num_reqs: int,
        num_tokens: int,
        uniform_token_count: int | None,
        num_active_loras: int,
        max_query_len: int | None = None,
        num_ubatches: int = 1,
    ) -> BatchExecutionDescriptor:
        """Select a uniform decode graph from vLLM's request-indexed table when the token count matches the batch."""
        if self._graphs_captured and uniform_token_count is not None and num_tokens == num_reqs * uniform_token_count:
            buckets = self._decode_descs.get((uniform_token_count, num_active_loras, num_ubatches))
            if buckets and 0 < num_reqs < len(buckets):
                return buckets[num_reqs]

        return super().dispatch(
            num_reqs, num_tokens, uniform_token_count, num_active_loras, max_query_len, num_ubatches
        )

    def run_fullgraph(self, desc: BatchExecutionDescriptor) -> None:
        if self._graphs_captured and self.runner is not None and self.step_descs.get(desc.num_reqs) == desc:
            get_offloader().sync_prev_onload()
            self.runner.replay(desc.num_reqs)
        else:
            super().run_fullgraph(desc)

    def release_graphs(self) -> None:
        """Drain and release the speculative graphs with vLLM's, before a capture takes their place."""
        if self.release_state is WorkerGraphRelease.DRAINING:
            return

        self._graphs_captured = False
        self.release_state = WorkerGraphRelease.DRAINING

        try:
            self.retire_worker_graphs()
        except BaseException:
            self.release_state = WorkerGraphRelease.INTERRUPTED
            raise

        self.release_state = WorkerGraphRelease.IDLE

    def finish_pending_release(self) -> None:
        """Finish the release a failure interrupted, and refuse a capture inside a release."""
        if self.release_state is WorkerGraphRelease.DRAINING:
            raise RuntimeError("cannot capture while worker graphs are being released")
        if self.release_state is WorkerGraphRelease.INTERRUPTED:
            self.release_graphs()

    def retire_worker_graphs(self) -> None:
        """Close the PDL runner with its graphs, then release vLLM's."""
        if self.runner is not None:
            self.runner.close()
            self.runner = None

        super().release_graphs()

    def capture_steps(
        self,
        create_forward_fn: CreateForwardFn,
        worker_pool: Callable[[], AbstractContextManager[tuple[int, int] | None]],
        stream: torch.cuda.Stream,
    ) -> None:
        """Capture the speculative buckets on the PDL runner, each one's attention state staged between its warmup and
        its recording."""
        descs = self.step_descs
        staged_forward = None
        capture_guard = self.capture_guard

        def step(num_reqs: int) -> None:
            nonlocal staged_forward
            if staged_forward is None:
                with torch.cuda.stream(stream):
                    create_forward_fn(descs[num_reqs])(CUDAGraphMode.NONE)
                staged_forward = create_forward_fn(descs[num_reqs])
                get_offloader().sync_prev_onload()
            else:
                join = get_offloader().join_after_forward
                try:
                    with capture_guard(join), torch.cuda.stream(stream):
                        staged_forward(CUDAGraphMode.FULL)
                finally:
                    staged_forward = None
                join()

        # the manager retires the other families of graphs before it lets go of a failed forward's frames
        self.runner = PDLGraphRunner(
            step, list(descs), BudgetedGraphCapture.budget, capture_pool=worker_pool, owns_capture_tracebacks=False
        )
        # the runner keeps the step, whose references to the manager only the capture needs
        create_forward_fn = capture_guard = None

    def _init_candidates(self) -> None:
        super()._init_candidates()
        self.runner: PDLGraphRunner | None = None  # the speculative steps' graphs, made by a capture
        self.release_state = WorkerGraphRelease.IDLE

        # the PDL runner keys its graphs by request count: the buckets of an adapter or of microbatches stay vLLM's,
        # under its full descriptor
        full_descs = self._capture_descs.pop(CUDAGraphMode.FULL, [])
        self.step_descs = {}
        graph_descs = []

        for desc in full_descs:
            if (
                desc.uniform_token_count == self.decode_query_len
                and desc.num_active_loras == 0
                and desc.num_ubatches == 1
            ):
                self.step_descs[desc.num_reqs] = desc
            else:
                graph_descs.append(desc)

        if graph_descs:
            self._capture_descs[CUDAGraphMode.FULL] = graph_descs


class PDLVerifyGraphs(ModelCudaGraphManager, PDLStepGraphs):
    """vLLM's graph manager of the target's forward, whose verify steps (a request's token and its drafts) the PDL graph
    runner captures, and whose FULL graphs leave the drafter's anchors in the target's anchor buffer alone."""

    @classmethod
    def install(cls) -> None:
        """Make vLLM's V2 runner manage the target's graphs with this class."""
        model_runner.ModelCudaGraphManager = cls

    def capture(self, model, *args, **kwargs) -> None:
        # the model captured before is retired before this capture binds its anchors or its final norm's destination
        self.finish_pending_release()

        # vLLM's persistent copies of the anchors are the anchor buffer's own columns: a FULL graph's copy of the
        # anchors into them is a copy of a view onto itself, which records no kernel
        decoder = model.get_language_model().model
        if getattr(decoder, "anchors", None) is not None:
            self.aux_hidden_states = list(decoder.anchors.columns())
        norm = getattr(decoder, "norm", None)
        uses_destination = isinstance(norm, Tp1FinalNorm) and self.ubatch_runner is None
        if uses_destination:
            norm.capture_destination = lambda: self.hidden_states

        try:
            super().capture(model, *args, **kwargs)
        finally:
            if uses_destination:
                norm.capture_destination = None

        if self.use_aux_hidden_state_outputs:
            token_counts = {desc.num_tokens for desc in (*self.step_descs.values(), *self.graphs)}
            self.output_views = {
                rows: (self.hidden_states[:rows], [column[:rows] for column in self.aux_hidden_states])
                for rows in token_counts
            }

    def run_fullgraph(self, desc: BatchExecutionDescriptor):
        """Replay into the persistent buffers and return the target's views of this token count."""
        if not self.use_aux_hidden_state_outputs:
            return super().run_fullgraph(desc)

        PDLStepGraphs.run_fullgraph(self, desc)

        # a trace of the replay can keep this frame after a release: the tensors are borrowed in the return alone
        return self.output_views[desc.num_tokens][0], self.output_views[desc.num_tokens][1].copy()

    def retire_worker_graphs(self) -> None:
        # the output views go once the target's replays and graph resets are over
        super().retire_worker_graphs()
        self.output_views = {}


class PDLDraftGraphs(DFlashCudaGraphManager, PDLStepGraphs):
    """vLLM's DFlash graph manager of the drafter's FULL step (the context K/V of the committed tokens, the query
    forward and the sampling of the drafts), captured by the PDL graph runner."""


class ContextCommitGraphs(CaptureGuardedGraphs):
    """vLLM's FULL graphs of the drafter's context commit past the draft cutoff, where a step drafts nothing and only
    combines its anchors and stores its context K/V: one context row per request, at the target's decode request sizes
    above the cutoff."""

    def __init__(
        self, vllm_config, device: torch.device, cudagraph_mode: CUDAGraphMode, max_draft_concurrency: int
    ) -> None:
        decode_sizes = vllm_config.compilation_config.decode_cudagraph_capture_request_sizes or ()
        super().__init__(
            vllm_config,
            device,
            cudagraph_mode,
            decode_query_lens={1: vllm_config.scheduler_config.max_num_seqs},
            decode_request_sizes=[size for size in decode_sizes if size > max_draft_concurrency],
        )

    def capture(self, commit_context: Callable[[int, int], None]) -> None:
        """Capture commit_context over each size's rows, which reads and writes the drafter's persistent buffers."""
        stream = BudgetedGraphCapture.budget.capture_stream()

        # a warmup can queue work on other streams before the first graph exists
        with (
            self.capture_guard(self.release_graphs, retires_capture=True),
            self.capture_guard(lambda: torch.cuda.synchronize(stream.device_index)),
        ):
            super().capture(
                lambda desc: lambda cg_mode: commit_context(0, desc.num_tokens),
                "Capturing DFlash2 context commit CUDA graphs",
                stream=stream,
            )


class EagerShapeKernels:
    """The kernels an eager call launches across its row counts, loaded before serving by recording the call at every
    row count into CUDA graphs that never run."""

    ROWS_PER_GRAPH = 512  # row counts recorded into one graph, which bounds the host memory of a recording

    @classmethod
    def load(cls, call: Callable[[int], None], max_rows: int, stream: torch.cuda.Stream) -> None:
        """Record call(rows) for each row count from max_rows down to 1, the widest first so narrower ones reuse its
        memory."""
        # cuBLAS picks a GEMM's kernel by its row count, and a lazily loaded kernel's first launch waits for all queued
        # device work; recording a launch loads its kernel without running it
        row_counts = range(max_rows, 0, -1)
        for start in range(0, max_rows, cls.ROWS_PER_GRAPH):
            graph = torch.cuda.CUDAGraph(keep_graph=True)
            with torch.cuda.graph(graph, stream=stream):
                for num_rows in row_counts[start : start + cls.ROWS_PER_GRAPH]:
                    call(num_rows)


class Tp1DFlash2Speculator(DFlash2Speculator):
    """vLLM's DFlash2 speculator of a TP=1 target: the drafter reads the target's anchor buffer in place, its FULL step
    graphs take the drafting batch sizes alone, at the speculative request buckets, captured by the PDL runner, and
    its context commit past the cutoff replays graphs of its own."""

    def __init__(self, vllm_config, device: torch.device) -> None:
        super().__init__(vllm_config, device)
        if device.type == "cuda":
            Tp1DraftSampler.bind(self.candidate_sampler)

        self.gate = DraftConcurrencyGate.of_config(vllm_config.speculative_config, self.max_num_reqs)
        # the target's anchor buffer takes the FULL graphs' staging place at load_model; vLLM's own staging is freed
        # before the weights load
        self.has_graph_staging = self._aux_staging is not None
        self._aux_staging = None
        self.anchors: AnchorBuffers | None = None
        self.context_cudagraph_manager: ContextCommitGraphs | None = None

    def load_model(self, target_model) -> None:
        super().load_model(target_model)

        # the drafter's layers on the worker's kernels, each kind where vLLM built the layer its kernel replaces
        Tp1TokenEmbedding.bind_draft(self.model)
        self.compute_candidates = Tp1DraftCandidates.for_worker(self.model, self.device)
        Tp1DraftSelector.bind(self.model)
        Tp1DraftSwiGlu.bind(self.model)
        Tp1DraftContext.bind(self.model)
        Tp1DraftCache.bind(self.model)
        Tp1DraftConvolution.bind(self.model)
        Tp1DraftFinalNorm.bind(self.model)
        Tp1DraftAttention.bind(self.model)
        Tp1DraftNvfp4.bind(self.model)

        # a drafter on the target's own NVFP4 head projects its fp32 candidates as the target projects its logits
        target = target_model.get_language_model()
        if (
            target.logits_processor._apply_head is Tp1Nvfp4Head.project
            and self.model.lm_head is target.lm_head
            and self.model.candidate_logits_processor.head_dtype == torch.float32
        ):
            self.model.candidate_logits_processor._apply_head = Tp1Nvfp4Head.project

        self.anchors = target.model.anchors
        if self.has_graph_staging:
            self._aux_staging = self.anchors.buffer

    def init_cudagraph_manager(self, cudagraph_mode) -> None:
        # vLLM's mode, its graphs up to the cutoff alone (vLLM's: every batch size up to max_num_seqs, though no batch
        # past the cutoff drafts)
        super().init_cudagraph_manager(cudagraph_mode)
        self.query_cudagraph_manager = PDLDraftGraphs(
            self.vllm_config,
            self.device,
            self.query_cudagraph_manager.cudagraph_mode,
            decode_query_lens={self.num_query_per_req: self.gate.max_draft_concurrency},
            decode_request_sizes=Tp1GraphSizes.SPECULATIVE_REQUESTS,
        )
        self.context_cudagraph_manager = ContextCommitGraphs(
            self.vllm_config,
            self.device,
            self.query_cudagraph_manager.cudagraph_mode,
            self.gate.max_draft_concurrency,
        )

    def capture(self) -> None:
        # an admission step commits the context of any row count up to the token budget eagerly
        EagerShapeKernels.load(
            lambda num_rows: self.commit_projected_context(0, num_rows),
            self.max_num_tokens,
            BudgetedGraphCapture.budget.capture_stream(),
        )
        super().capture()

        query_graphs = self.query_cudagraph_manager
        with query_graphs.capture_guard(query_graphs.release_graphs):
            self.context_cudagraph_manager.capture(self.commit_projected_context)

    def _generate_draft(
        self,
        num_reqs,
        num_tokens_padded,
        attn_metadata,
        slot_mappings,
        num_tokens_across_dp,
        cudagraph_runtime_mode=CUDAGraphMode.NONE,
    ) -> None:
        # the proposal rows gathered on the draft stream, then their candidates projected, scored and walked
        states = self._run_model(
            num_tokens_padded, attn_metadata, slot_mappings, num_tokens_across_dp, cudagraph_runtime_mode
        )
        steps = self.num_speculative_steps
        num_samples = num_reqs * steps
        # a single request's query on this rank is its anchor, then all its mask tokens in proposal order
        if (
            num_reqs == 1
            and num_tokens_padded == steps + 1
            and self.dp_size == 1
            and attn_metadata is not None
            and not getattr(self, "sample_from_anchor", False)
        ):
            rows = states[1 : steps + 1].contiguous()
        else:
            indices = self.sample_indices[:num_samples]
            if states.is_cuda and states.dtype == torch.bfloat16 and states.ndim == 2:
                rows = torch.ops.pear_deploy_blackwell_tp1.token_embedding(indices, states)
            else:
                rows = states[indices]

        hidden = rows.view(num_reqs, self.num_speculative_steps, -1)
        ids, unary = self.compute_candidates(hidden.flatten(0, 1))
        ids = ids.view(num_reqs, self.num_speculative_steps, self.top_k)
        scores = self._score_candidates(ids, unary.view_as(ids), hidden)
        self.candidate_sampler.sample(
            ids,
            scores,
            num_reqs,
            self.sample_pos,
            self.sample_idx_mapping,
            self.temperature,
            self.seeds,
            self.draft_tokens,
            self.draft_logits,
            self.use_fp64_gumbel,
        )

        if self.enable_adaptive_verification:
            self._maybe_predict_acceptance(
                self.candidate_sampler.scores[:num_reqs].flatten(0, 1),
                self.sample_idx_mapping[:num_samples],
                self.sample_col[:num_samples],
            )

    def _prepare_graph_forward(self, num_reqs: int, attn_metadata) -> None:
        # the target's anchors projected into the drafter's context K/V, before the query's attention metadata is
        # refreshed
        if self._aux_staging is None or self._num_rejected is not None:
            return super()._prepare_graph_forward(num_reqs, attn_metadata)

        self.commit_projected_context(0, self._num_graph_context_tokens(num_reqs))
        if attn_metadata is not None and self.supports_decode_metadata_update:
            self._update_draft_decode_metadata(attn_metadata, num_reqs)

    def _prepare_graph_replay(
        self, input_batch, num_graph_reqs, last_hidden_states, aux_hidden_states, num_rejected, dummy_run
    ) -> None:
        if self._num_rejected is not None:
            return super()._prepare_graph_replay(
                input_batch, num_graph_reqs, last_hidden_states, aux_hidden_states, num_rejected, dummy_run
            )

        live_rows = 0 if dummy_run else input_batch.num_tokens
        graph_rows = self._num_graph_context_tokens(num_graph_reqs)
        if live_rows < graph_rows:
            self.mask_context_slots(live_rows, graph_rows)
        elif live_rows > graph_rows:
            self.commit_projected_context(graph_rows, live_rows)

    def _map_kernel_block_tables(self) -> None:
        """Leave the block tables of a FULL replay to the metadata update its graph captured."""

    def _update_draft_decode_metadata(self, attn_metadata, num_reqs: int) -> None:
        # the captured requests' rows are mapped before the attention builders read their kernel block ids
        for groups in self.attn_groups:
            for group in groups:
                if group.kernel_block_size is not None:
                    block_table = self.block_tables.input_block_tables[group.kv_cache_group_id]
                    group.map_to_kernel_block_table(block_table[:num_reqs])

        super()._update_draft_decode_metadata(attn_metadata, num_reqs)

    def _store_hidden_states(self, num_tokens, last_hidden_states, aux_hidden_states, num_graph_tokens=0) -> None:
        # the anchors already stand in the buffer as the drafter's input (vLLM concatenates the target's copies): a FULL
        # graph combines its first num_graph_tokens rows, a context graph a whole step's, the rest are combined here
        start = min(num_tokens, num_graph_tokens)
        if start == 0 and self.context_graph(num_tokens) is not None:
            return
        if start < num_tokens:
            combined_states = self.model.combine_hidden_states(self.anchors.buffer[start:num_tokens])
            self.hidden_states[start:num_tokens].copy_(combined_states)

    def _precompute_context_kv(self, start: int, end: int, dummy_run: bool = False) -> None:
        # a commit from the step's first row (vLLM's, right after the store, past the cutoff) replays the context graph
        # of its padded rows; the rows past the step, and a dummy run's placeholder rows, are padded to write no K/V
        desc = None if start else self.context_graph(end)
        if desc is None:
            super()._precompute_context_kv(start, end, dummy_run)
            return

        live_rows = 0 if dummy_run else end
        if live_rows < desc.num_tokens:
            self.mask_context_slots(live_rows, desc.num_tokens)
        self.context_cudagraph_manager.run_fullgraph(desc)

    def mask_context_slots(self, live_rows: int, graph_rows: int) -> None:
        """Pad the slots of a graph's rows past the live ones in every draft KV group, so that its write skips them."""
        slots = self._context_slot_mappings
        padding_rows = graph_rows - live_rows
        if (
            type(slots) is not torch.Tensor
            or not slots.is_cuda
            or slots.get_device() != torch._C._cuda_getDevice()
            or slots.stride(1) != 1
            or not 0 <= live_rows < graph_rows <= slots.size(1)
            or slots.stride(0) < padding_rows
        ):
            slots[..., live_rows:graph_rows].fill_(PAD_SLOT_ID)
            return

        # a KV group's slots are a row of int64, and every byte of the padding id is set: one memset a group
        slot_bytes = slots.element_size()
        (status,) = runtime.cudaMemset2DAsync(
            slots.data_ptr() + live_rows * slot_bytes,
            slots.stride(0) * slot_bytes,
            PAD_SLOT_ID,
            padding_rows * slot_bytes,
            slots.size(0),
            torch._C._cuda_getCurrentRawStream(-1),
        )
        if status != runtime.cudaError_t.cudaSuccess:
            raise RuntimeError(f"CUDA context slot padding failed: {status.name}")

    def commit_projected_context(self, start: int, end: int) -> None:
        """Project the anchors of rows [start, end) and store their context K/V at each draft layer's slots."""
        states = self.model.combine_hidden_states(self.anchors.buffer[start:end]).to(self.hidden_states.dtype)
        group_slots = self._context_slot_mappings[:, start:end]
        slots = group_slots[0] if self._layer_group_idx is None else [group_slots[i] for i in self._layer_group_idx]
        self.model.precompute_and_store_context_kv(states, self.context_positions[start:end], slots)

    def context_graph(self, num_rows: int) -> BatchExecutionDescriptor | None:
        """The context graph that a commit of a step's num_rows rows from its first row replays, if any."""
        if self.context_cudagraph_manager is None:
            return None

        desc = self.context_cudagraph_manager.dispatch(num_rows, num_rows, 1, 0)

        return desc if desc.cg_mode == CUDAGraphMode.FULL else None


class Tp1DFlash2SpeculatorConfig(DFlash2SpeculatorConfig):
    """vLLM's DFlash2 speculator config whose speculator drafts from a TP=1 target's anchor buffer."""

    METHOD = "pear_dflash2"
    speculator_class = "pear.models.qwen3_5.deploy.blackwell.batched.dflash_speculator.Tp1DFlash2Speculator"
