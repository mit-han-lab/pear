from contextlib import contextmanager
from functools import partial

import pytest
import torch
from cuda.bindings import runtime
from vllm.platforms import current_platform

from pear.models.qwen3_5.deploy.blackwell.batched.async_step_scheduler import GpuShadowQueue
from pear.models.qwen3_5.deploy.blackwell.batched.extension import BlackwellTp1Extension
from pear.models.qwen3_5.deploy.blackwell.batched.pdl_cudagraph import GraphMemoryBudget, PDLGraphRunner, Tp1GraphSizes
from pear.models.qwen3_5.gpu_generation import GpuGeneration

# the graph runner's own tests capture and replay on a GPU of any generation
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graphs")

SIZES = Tp1GraphSizes.SPECULATIVE_REQUESTS  # the request buckets a runner captures
NONFINITE = (torch.nan, torch.inf, -torch.inf)  # values a replay carries through unchanged
UNWRITTEN = -1.0  # the output rows no replay may write
POOL_BYTES = 32 * 1024**2  # scratch that takes an allocator segment of its own in a graph pool
RESIDENT_BYTES = 1  # the graph memory a worker charged before a runner's


class NegatedRows:
    """A step over persistent buffers: the first count rows of its input, negated into its output."""

    def __init__(self, device):
        self.source = torch.arange(1.0, SIZES[-1] + 1, device=device)
        self.source[: len(NONFINITE)] = self.source.new_tensor(NONFINITE)
        self.output = torch.empty_like(self.source)

    def __call__(self, count: int) -> None:
        torch.neg(self.source[:count], out=self.output[:count])

    def stage(self) -> None:
        """Change every input row in place and mark every output row unwritten, as a worker does before a replay."""
        self.source.mul_(2.0)
        self.output.fill_(UNWRITTEN)

    def has_replayed(self, count: int) -> bool:
        """Whether the output holds the first count staged rows negated bit for bit, and nothing behind them."""
        written, expected = self.output[:count].view(torch.int32), (-self.source[:count]).view(torch.int32)
        return bool(torch.equal(written, expected) and (self.output[count:] == UNWRITTEN).all())


class PoolScratch:
    """A step whose scratch takes a segment of a graph pool, and the capture context that hands a runner that pool."""

    def __init__(self):
        self.pool = torch.cuda.graph_pool_handle()
        self.outputs = torch.zeros(len(SIZES), device="cuda")
        self.is_pool_active = False

    def __call__(self, count: int) -> None:
        assert self.is_pool_active == torch.cuda.is_current_stream_capturing()
        scratch = torch.empty(POOL_BYTES, dtype=torch.uint8, device="cuda")
        self.outputs[SIZES.index(count)].copy_(scratch[0].fill_(count))

    @contextmanager
    def capture_pool(self):
        self.is_pool_active = True
        try:
            yield self.pool
        finally:
            self.is_pool_active = False


class Ballast:
    """Matrix products that keep a stream busy far longer than the host needs to run on ahead of it."""

    SIZE = 4096  # rows and columns of the multiplied matrix
    PRODUCTS = 32  # products of one busy period

    def __init__(self, device):
        self.matrix = torch.eye(self.SIZE, device=device)
        self.product = torch.empty_like(self.matrix)
        self.enqueue()  # the first product loads its library, outside any busy period
        torch.cuda.current_stream().synchronize()

    def enqueue(self) -> None:
        """Queue a busy period on the current stream."""
        for _ in range(self.PRODUCTS):
            torch.mm(self.matrix, self.matrix, out=self.product)


class GateChain:
    """A step of three chained output gates over persistent buffers, which counts each capture's programmatic edges."""

    GATES = 3  # the draft, verify and commit gates, each halving its rows at a zero gate
    BLOCK = 8  # verify rows per request
    WIDTH = 16  # columns per verify row

    def __init__(self):
        self.input = torch.ones(SIZES[-1], self.BLOCK * self.WIDTH, device="cuda", dtype=torch.bfloat16)
        self.gate = torch.zeros_like(self.input)
        self.output = torch.empty_like(self.input)
        self.programmatic_edges = {}

    def __call__(self, count: int) -> None:
        output_gate, gate = torch.ops.pear_deploy_blackwell_tp1.output_gate, self.gate[:count]
        draft = output_gate(self.input[:count], gate)
        verify_rows = output_gate(draft.view(-1, self.WIDTH), gate.view(-1, self.WIDTH))
        self.output[:count].copy_(output_gate(verify_rows.view_as(draft), gate))

        if torch.cuda.is_current_stream_capturing():
            info = self.checked(runtime.cudaStreamGetCaptureInfo(torch.cuda.current_stream().cuda_stream))
            graph = info[2]
            edge_count = self.checked(runtime.cudaGraphGetEdges(graph, 0))[-1]
            edges = self.checked(runtime.cudaGraphGetEdges(graph, edge_count))[2]
            kind = int(runtime.cudaGraphDependencyType.cudaGraphDependencyTypeProgrammatic)
            self.programmatic_edges[count] = sum(edge.type in (kind, bytes([kind])) for edge in edges)

    @staticmethod
    def checked(result):
        """The values of a CUDA runtime call that succeeded."""
        assert result[0] == runtime.cudaError_t.cudaSuccess
        return result[1:]


@pytest.mark.parametrize("uses_default_stream", (False, True))
def test_each_bucket_replays_the_staged_rows_in_place_on_its_worker_stream_alone(uses_default_stream):
    worker = torch.cuda.default_stream() if uses_default_stream else torch.cuda.Stream()
    budget = GraphMemoryBudget()

    with torch.cuda.stream(worker):
        step = NegatedRows(worker.device)
        runner = PDLGraphRunner(step, SIZES, budget)
        assert torch.cuda.current_stream() == worker
        for count in SIZES:
            step.stage()
            runner.replay(count)
            assert step.has_replayed(count)

        with torch.cuda.stream(torch.cuda.Stream()), pytest.raises(RuntimeError, match="worker stream"):
            runner.replay(SIZES[0])
        runner.close()
        with pytest.raises(KeyError):
            runner.replay(SIZES[0])

    assert budget.used_bytes == 0


def test_graph_families_share_their_pool_scratch_and_return_it_with_the_last_family(monkeypatch):
    budget = GraphMemoryBudget()
    step = PoolScratch()
    # the allocator's bytes alone, whatever the driver does beside them, with room left for one segment
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (budget.LIMIT_BYTES - torch.cuda.memory_reserved(), 0))
    resident_bytes = budget.LIMIT_BYTES - POOL_BYTES - 1
    budget.charge("decode graphs", resident_bytes)

    with torch.cuda.stream(torch.cuda.Stream()):
        serving = PDLGraphRunner(step, SIZES, budget, capture_pool=step.capture_pool)
        draft = PDLGraphRunner(step, SIZES, budget, capture_pool=step.capture_pool)
        assert {graph.pool() for runner in (serving, draft) for graph in runner._graphs.values()} == {step.pool}
        serving.close()
        assert budget.used_bytes == resident_bytes + POOL_BYTES

        step.outputs.zero_()
        for count in SIZES:
            draft.replay(count)
        assert step.outputs.tolist() == list(SIZES)
        draft.close()

    torch.cuda.empty_cache()
    assert budget.used_bytes == resident_bytes


def test_shadow_tasks_overlap_a_replayed_step_and_closing_the_runner_waits_for_its_last_replay():
    shadow = GpuShadowQueue()
    worker = torch.cuda.Stream()
    runs = []

    with torch.cuda.stream(worker):
        step, ballast = NegatedRows(worker.device), Ballast(worker.device)
        runner = PDLGraphRunner(step, SIZES[:1], GraphMemoryBudget())
        step.stage()
        ballast.enqueue()
        runner.replay(SIZES[0])
        step_end = torch.cuda.Event()
        step_end.record()
        shadow.defer(partial(runs.append, "task"))

        # the host's wait for the step finds the GPU busy: the task runs in its shadow, off the launch path
        shadow.drain(step_end)
        assert runs == ["task"]
        step_end.synchronize()
        assert step.has_replayed(SIZES[0])

        # a task deferred behind a finished step waits for the next busy GPU until it is overdue
        shadow.defer(partial(runs.append, "overdue task"))
        for _ in range(GpuShadowQueue.MAX_DEFER_WAITS - 1):
            shadow.drain(step_end)
        assert len(runs) == 1
        shadow.drain(step_end)
        assert runs[-1] == "overdue task"

        step.stage()
        ballast.enqueue()
        runner.replay(SIZES[0])
        step_end.record()
        runner.close()
        assert step_end.query() and step.has_replayed(SIZES[0])


@pytest.mark.skipif(
    not GpuGeneration.DATACENTER_BLACKWELL.includes(current_platform.get_device_capability()),
    reason="the rollout's datacenter Blackwell kernels",
)
@torch.inference_mode()
def test_captured_gates_keep_their_programmatic_edges_and_replay_the_staged_rows():
    BlackwellTp1Extension.load()
    chain = GateChain()
    budget = GraphMemoryBudget()
    budget.charge("mixed graphs", RESIDENT_BYTES)

    runner = PDLGraphRunner(chain, SIZES, budget)
    assert budget.used_bytes > RESIDENT_BYTES
    assert chain.programmatic_edges == dict.fromkeys(SIZES, GateChain.GATES - 1)

    for count in reversed(SIZES):
        chain.input.fill_(count)
        chain.input[0, : len(NONFINITE)] = chain.input.new_tensor(NONFINITE)
        chain.output.fill_(UNWRITTEN)
        runner.replay(count)
        halved_rows = chain.input[:count] / 2**GateChain.GATES
        torch.testing.assert_close(chain.output[:count], halved_rows, atol=0, rtol=0, equal_nan=True)
        assert (chain.output[count:] == UNWRITTEN).all()

    runner.close()
    assert budget.used_bytes == RESIDENT_BYTES
