import gc
import weakref
from contextlib import contextmanager, nullcontext
from itertools import cycle
from types import SimpleNamespace

import pytest
import torch

from pear.models.qwen3_5.deploy.blackwell.batched.pdl_cudagraph import (
    GraphMemoryBudget,
    GraphRecording,
    PDLGraphRunner,
    Tp1GraphSizes,
)

POOL = (0, 1)  # a private allocator pool's id, as torch.cuda.MemPool gives it


class GraphOwner:
    """The lifetime of one capture in a worker's graph budget."""


class Scripted:
    """A callable that logs its calls under its name, then raises its error or returns its result."""

    def __init__(self, name="", log=None, result=None, error=None):
        self.name, self.result, self.error = name, result, error
        self.log = [] if log is None else log

    def __call__(self, *args, **kwargs):
        self.log.append((self.name, *args))
        if self.error is not None:
            raise self.error

        return self.result


class PoolContext:
    """A caller's capture pool context, whose exit records what it receives, then raises its error or suppresses."""

    def __init__(self, pool, exit_error=None):
        self.pool, self.exit_error = pool, exit_error
        self.exits = []

    def __enter__(self):
        return self.pool

    def __exit__(self, *exception) -> bool:
        self.exits.append(exception)
        if self.exit_error is not None:
            raise self.exit_error

        return True


class FakeStreams:
    """torch.cuda's current stream as a value that set_stream and the stream scope switch."""

    def __init__(self, monkeypatch, stream):
        self.current = stream
        monkeypatch.setattr(torch.cuda, "current_stream", lambda: self.current)
        monkeypatch.setattr(torch.cuda, "set_stream", self.set)
        monkeypatch.setattr(torch.cuda, "stream", self.scope)

    def set(self, stream) -> None:
        self.current = stream

    @contextmanager
    def scope(self, stream):
        previous_stream, self.current = self.current, stream
        try:
            yield
        finally:
            self.current = previous_stream


class StreamedPool:
    """A capture pool context entered on a stream of its own, and the pools a runner makes where it supplies none."""

    def __init__(self, streams: FakeStreams, capture_stream, supplies_pool: bool):
        self.streams, self.capture_stream, self.supplies_pool = streams, capture_stream, supplies_pool
        self.stream = object()  # the stream the context leaves current while it is entered
        self.owned_pools = []

    @contextmanager
    def context(self):
        with self.streams.scope(self.stream):
            yield POOL if self.supplies_pool else None
            assert self.streams.current is self.stream

    def create(self) -> SimpleNamespace:
        """torch.cuda.MemPool's stand-in: the runner's own pool, made on the capture stream."""
        assert self.streams.current is self.capture_stream
        self.owned_pools.append(SimpleNamespace(id=POOL))
        return self.owned_pools[-1]


class JoinedForward:
    """A step that leaves a side stream current and fails, as a forward that joined a second stream does."""

    def __init__(self, streams: FakeStreams, origin):
        self.streams, self.origin = streams, origin
        self.side_stream = object()

    def __call__(self, count: int) -> None:
        assert self.streams.current is self.origin
        self.streams.set(self.side_stream)
        raise ValueError("joined forward failed")


class AllocatorStats:
    """A device's allocator counters, as torch.cuda.memory_stats_as_nested_dict gives them."""

    def __init__(self, baseline: dict, pools: tuple, devices: tuple):
        self.baseline = baseline
        self.samples = {device: cycle(pools) for device in devices}  # the pool that holds an extra byte at each read
        self.reads = []

    def __call__(self, device: int) -> dict:
        self.reads.append(device)
        pool = next(self.samples[device])
        return self.of(self.baseline | {pool: self.baseline[pool] + 1})

    @staticmethod
    def of(pool_sizes: dict) -> dict:
        """The counters of a device with these private pool reservations."""
        return {
            "reserved_bytes": {"all": {"current": sum(pool_sizes.values())}},
            "reserved_bytes_by_private_pools": {pool: {"all": {"current": size}} for pool, size in pool_sizes.items()},
        }


@pytest.mark.parametrize("cleanup_type", (OSError, RuntimeError, KeyboardInterrupt))
def test_pool_cleanup_preserves_the_recording_error_or_process_interrupt(monkeypatch, cleanup_type):
    failure = RuntimeError("capture interrupted")
    cleanup_error = failure if cleanup_type is RuntimeError else cleanup_type("pool cleanup failed")
    context = PoolContext(POOL, exit_error=cleanup_error)
    runner = PDLGraphRunner.__new__(PDLGraphRunner)
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: nullcontext())

    expected = cleanup_error if cleanup_type is KeyboardInterrupt else failure
    with pytest.raises(type(expected)) as caught, runner._capture_pool(lambda: context, None):
        raise failure

    assert caught.value is expected
    expected_notes = [f"Exiting the failed CUDA graph capture pool raised {cleanup_error!r}"]
    assert getattr(failure, "__notes__", []) == (expected_notes if cleanup_type is OSError else [])


@pytest.mark.parametrize("supplies_pool", (False, True))
def test_pool_cleanup_receives_the_recording_or_allocation_error(monkeypatch, supplies_pool):
    failure = RuntimeError("capture interrupted")
    context = PoolContext(POOL if supplies_pool else None)
    runner = PDLGraphRunner.__new__(PDLGraphRunner)
    runner._owned_pool = None
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: nullcontext())
    monkeypatch.setattr(torch.cuda, "MemPool", Scripted(error=failure))

    with pytest.raises(RuntimeError) as caught, runner._capture_pool(lambda: context, None) as pool:
        assert supplies_pool and pool == POOL
        raise failure

    assert caught.value is failure
    ((kind, error, traceback),) = context.exits
    assert kind is RuntimeError and error is failure and traceback is not None


@pytest.mark.parametrize("supplies_pool", (False, True))
def test_recording_restores_the_pool_context_stream_on_exit(monkeypatch, supplies_pool):
    capture_stream = SimpleNamespace(synchronize=lambda: None)
    streams = FakeStreams(monkeypatch, capture_stream)
    pool = StreamedPool(streams, capture_stream, supplies_pool)
    records = []
    monkeypatch.setattr(torch.cuda, "MemPool", pool.create)
    runner = PDLGraphRunner.__new__(PDLGraphRunner)
    runner._owned_pool = None
    runner._worker_device = 0
    runner._step = Scripted()
    monkeypatch.setattr(runner, "_capture_bucket", lambda size, pool: records.append((size, pool, streams.current)))
    for release in ("synchronize", "empty_cache"):
        monkeypatch.setattr(torch.cuda, release, Scripted())
    monkeypatch.setattr(torch.accelerator, "empty_host_cache", Scripted())
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (0, 0))
    monkeypatch.setattr(GraphMemoryBudget, "reserved_bytes", lambda *args: (0, 0))
    budget = GraphMemoryBudget()
    monkeypatch.setattr(budget, "check", Scripted())

    sizes = list(reversed(Tp1GraphSizes.SPECULATIVE_REQUESTS[:2]))
    runner._capture(sizes, budget, capture_stream, pool.context)

    assert records == [(size, POOL, capture_stream) for size in sizes]
    assert streams.current is capture_stream
    assert len(pool.owned_pools) == int(not supplies_pool)


@pytest.mark.parametrize("phase", ("sizes", "worker", "capture_stream", "wait"))
def test_setup_error_releases_bound_inputs_before_capture(monkeypatch, phase):
    setup_error = RuntimeError("stream setup failed")
    errors = dict.fromkeys(("worker", "capture_stream", "wait")) | {phase: setup_error}
    worker = SimpleNamespace(cuda_stream=0, device_index=0)
    capture_stream = SimpleNamespace(wait_stream=Scripted(error=errors["wait"]))
    budget = GraphMemoryBudget()
    capture = Scripted()
    monkeypatch.setattr(torch.cuda, "current_stream", Scripted(result=worker, error=errors["worker"]))
    monkeypatch.setattr(budget, "capture_stream", Scripted(result=capture_stream, error=errors["capture_stream"]))
    monkeypatch.setattr(PDLGraphRunner, "_capture", capture)
    capture_pool = Scripted(error=AssertionError("capture pool entered before stream setup"))
    pool_factory_ref = weakref.ref(capture_pool)
    source = torch.tensor([torch.nan, torch.inf, -torch.inf])
    input_ref = weakref.ref(source)
    sizes = () if phase == "sizes" else (1,)

    with pytest.raises(ValueError if phase == "sizes" else RuntimeError) as failure:
        PDLGraphRunner(source.mul, sizes, budget, capture_pool=capture_pool)
    del source, capture_pool

    assert failure.value.__traceback__ is not None
    if phase != "sizes":
        assert failure.value is setup_error
    assert not capture.log
    assert pool_factory_ref() is None
    assert input_ref() is None
    assert budget.used_bytes == 0


@pytest.mark.parametrize("has_cleanup_error", (False, True))
def test_failed_start_restores_the_origin_and_preserves_the_hook_error(monkeypatch, has_cleanup_error):
    failure = ValueError("start hook interrupted")
    cleanup_error = RuntimeError("capture invalidated") if has_cleanup_error else None
    calls = []
    graph = SimpleNamespace(capture_begin=Scripted(error=failure), capture_end=Scripted("capture_end", calls))
    origin = object()
    monkeypatch.setattr(torch.cuda, "CUDAGraph", lambda: graph)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: origin)
    monkeypatch.setattr(torch.cuda, "set_stream", Scripted("restore", calls))
    monkeypatch.setattr(GraphRecording, "end_interrupted", Scripted("end", calls, error=cleanup_error))
    runner = PDLGraphRunner.__new__(PDLGraphRunner)
    runner._graphs = {}

    with pytest.raises(ValueError) as caught:
        runner._capture_bucket(1, POOL)

    assert caught.value is failure
    assert calls == [("restore", origin), ("end", graph, origin)]
    assert bool(getattr(failure, "__notes__", ())) == has_cleanup_error


@pytest.mark.parametrize("phase", ("warmup", "recording"))
def test_failed_forward_restores_the_origin_before_cleanup(monkeypatch, phase):
    origin = object()
    streams = FakeStreams(monkeypatch, origin)
    capture_ends = []
    graph = SimpleNamespace(capture_begin=Scripted(), capture_end=Scripted())
    monkeypatch.setattr(GraphRecording, "end_interrupted", lambda *args: capture_ends.append(streams.current))
    monkeypatch.setattr(torch.cuda, "CUDAGraph", lambda: graph)
    runner = PDLGraphRunner.__new__(PDLGraphRunner)
    runner._graphs = {}
    runner._step = JoinedForward(streams, origin)

    with pytest.raises(ValueError, match="joined forward failed"):
        if phase == "warmup":
            runner._capture([1], GraphMemoryBudget(), origin, nullcontext)
        else:
            runner._capture_bucket(1, POOL)

    assert streams.current is origin
    assert capture_ends == ([origin] if phase == "recording" else [])
    assert not graph.capture_end.log


@pytest.mark.parametrize("recaptures_pool", (False, True))
def test_released_segments_cannot_offset_later_growth_in_the_same_pool(monkeypatch, recaptures_pool):
    budget = GraphMemoryBudget()
    initial_bytes = budget.LIMIT_BYTES
    pool_bytes = initial_bytes
    monkeypatch.setattr(torch.cuda, "memory_stats_as_nested_dict", lambda _: AllocatorStats.of({POOL: pool_bytes}))

    with budget.capture_usage(0, POOL):
        pool_bytes += 1
    assert budget.used_bytes == 1

    pool_bytes = initial_bytes - 1
    if recaptures_pool:
        with budget.capture_usage(0, POOL):
            pool_bytes = initial_bytes
    else:
        assert budget.used_bytes == 0
        pool_bytes = initial_bytes

    assert budget.used_bytes == 1


@pytest.mark.parametrize("first_pool_grows", (True, False))
def test_admission_observes_one_allocator_snapshot_per_device(monkeypatch, first_pool_grows):
    budget = GraphMemoryBudget()
    first_pool, second_pool = POOL, (1, 0)
    devices = (0, 1)
    baseline = {first_pool: 1, second_pool: 1}
    monkeypatch.setattr(torch.cuda, "memory_stats_as_nested_dict", lambda device: AllocatorStats.of(baseline))
    budget.charge("resident graphs", budget.LIMIT_BYTES - len(devices) - 1)
    for device in devices:
        for pool in baseline:
            with budget.capture_usage(device, pool):
                pass

    # the same extra byte can reside in either private pool between allocator samples
    pools = (first_pool, second_pool) if first_pool_grows else (second_pool, first_pool)
    allocator = AllocatorStats(baseline, pools, devices)
    monkeypatch.setattr(torch.cuda, "memory_stats_as_nested_dict", allocator)
    budget.check("verify", 0)
    with pytest.raises(MemoryError, match="verify"):
        budget.check("verify", 1)

    assert sorted(allocator.reads) == sorted((*devices, *devices))


def test_a_retired_pool_returns_only_its_own_charge():
    budget = GraphMemoryBudget()
    budget.charge("mixed graphs", 1)
    draft_owner, decode_owner = GraphOwner(), GraphOwner()
    release = budget.reserve("draft capture", 1, draft_owner)
    budget.reserve("decode capture", 1, decode_owner)

    release()
    release()
    assert budget.used_bytes == 2

    owner = weakref.ref(decode_owner)
    decode_owner.cycle = decode_owner
    del decode_owner
    gc.collect()
    assert owner() is None and budget.used_bytes == 1


def test_a_refused_reservation_leaves_room_for_a_smaller_graph():
    budget = GraphMemoryBudget()
    owner = GraphOwner()
    with pytest.raises(MemoryError):
        budget.reserve("too large", budget.LIMIT_BYTES, owner)

    budget.reserve("resident", budget.LIMIT_BYTES - 1, owner)
    with pytest.raises(ValueError):
        budget.reserve("invalid", -1, owner)

    assert budget.used_bytes == budget.LIMIT_BYTES - 1


def test_the_worker_caps_decode_requests_and_mixed_tokens_independently():
    seq_limit = Tp1GraphSizes.DECODE_REQUESTS[-1] - 1
    token_limit = Tp1GraphSizes.MIXED_TOKENS[-1] - 1
    config = {}

    Tp1GraphSizes.configure(config, seq_limit, token_limit)

    assert config["decode_cudagraph_capture_request_sizes"] == [*Tp1GraphSizes.DECODE_REQUESTS[:-1], seq_limit]
    assert config["prefill_cudagraph_capture_token_sizes"] == list(Tp1GraphSizes.MIXED_TOKENS[:-1])
