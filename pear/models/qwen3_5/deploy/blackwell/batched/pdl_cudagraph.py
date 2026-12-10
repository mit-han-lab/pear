import gc
import traceback
import weakref
from builtins import BaseExceptionGroup
from collections.abc import Callable, Iterator, Sequence
from contextlib import AbstractContextManager, contextmanager, nullcontext
from typing import TypeVar

import torch
from cuda.bindings import runtime

_ContextValue = TypeVar("_ContextValue")


class Tp1GraphSizes:
    """The request buckets for full decode graphs and the token buckets for piecewise mixed graphs."""

    SPECULATIVE_REQUESTS = (1, 4, 8, 16, 32, 64)  # requests whose entire draft, verify and commit step is captured
    DECODE_REQUESTS = (1, 2, 4, 8, 16, 32, 48, 64, 96, 128, 192, 256, 384, 512)  # requests of a single-token decode
    # tokens of a mixed step: a prompt tail and one or two state blocks alongside the live decode rows
    MIXED_TOKENS = (4, 8, 16, 32, 64, 96, 128, 192, 256, 384, 512, 768, 1024, 1280, 1664, 2048, 2560, 3328)

    @classmethod
    def configure(cls, compilation_config: dict, max_num_seqs: int, max_num_batched_tokens: int) -> None:
        """Set the worker's full decode and piecewise prefill sizes within its scheduler limits."""
        decode_limit = min(max_num_seqs, max_num_batched_tokens)
        if decode_limit < 1:
            raise ValueError("the scheduler needs positive request and token limits")

        compilation_config.setdefault("cudagraph_mode", "FULL_AND_PIECEWISE")
        compilation_config.setdefault("max_decode_cudagraph_capture_tokens", cls.DECODE_REQUESTS[-1])
        compilation_config["decode_cudagraph_capture_request_sizes"] = sorted(
            {min(size, decode_limit) for size in cls.DECODE_REQUESTS}
        )
        compilation_config["prefill_cudagraph_capture_token_sizes"] = [
            size for size in cls.MIXED_TOKENS if size <= max_num_batched_tokens
        ]


class GraphMemoryBudget:
    """A worker's aggregate graph memory and the capture streams on which its pools reuse scratch."""

    LIMIT_BYTES = 3 * (1024**3) // 2  # exclusive upper bound of all graph families together

    def __init__(self) -> None:
        self._graph_bytes = 0
        self._pool_baselines: dict[tuple[int, tuple[int, int]], int] = {}
        self._side_streams: dict[int, torch.cuda.Stream] = {}

    @property
    def used_bytes(self) -> int:
        """Count graph pool growth for as long as the allocator retains the segments on their device."""
        total_bytes = self._graph_bytes
        device_stats = {}

        for key, baseline in tuple(self._pool_baselines.items()):
            device, pool = key
            # pool reservations can change between allocator reads on the same device
            if device not in device_stats:
                device_stats[device] = torch.cuda.memory_stats_as_nested_dict(device)

            pool_bytes = self._pool_bytes(device_stats[device], pool)
            if not pool_bytes:
                del self._pool_baselines[key]
            elif pool_bytes < baseline:
                self._pool_baselines[key] = pool_bytes
            else:
                total_bytes += pool_bytes - baseline

        return total_bytes

    def capture_stream(self) -> torch.cuda.Stream:
        """Return the worker stream or the device's shared side stream for a default-stream worker."""
        stream = torch.cuda.current_stream()
        if stream.cuda_stream:
            return stream

        device = stream.device_index
        if device not in self._side_streams:
            self._side_streams[device] = torch.cuda.Stream(device=device)

        return self._side_streams[device]

    def charge(self, name: str, num_bytes: int) -> None:
        """Account for a measured graph allocation if it fits the remaining budget."""
        self.check(name, num_bytes)
        self._graph_bytes += num_bytes

    def reserve(self, name: str, num_bytes: int, owner: object) -> weakref.finalize:
        """Return a release callback for a charge that lasts at most as long as its owner."""
        self.check(name, num_bytes)
        release = weakref.finalize(owner, self._release, num_bytes)
        self._graph_bytes += num_bytes

        return release

    def check(self, name: str, num_bytes: int) -> None:
        """Check whether the current capture can fit alongside the worker's resident graphs."""
        if num_bytes < 0:
            raise ValueError(f"{name} has a negative graph allocation of {num_bytes} bytes")

        total_bytes = self.used_bytes + num_bytes
        if total_bytes >= self.LIMIT_BYTES:
            raise MemoryError(f"{name} brings graph memory to {total_bytes} bytes with a limit of {self.LIMIT_BYTES}")

    @contextmanager
    def capture_usage(self, device: int, pool: tuple[int, int]) -> Iterator[tuple[int, int]]:
        """Sample allocator reservations and track graph pool segments retained even when recording fails."""
        allocator_bytes, pool_bytes = self.reserved_bytes(device, pool)

        try:
            yield allocator_bytes, pool_bytes
        finally:
            # only the part of the original reservation still present before recording can offset new segments
            key = (device, pool)
            self._pool_baselines[key] = min(pool_bytes, self._pool_baselines.get(key, pool_bytes))

    @classmethod
    def reserved_bytes(cls, device: int, pool: tuple[int, int]) -> tuple[int, int]:
        """Read the worker's allocator and private pool reservations from the same sample."""
        stats = torch.cuda.memory_stats_as_nested_dict(device)
        return stats["reserved_bytes"]["all"]["current"], cls._pool_bytes(stats, pool)

    def _release(self, num_bytes: int) -> None:
        self._graph_bytes -= num_bytes

    @staticmethod
    def _pool_bytes(stats: dict, pool: tuple[int, int]) -> int:
        """A private pool's reserved bytes in a device's allocator statistics, 0 once the allocator dropped it."""
        pool_stats = stats.get("reserved_bytes_by_private_pools", {}).get(pool)
        return pool_stats["all"]["current"] if pool_stats else 0


class CaptureTracebacks:
    """Release locals from a failed capture and the operator errors it wraps."""

    @staticmethod
    def clear(error: BaseException) -> None:
        """Clear the frames the capture ran in the tracebacks of the error, its causes, contexts and group members."""
        capture_frames = {frame for frame, _ in traceback.walk_tb(error.__traceback__)}
        pending_failures = [error]
        visited_ids = set()

        while pending_failures:
            failure = pending_failures.pop()
            if id(failure) in visited_ids:
                continue
            visited_ids.add(id(failure))
            pending_failures.extend(link for link in (failure.__cause__, failure.__context__) if link is not None)
            if isinstance(failure, BaseExceptionGroup):
                pending_failures.extend(failure.exceptions)

            # a retry can inherit an unrelated caller error whose frames still belong to its observer
            for frame, _ in traceback.walk_tb(failure.__traceback__):
                if any(parent in capture_frames for parent, _ in traceback.walk_stack(frame)):
                    try:
                        frame.clear()
                    except RuntimeError:
                        pass  # the capture or its cleanup is still executing this frame


class GraphRecording:
    """The state of a CUDA recording and its recovery on the stream that owns it."""

    @classmethod
    def end_interrupted(cls, graph: torch.cuda.CUDAGraph, stream: torch.cuda.Stream) -> None:
        """End a live or invalidated recording on its origin without instantiating the graph."""
        if cls.is_recording(stream):
            with torch.cuda.stream(stream):
                graph.capture_end_pre()

    @staticmethod
    def is_recording(stream: torch.cuda.Stream) -> bool:
        """Check whether CUDA has an active or invalidated recording on this stream."""
        status, state = runtime.cudaStreamIsCapturing(stream.cuda_stream)
        return (
            status == runtime.cudaError_t.cudaSuccess
            and state != runtime.cudaStreamCaptureStatus.cudaStreamCaptureStatusNone
        )


class PDLGraphRunner:
    """Full speculative step graphs on the worker stream, with default-stream steps following the current stream."""

    def __init__(
        self,
        step: Callable[[int], None],
        request_sizes: Sequence[int],
        budget: GraphMemoryBudget,
        *,
        capture_pool: Callable[[], AbstractContextManager[tuple[int, int] | None]] | None = None,
        owns_capture_tracebacks: bool = True,
    ) -> None:
        """Warm up and capture the bound step over its persistent input and output buffers with inactive requests."""
        try:
            sizes = sorted(set(request_sizes), reverse=True)
            max_requests = Tp1GraphSizes.SPECULATIVE_REQUESTS[-1]
            if not sizes or sizes[-1] < 1 or sizes[0] > max_requests:
                raise ValueError(f"speculative graph request counts must be in [1, {max_requests}]")

            self._worker_stream = torch.cuda.current_stream()
            self._worker_device = self._worker_stream.device_index
            self._worker_handle = self._worker_stream.cuda_stream
            self._graphs: dict[int, torch.cuda.CUDAGraph] = {}
            self._pending_resets: list[torch.cuda.CUDAGraph] = []
            self._owned_pool: torch.cuda.MemPool | None = None
            self._replay_finalizer: weakref.finalize | None = None

            # operators may already hold the worker's stream handle; the legacy default stream needs a side stream
            capture_stream = budget.capture_stream()
            if self._worker_handle == 0:
                capture_stream.wait_stream(self._worker_stream)

            self._step = step

            try:
                # restoring worker state can fail after the last graph uploads
                with (
                    torch.cuda.stream(capture_stream),
                    torch.inference_mode(),
                    self._capture_context(torch.random.fork_rng(devices=[capture_stream.device]), "RNG fork"),
                ):
                    capture_bytes = self._capture(sizes, budget, capture_stream, capture_pool)

                # pool exit and RNG restoration can enqueue capture-stream work after the final upload
                capture_stream.synchronize()
                self._reservation = budget.reserve("speculative graphs", capture_bytes, self)
            except BaseException as capture_error:
                self._retire_failed_capture(capture_error, owns_capture_tracebacks)
                raise
        finally:
            # an observer can retain this frame after the capture and its caller-owned pool retire
            del step, capture_pool

    def replay(self, padded_num_requests: int) -> None:
        """Replay the selected bucket after the worker stages inputs and masks any inactive requests in place."""
        if (
            torch._C._cuda_getDevice() != self._worker_device
            or torch._C._cuda_getCurrentRawStream(-1) != self._worker_handle
        ):
            raise RuntimeError("speculative graphs must replay on their worker stream")

        graph = self._graphs[padded_num_requests]
        if self._replay_finalizer is None:
            # drain before the bound step's buffers and the older budget reservation can be released
            self._replay_finalizer = weakref.finalize(self, self._worker_stream.synchronize)

        graph.replay()

    def close(self) -> None:
        """Drain pending replays before releasing the captured buffers, graphs and their budget charge."""
        if self._graphs or self._pending_resets:
            self._reset_graphs()
            self._reservation()

    def _capture(
        self,
        sizes: list[int],
        budget: GraphMemoryBudget,
        capture_stream: torch.cuda.Stream,
        capture_pool: Callable[[], AbstractContextManager[tuple[int, int] | None]] | None,
    ) -> int:
        """Record each bucket while its warmup's launch plan is current, sharing scratch from largest to smallest."""
        device_growth = allocator_growth = pool_growth = 0
        capture_bytes = 0

        for size in sizes:
            with torch.cuda.stream(capture_stream):
                self._step(size)

            if size == sizes[0]:
                torch.cuda.synchronize()
                if torch.compiler.config.force_cudagraph_gc:
                    gc.collect()

                # retire unused device and pinned-host segments before this pool is captured again
                torch.cuda.empty_cache()
                torch.accelerator.empty_host_cache()
            else:
                capture_stream.synchronize()

            # exclude eager staging between captures while retaining native and allocator growth across buckets
            with (
                self._capture_pool(capture_pool, capture_stream) as pool,
                budget.capture_usage(self._worker_device, pool) as (reserved_before, pool_before),
            ):
                free_before, _ = torch.cuda.mem_get_info()
                self._capture_bucket(size, pool)
                free_after, _ = torch.cuda.mem_get_info()
                reserved_after, pool_after = budget.reserved_bytes(self._worker_device, pool)

            device_growth += free_before - free_after
            allocator_growth += reserved_after - reserved_before
            pool_growth += pool_after - pool_before

            # outputs can retain pool segments after graph retirement, so charge only other growth to the runner
            native_growth = max(0, device_growth - allocator_growth)
            allocator_bytes = allocator_growth - pool_growth
            capture_bytes = max(capture_bytes, max(0, allocator_bytes) + native_growth)
            budget.check("speculative graphs", capture_bytes)

        return capture_bytes

    @contextmanager
    def _capture_pool(
        self, factory: Callable[[], AbstractContextManager[tuple[int, int] | None]] | None, stream: torch.cuda.Stream
    ) -> Iterator[tuple[int, int]]:
        """Share the runner's scratch across buckets whose capture context supplies no pool."""
        context = nullcontext() if factory is None else factory()

        # a caller's context can select another device before the runner creates the pool or records its bucket
        with self._capture_context(context, "pool") as pool, torch.cuda.stream(stream):
            if pool is None:
                if self._owned_pool is None:
                    self._owned_pool = torch.cuda.MemPool()
                pool = self._owned_pool.id

            yield pool

    def _capture_bucket(self, size: int, pool: tuple[int, int]) -> None:
        """Record one bucket's step into a graph of the pool and upload its executable on the worker stream."""
        graph = self._graphs[size] = torch.cuda.CUDAGraph()
        origin = torch.cuda.current_stream()

        try:
            graph.capture_begin(pool=pool)
            # a capture-start hook can leave its own stream current
            torch.cuda.set_stream(origin)
            self._step(size)
            # a forward can join its side stream while leaving it current
            torch.cuda.set_stream(origin)
            graph.capture_end()
            torch.cuda.set_stream(origin)
        except BaseException as error:
            try:
                torch.cuda.set_stream(origin)
                GraphRecording.end_interrupted(graph, origin)
            except Exception as cleanup_error:
                error.add_note(f"Ending the interrupted capture failed: {cleanup_error!r}")
            raise

        # capture hooks can retain the template and defer creation of its executable
        if not getattr(graph, "_has_graph_exec", True):
            with torch.cuda.stream(self._worker_stream):
                graph.instantiate()

        # upload on the replay stream with the kernel launches' captured programmatic dependencies
        (status,) = runtime.cudaGraphUpload(graph.raw_cuda_graph_exec(), self._worker_handle)
        if status != runtime.cudaError_t.cudaSuccess:
            runtime.cudaGetLastError()
            raise RuntimeError(f"CUDA graph upload failed for {size} requests: {status.name}")

        self._worker_stream.synchronize()

    def _retire_failed_capture(self, capture_error: BaseException, owns_capture_tracebacks: bool) -> None:
        """Drain the device and reset the buckets of a capture that failed, its error kept for the caller."""
        try:
            torch.cuda.synchronize(self._worker_device)
        except Exception as drain_error:
            capture_error.add_note(f"Draining the speculative capture device failed: {drain_error}")

        try:
            self._reset_graphs(capture_error)
        finally:
            if owns_capture_tracebacks:
                CaptureTracebacks.clear(capture_error)

    def _reset_graphs(self, capture_error: BaseException | None = None) -> None:
        """Reset every graph once the worker stream ran its pending replays, then drop the step and the owned pool."""
        # withdraw every bucket before the stream wait or destruction callbacks can reenter the runner
        graphs, self._pending_resets = self._pending_resets, []
        graphs.extend(self._graphs.values())
        self._graphs.clear()

        try:
            if self._replay_finalizer is not None and self._replay_finalizer.alive:
                self._worker_stream.synchronize()
                self._replay_finalizer.detach()

            while graphs:
                try:
                    graphs[-1].reset()
                except Exception as reset_error:
                    if capture_error is None:
                        raise
                    capture_error.add_note(f"Resetting a speculative graph after capture failed: {reset_error}")

                graphs.pop()
        finally:
            self._pending_resets = graphs

        del self._step
        self._owned_pool = None

    @staticmethod
    @contextmanager
    def _capture_context(context: AbstractContextManager[_ContextValue], name: str) -> Iterator[_ContextValue]:
        """Keep the bucket failure visible after the capture context handles it."""
        value = context.__enter__()

        try:
            yield value
        except BaseException as capture_error:
            try:
                context.__exit__(type(capture_error), capture_error, capture_error.__traceback__)
            except Exception as cleanup_error:
                if cleanup_error is not capture_error:
                    capture_error.add_note(f"Exiting the failed CUDA graph capture {name} raised {cleanup_error!r}")
            raise
        else:
            context.__exit__(None, None, None)
