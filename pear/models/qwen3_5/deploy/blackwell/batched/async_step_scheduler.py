import gc
from collections import deque
from collections.abc import Callable
from typing import ClassVar, Optional

import torch
from vllm.v1.engine.core import EngineCore, EngineCoreProc

from pear.models.qwen3_5.rollout.nonfinite_logits import NonfiniteCheckedOutput


class GpuShadowQueue:
    """Short host tasks deferred off a step's launch path, run in order while the host waits for the GPU: a task at the
    latest at the MAX_DEFER_WAITS-th wait after its deferral."""

    MAX_DEFER_WAITS = 2  # waits a task may let pass: a host-bound replica, the GPU done at every wait, still runs it

    def __init__(self):
        self.tasks: deque[tuple[int, Callable[[], None]]] = deque()  # each with the waits counted at its deferral
        self.waits = 0

    def defer(self, task: Callable[[], None]) -> None:
        """Queue a task for the next waits for the GPU."""
        self.tasks.append((self.waits, task))

    def drain(self, gpu_event: torch.cuda.Event) -> None:
        """One wait for the GPU: the overdue tasks, then the others while gpu_event is pending."""
        self.waits += 1

        is_gpu_done = False
        while self.tasks:
            deferral_waits, task = self.tasks[0]
            is_gpu_done = is_gpu_done or gpu_event.query()
            is_overdue = self.waits - deferral_waits >= self.MAX_DEFER_WAITS
            if is_gpu_done and not is_overdue:
                return
            self.tasks.popleft()
            task()


class ShadowGarbageCollector:
    """CPython's automatic garbage collection taken off the step's launch path: from a wait for the GPU on until the
    next install, the engine's next idle wait for work or its shutdown, a collection the thresholds call for runs as a
    shadow task."""

    LONG_LIVED_SHARE = 4  # CPython's: the oldest generation waits for 1/4 as many promotions as it kept, at the least

    def __init__(self, shadow: GpuShadowQueue):
        self.shadow = shadow
        self.is_queued = False  # a collection task is queued
        self.long_lived_total = 0  # the oldest generation's objects its last collection kept: 0 before the first one
        self.long_lived_pending = 0  # the objects promoted into the oldest generation since then
        self.young_objects = 0  # the younger generations' objects at the start of the last collection of the middle one
        self.was_automatic_on: bool | None = None  # automatic collection as the first poll since a release found it
        # every collection keeps the counts, another caller's explicit ones too (vLLM's heap freeze after its warmup)
        gc.callbacks.append(self.observe)

    def poll(self) -> None:
        """Keep automatic collection off and queue a collection once the youngest generation passed its threshold."""
        # off from an install's first wait on, until the release gives back the state that wait found: a graph
        # capture's own switch restores the state it found
        if self.was_automatic_on is None:
            self.was_automatic_on = gc.isenabled()
        gc.disable()
        if not self.is_queued and self.is_youngest_due(gc.get_count(), gc.get_threshold()):
            self.is_queued = True
            self.shadow.defer(self.collect)

    def release(self) -> None:
        """Give CPython back its automatic collection as the first poll since the last release found it, until the next
        poll."""
        if self.was_automatic_on:
            gc.enable()
        self.was_automatic_on = None

    def collect(self) -> None:
        """As CPython's automatic pass does, collect nothing unless the youngest generation is still past its threshold,
        and otherwise the oldest one past its own, the oldest of all only once the objects promoted into it reach its
        LONG_LIVED_SHARE."""
        self.is_queued = False
        counts, thresholds = gc.get_count(), gc.get_threshold()
        # a collection since the poll (another caller's, or CPython's own after a release) reset the youngest count
        if not self.is_youngest_due(counts, thresholds):
            return

        oldest_generation = len(counts) - 1
        is_oldest_due = self.long_lived_pending >= self.long_lived_total // self.LONG_LIVED_SHARE
        due_generations = [
            generation
            for generation in range(1, oldest_generation + 1)
            if 0 < thresholds[generation] < counts[generation] and (generation < oldest_generation or is_oldest_due)
        ]
        gc.collect(max(due_generations, default=0))

    def observe(self, phase: str, info: dict[str, int]) -> None:
        """Count, as CPython does, the objects a collection of the oldest generation keeps and the ones a collection of
        the middle generation promotes into it (a gc callback)."""
        oldest_generation = len(gc.get_count()) - 1
        if info["generation"] == oldest_generation and phase == "stop":
            self.long_lived_total, self.long_lived_pending = len(gc.get_objects(oldest_generation)), 0
        elif info["generation"] == oldest_generation - 1 and phase == "start":
            self.young_objects = sum(len(gc.get_objects(generation)) for generation in range(oldest_generation))
        elif info["generation"] == oldest_generation - 1:
            # the collection promoted the survivors of every younger generation into the oldest one
            self.long_lived_pending += self.young_objects - info["collected"] - info["uncollectable"]

    @staticmethod
    def is_youngest_due(counts: tuple[int, ...], thresholds: tuple[int, ...]) -> bool:
        """Whether the youngest generation's count passed its threshold, CPython's trigger of a pass (none at 0)."""
        return 0 < thresholds[0] < counts[0]


class ShadowDrainingOutput(NonfiniteCheckedOutput):
    """PEAR's checked step output, whose wait for its copies first runs the host tasks deferred into the GPU's
    shadow, a due garbage collection included."""

    def get_output(self):
        scheduler = AsyncStepScheduler.instance
        scheduler.collector.poll()
        scheduler.shadow.drain(self.copy_event)

        return super().get_output()


class AsyncStepScheduler:
    """A TP1 replica's host side of vLLM's V2 step pipeline (one per process, made by install): the host tasks deferred
    into the GPU's shadow, its garbage collections among them."""

    instance: ClassVar[Optional["AsyncStepScheduler"]] = None

    def __init__(self):
        self.shadow = GpuShadowQueue()
        self.collector = ShadowGarbageCollector(self.shadow)

    @classmethod
    def install(cls) -> None:
        """Make the process's scheduler, or keep an earlier install's, and have the wait for a step's checked output
        drain its shadow tasks."""
        # one scheduler per process: an install again keeps the tasks its shadow holds and the long-lived counts of
        # its collector, the process's own; CPython collects automatically again until the new engine's first wait
        # (its build and warmup)
        if cls.instance is None:
            cls.instance = cls()
            cls.instance.hook_engine_idle()
            cls.instance.hook_engine_shutdown()
        cls.instance.collector.release()
        # the drain runs on the thread that waits for the output: the engine's own under the single-process executor
        ShadowDrainingOutput.install()

    def hook_engine_idle(self) -> None:
        """Give CPython back its automatic collection whenever vLLM's engine core idles, until the next output wait."""
        # no step to launch while the engine waits for work: a weight update, or the cyclic garbage of finished
        # requests, is collected as CPython would, not held until the next step's wait
        notify_idle = EngineCoreProc._notify_idle_state_callbacks
        collector = self.collector

        def releasing_notify_idle(engine_core):
            collector.release()
            notify_idle(engine_core)

        EngineCoreProc._notify_idle_state_callbacks = releasing_notify_idle

    def hook_engine_shutdown(self) -> None:
        """Give CPython back its automatic collection when vLLM's engine core shuts down, before its teardown."""
        # no output wait follows an engine's end: its teardown (the heap it unfreezes) and a process that outlives it
        # (an in-process engine's caller) collect as CPython would, not never again
        shutdown = EngineCore.shutdown
        collector = self.collector

        def releasing_shutdown(engine_core):
            collector.release()
            shutdown(engine_core)

        EngineCore.shutdown = releasing_shutdown
