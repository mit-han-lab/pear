import asyncio
import os
import signal
import subprocess
import sys
import textwrap
import time
from pathlib import Path
from typing import Any

import pytest
from omegaconf import OmegaConf

from fake_sampling import GATE_CLOSED
from pear.tinker.run import TinkerRun
from pear.utils.system_utils import BYTES_PER_MIB
from tinker_rigs import MODEL, RecordingServiceClient

REPO = Path(__file__).resolve().parents[2]
HERE = str(Path(__file__).parent)  # where a worker process imports the fake sampler from
EXIT_TIMEOUT_S = 1  # the end's limit of a test's driver
DRIVER_WAIT_S = 20  # for that driver to exit, its imports included
SHIPPED_EXIT_TIMEOUT_S = 900  # the end's limit every shipped config sets


class IdleRun(TinkerRun):
    """A run that plays nothing: what its end does."""

    async def play(self, service_client, rollout) -> None:
        pass


class FailingWorkers:
    """Sampling workers whose close fails."""

    async def close(self, timeout_s: float) -> None:
        raise RuntimeError("the workers' close failed")


class Driver:
    """A driver's process, from a script run in the repository."""

    READY_LINE = "PLAYING"  # what a terminated driver's script prints once its run plays

    @staticmethod
    def run(script: str) -> tuple[subprocess.CompletedProcess, float]:
        """Runs ``script`` and returns its outcome and how long it took."""
        started_at = time.monotonic()
        result = subprocess.run(
            [sys.executable, "-c", textwrap.dedent(script)],
            cwd=REPO,
            capture_output=True,
            text=True,
            timeout=DRIVER_WAIT_S,
        )

        return result, time.monotonic() - started_at

    @classmethod
    def terminate(cls, script: str, is_group: bool = False, before: Any = None) -> tuple[int, str, str, float, int]:
        """Runs ``script`` until READY_LINE, calls ``before``, sends a SIGTERM (to its own process group with
        ``is_group``) and returns its exit status, output, error output, seconds to end after the signal and pid."""
        process = subprocess.Popen(
            [sys.executable, "-c", textwrap.dedent(script)],
            cwd=REPO,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=dict(os.environ, PYTHONPATH=os.pathsep.join(filter(None, [HERE, os.environ.get("PYTHONPATH")]))),
            start_new_session=is_group,
        )
        lines = []
        for line in process.stdout:
            lines.append(line)
            if line.strip() == cls.READY_LINE:
                break

        def next_line() -> str:
            lines.append(process.stdout.readline())
            return lines[-1]

        if before is not None:
            before(lines, next_line)
        terminated_at = time.monotonic()

        if is_group:
            os.killpg(process.pid, signal.SIGTERM)
        else:
            process.send_signal(signal.SIGTERM)

        try:
            out, err = process.communicate(timeout=DRIVER_WAIT_S)
        except subprocess.TimeoutExpired:  # a driver that did not end: killed, not left behind
            process.kill()
            out, err = process.communicate()
        return process.returncode, "".join(lines) + out, err, time.monotonic() - terminated_at, process.pid


class TestRunEnd:
    def test_the_session_closes_even_when_the_workers_close_fails(self):
        run = IdleRun(OmegaConf.create({}))
        run._workers = FailingWorkers()
        service_client = RecordingServiceClient()

        with pytest.raises(RuntimeError, match="the workers' close failed"):
            asyncio.run(run._close(service_client, "errored"))

        assert service_client.close_statuses == ["errored"]

    def test_only_the_driver_s_end_is_timed(self):
        run = IdleRun(OmegaConf.create({"trainer": {"exit_timeout_s": EXIT_TIMEOUT_S}}))

        run._begin_exit()  # a test's process: no watchdog armed

        assert not run._is_exiting


class TestDriverExit:
    def test_a_driver_whose_end_hangs_dumps_its_stacks_and_exits_within_its_limit(self):
        result, exit_s = Driver.run(
            f"""
            import time

            from omegaconf import OmegaConf

            from pear.tinker.run import TinkerRun


            class IdleRun(TinkerRun):
                async def play(self, service_client, rollout):
                    pass


            run = IdleRun(OmegaConf.create({{"trainer": {{"exit_timeout_s": {EXIT_TIMEOUT_S}}}}}))
            run._has_exit_watchdog = True
            run._begin_exit()
            time.sleep({2 * DRIVER_WAIT_S})  # an end that does not come within the test's wait
            """
        )

        assert result.returncode != 0 and exit_s < DRIVER_WAIT_S
        assert "Timeout" in result.stderr and "most recent call first" in result.stderr

    @pytest.mark.parametrize("outcome", ["errored", "success"])
    def test_an_evaluation_s_driver_on_its_shipped_config_times_its_end_and_closes_its_session(self, outcome):
        # the evaluation's entry point, its config as Hydra composes it: no Ray cluster and no servers, a recording
        # service in Tinker's place; its play fails or ends
        result, exit_s = Driver.run(
            f"""
            import sys

            import hydra

            sys.path.insert(0, "tests/tinker")
            from pear.tinker import run as run_module
            from pear.tinker.evaluation import EmbodiedEvaluation
            from tinker_rigs import RecordingServiceClient, StandIns


            class NoCluster:
                def init(self, **arguments):
                    pass

                def shutdown(self):
                    print("RAY_SHUTDOWN")


            class Evaluation(EmbodiedEvaluation):
                async def play(self, service_client, rollout):
                    if {outcome!r} == "errored":
                        raise RuntimeError("the evaluation failed")


            service_client = RecordingServiceClient()
            run_module.ray = NoCluster()
            run_module.Rollout = lambda config, renderer: None
            run_module.tinker.ServiceClient = lambda: service_client
            overrides = [
                "run_dir=/runs/an_evaluation",
                "model.name={MODEL}",
                "model.renderer=tml_v0",
                "model.max_context=65536",
                "rollout.tool_config_path=/a/tool_config.yaml",
                "rollout.max_response_tokens=60000",
                "rollout.max_inflight_sessions=8",
                "trainer.eval_step=0",
            ]
            with hydra.initialize_config_dir(config_dir="{REPO / "pear" / "configs" / "tinker"}", version_base=None):
                config = hydra.compose("embodied", overrides=overrides)

            try:
                Evaluation(config).run()
            except RuntimeError as failure:
                print("RAISED", failure)
            print("CLOSED", service_client.close_statuses)
            """
        )

        assert result.returncode == 0 and exit_s < DRIVER_WAIT_S, result.stderr
        assert f"the process ends within {SHIPPED_EXIT_TIMEOUT_S} s" in result.stderr
        lines = result.stdout.splitlines()
        assert f"CLOSED ['{outcome}']" in lines and "RAY_SHUTDOWN" in lines
        assert ("RAISED the evaluation failed" in lines) == (outcome == "errored")


class TestTermination:
    # a driver whose run plays for ever, its play a fake one, its workers fake ones that record their end, its
    # service a recording one; no Ray cluster and no servers
    SCRIPT = """
        import asyncio
        import sys

        from omegaconf import OmegaConf

        sys.path.insert(0, "tests/tinker")
        from pear.tinker import run as run_module
        from pear.tinker.run import TinkerRun
        from tinker_rigs import RecordingServiceClient, StandIns


        class NoCluster:
            def init(self, **arguments):
                pass

            def shutdown(self):
                print("RAY_SHUTDOWN", flush=True)


        class EndingWorkers:
            def end_restarts(self):
                print("RESTARTS_ENDED", flush=True)

            async def close(self, timeout_s):
                print(f"WORKERS_CLOSED within {{timeout_s}}", flush=True)


        class EndlessRun(TinkerRun):
            async def play(self, service_client, rollout):
                self._workers = EndingWorkers()
                print("PLAYING", flush=True)
                while {is_blocking}:  # the event loop held, as an update's data are built
                    sum(range(1000))
                try:
                    await asyncio.Event().wait()
                except asyncio.CancelledError:
                    await asyncio.sleep({cleanup_s})  # the play's own end: its groups winding down
                    raise


        class PrintingServiceClient(RecordingServiceClient):
            def close(self, status):
                print(f"SESSION_CLOSED {{status}}", flush=True)
                return super().close(status)


        TinkerRun.TERMINATE_EXIT_S = {exit_s}
        run_module.ray = NoCluster()
        run_module.Rollout = lambda config, renderer: None
        run_module.tinker.ServiceClient = PrintingServiceClient
        model = {{"name": "{model}", "renderer": "tml_v0"}}
        trainer = {{"exit_timeout_s": {shipped_exit_s}}}
        EndlessRun(OmegaConf.create({{"model": model, "trainer": trainer, "ray_init": {{}}}})).run()
        """
    QUICK_CLEANUP_S = 0.0
    HUNG_CLEANUP_S = 3600.0  # a play whose end never comes
    TEST_EXIT_S = 2.0  # the hard limit a test sets in place of TERMINATE_EXIT_S
    SLACK_S = 10.0  # beyond a limit: the interpreter's own exit, a loaded machine

    @classmethod
    def script(cls, cleanup_s: float, exit_s: float, is_blocking: bool = False) -> str:
        return cls.SCRIPT.format(
            cleanup_s=cleanup_s,
            exit_s=exit_s,
            is_blocking=is_blocking,
            model=MODEL,
            shipped_exit_s=SHIPPED_EXIT_TIMEOUT_S,
        )

    def test_a_sigterm_cancels_the_run_closes_the_workers_and_the_session_quickly_and_exits_143(self):
        script = self.script(self.QUICK_CLEANUP_S, TinkerRun.TERMINATE_EXIT_S)

        status, out, err, exit_s, _ = Driver.terminate(script)

        assert status == TinkerRun.TERMINATED_STATUS and exit_s < TinkerRun.TERMINATE_EXIT_S, err
        lines = out.splitlines()
        assert "RESTARTS_ENDED" in lines and f"WORKERS_CLOSED within {TinkerRun.TERMINATE_CLOSE_S}" in lines
        assert "SESSION_CLOSED interrupted" in lines and "RAY_SHUTDOWN" in lines
        assert "TERMINATED by a SIGTERM" in err

    def test_a_sigterm_whose_end_hangs_exits_at_its_limit_with_the_stacks(self):
        script = self.script(self.HUNG_CLEANUP_S, self.TEST_EXIT_S)

        status, out, err, exit_s, _ = Driver.terminate(script)

        assert status == 1 and exit_s < self.TEST_EXIT_S + self.SLACK_S  # 1: faulthandler's hard exit
        assert "Timeout" in err and "most recent call first" in err
        assert "SESSION_CLOSED" not in out  # the hung end never reached the session's close

    def test_a_sigterm_while_the_event_loop_is_held_starts_the_limit_as_it_comes(self):
        # the event loop never runs again: only a limit started by the signal's own handler ends the process
        script = self.script(self.QUICK_CLEANUP_S, self.TEST_EXIT_S, is_blocking=True)

        status, out, err, exit_s, _ = Driver.terminate(script)

        assert status == 1 and exit_s < self.TEST_EXIT_S + self.SLACK_S  # 1: faulthandler's hard exit
        assert "Timeout" in err and "most recent call first" in err


class Gone:
    @staticmethod
    def group(group_id: int) -> bool:
        """Whether no process is left in the process group: every one ended and reaped."""
        try:
            os.killpg(group_id, 0)
        except ProcessLookupError:
            return True
        return False


class TestProcessGroupTermination:
    # a driver whose run's requests hang on real sampling worker processes (the fake sampler's); the SIGTERM reaches
    # the whole process group, the workers included, as a job's end does
    SCRIPT = """
        import asyncio
        import sys

        import tinker
        from omegaconf import OmegaConf

        sys.path.insert(0, "tests/tinker")
        from fake_sampling import HANG, FakeSampler
        from pear.tinker import run as run_module
        from pear.tinker.run import TinkerRun
        from pear.tinker.sampling_workers import SamplingWorkers
        from tinker_rigs import RecordingServiceClient, StandIns


        class NoCluster:
            def init(self, **arguments):
                pass

            def shutdown(self):
                pass


        lost = SamplingWorkers._lost


        def reported_lost(workers, worker, code):  # the driver's word that it filed a worker's loss
            lost(workers, worker, code)
            print("LOST", worker.index, flush=True)


        SamplingWorkers._lost = reported_lost


        class WorkerRun(TinkerRun):
            async def play(self, service_client, rollout):
                factory = "fake_sampling:FakeSampler.from_handle"
                self._workers = SamplingWorkers({worker_n}, **{settings}, client_factory=factory)
                await self._workers.start(FakeSampler.handle("session-1", "w0", gate_dir={gate_dir!r}), 0)
                params = tinker.SamplingParams(max_tokens=3)
                prompt = tinker.ModelInput.from_ints([HANG, 1, 2])
                requests = [
                    asyncio.create_task(self._workers.lane(lane, 0).sample(prompt=prompt, num_samples=1, sampling_params=params))
                    for lane in range({worker_n})
                ]
                await asyncio.sleep({settle_s})
                print("PIDS", *(worker.process.pid for worker in self._workers._workers if worker.process), flush=True)
                print("PLAYING", flush=True)
                await asyncio.gather(*requests, return_exceptions=True)  # a lost worker fails its request alone
                await asyncio.Event().wait()  # the run goes on, as a real one goes on past a lost worker


        run_module.ray = NoCluster()
        run_module.Rollout = lambda config, renderer: None
        run_module.tinker.ServiceClient = RecordingServiceClient
        model = {{"name": "{model}", "renderer": "tml_v0"}}
        trainer = {{"exit_timeout_s": {shipped_exit_s}}}
        WorkerRun(OmegaConf.create({{"model": model, "trainer": trainer, "ray_init": {{}}}})).run()
        """
    WORKER_N = 2
    # a worker restarts at once, were it to: its stall and heartbeat no longer than the test
    SETTINGS = {
        "max_restarts": 3,
        "heartbeat_s": 0.2,
        "stall_s": 1.0,
        "request_timeout_s": 600.0,
        "send_budget_bytes": BYTES_PER_MIB,
    }
    SETTLE_S = 0.5  # for the requests to reach their workers
    REAP_S = 5.0  # for the ended processes to be reaped

    GATE_POLL_S = 0.05

    @staticmethod
    def pids_of(lines: list[str]) -> list[int]:
        [pids_line] = [line for line in lines if line.startswith("PIDS")]
        return [int(pid) for pid in pids_line.split()[1:]]

    @pytest.mark.parametrize("is_loss_first", [False, True])
    def test_a_job_s_sigterm_ends_the_driver_and_its_workers_none_started_again_none_left(
        self, tmp_path, is_loss_first
    ):
        script = self.SCRIPT.format(
            worker_n=self.WORKER_N,
            settings=self.SETTINGS,
            settle_s=self.SETTLE_S,
            gate_dir=str(tmp_path),
            model=MODEL,
            shipped_exit_s=SHIPPED_EXIT_TIMEOUT_S,
        )

        def workers_lost_first(lines: list[str], next_line: Any) -> None:
            # the workers lost, their loss filed by the driver and their new processes up, waiting for their handle,
            # before the job's SIGTERM comes
            (tmp_path / GATE_CLOSED).touch()
            for pid in self.pids_of(lines):
                os.kill(pid, signal.SIGTERM)
            lost_n = 0
            while lost_n < self.WORKER_N:
                lost_n += next_line().startswith("LOST")
            deadline = time.monotonic() + DRIVER_WAIT_S
            while len(list(tmp_path.glob("*.waiting"))) < self.WORKER_N and time.monotonic() < deadline:
                time.sleep(self.GATE_POLL_S)

        before = workers_lost_first if is_loss_first else None
        status, out, err, exit_s, driver_pid = Driver.terminate(script, is_group=True, before=before)

        assert status == TinkerRun.TERMINATED_STATUS and exit_s < TinkerRun.TERMINATE_EXIT_S, err
        lines = out.splitlines()
        assert len(self.pids_of(lines)) == self.WORKER_N
        if is_loss_first:  # each loss filed before the SIGTERM (the handshake), each restart's process waiting
            assert len(list(tmp_path.glob("*.waiting"))) == self.WORKER_N
        # none started again: the start logs "started: pid" only once a process took its handle
        assert err.count("started: pid") == self.WORKER_N
        # no process of the group left, the restarts' new ones included
        deadline = time.monotonic() + self.REAP_S
        while not Gone.group(driver_pid) and time.monotonic() < deadline:
            time.sleep(self.SETTLE_S)
        assert Gone.group(driver_pid)


class TestTerminationPaths:
    # a driver whose SIGTERM comes from within (TERM_AT: where), at a point of the run's start or end; its parts are
    # fakes that print what they do, one of them may fail (FAILING) and its workers' close may hold the event loop
    SCRIPT = """
        import asyncio
        import os
        import signal
        import sys
        import time

        from omegaconf import OmegaConf

        sys.path.insert(0, "tests/tinker")
        from pear.tinker import run as run_module
        from pear.tinker.run import TinkerRun
        from tinker_rigs import RecordingServiceClient, StandIns

        TERM_AT, FAILING, PLAY, CLOSE_HANGS = {term_at!r}, {failing!r}, {play!r}, {close_hangs}


        def term(at):
            if TERM_AT == at:
                os.kill(os.getpid(), signal.SIGTERM)  # the signal comes now: its handler runs right after


        class NoCluster:
            def init(self, **arguments):
                term("ray_init")

            def shutdown(self):
                print("RAY_SHUTDOWN", flush=True)
                if FAILING == "ray":
                    raise RuntimeError("Ray's shutdown failed")


        class Workers:
            def end_restarts(self):
                pass

            async def close(self, timeout_s):
                print("WORKERS_CLOSING", flush=True)
                if CLOSE_HANGS:
                    time.sleep({hang_s})  # an end the event loop cannot cancel
                if FAILING == "workers":
                    raise RuntimeError("the workers' close failed")


        class ServiceClient(RecordingServiceClient):
            def __init__(self):
                super().__init__()
                print("SESSION_MADE", flush=True)
                term("service_client")

            def close(self, status):
                print(f"SESSION_CLOSED {{status}}", flush=True)
                if FAILING == "session":
                    raise RuntimeError("the session's close failed")
                return super().close(status)


        class ScriptedRun(TinkerRun):
            async def play(self, service_client, rollout):
                self._workers = Workers()
                print("PLAYING", flush=True)
                if PLAY == "fail":
                    raise RuntimeError("the play failed")
                if PLAY == "endless":
                    term("playing")
                    await asyncio.Event().wait()


        get_renderer = run_module.renderers.get_renderer
        # the renderer's modules imported before the run starts: a cold import after the signal would count against the
        # quick end's limit, and on a loaded machine it alone outlasts it
        get_renderer("tml_v0", run_module.get_tokenizer("{model}"))


        def renderer_of(*arguments):
            term("renderer")
            return get_renderer(*arguments)


        log_info = run_module.logger.info


        def logged(message, *arguments):
            if message.startswith("EXIT"):
                term("begin_exit")  # past _begin_exit's look at whether the end is timed, before its limit is set
            log_info(message, *arguments)


        TinkerRun.TERMINATE_EXIT_S = {exit_s}
        run_module.ray = NoCluster()
        run_module.Rollout = lambda config, renderer: None
        run_module.tinker.ServiceClient = ServiceClient
        run_module.renderers.get_renderer = renderer_of
        run_module.logger.info = logged
        model = {{"name": "{model}", "renderer": "tml_v0"}}
        trainer = {{"exit_timeout_s": {shipped_exit_s}}}
        ScriptedRun(OmegaConf.create({{"model": model, "trainer": trainer, "ray_init": {{}}}})).run()
        """
    TEST_EXIT_S = 2.0  # the hard limit a test sets in place of TERMINATE_EXIT_S
    HANG_S = 3600.0  # a workers' close that never ends
    SLACK_S = 10.0  # beyond a limit: the interpreter's own exit, a loaded machine

    @classmethod
    def run(cls, term_at: str, failing: str = "none", play: str = "endless", close_hangs: bool = False):
        script = cls.SCRIPT.format(
            term_at=term_at,
            failing=failing,
            play=play,
            close_hangs=close_hangs,
            hang_s=cls.HANG_S,
            exit_s=cls.TEST_EXIT_S,
            model=MODEL,
            shipped_exit_s=SHIPPED_EXIT_TIMEOUT_S,
        )
        result, exit_s = Driver.run(script)
        return result.returncode, result.stdout.splitlines(), result.stderr, exit_s

    def test_a_sigterm_as_the_ordinary_end_sets_its_limit_keeps_its_own_shorter_one(self):
        # the run's play ends, its end begins and is timed at the shipped limit; the SIGTERM comes in between, and the
        # end then hangs: the SIGTERM's limit ends the process, not the shipped one
        status, lines, err, exit_s = self.run("begin_exit", play="return", close_hangs=True)

        assert status == 1 and exit_s < self.TEST_EXIT_S + self.SLACK_S, err  # 1: faulthandler's hard exit
        assert "WORKERS_CLOSING" in lines and "Timeout" in err

    @pytest.mark.parametrize("failing", ["workers", "session", "ray"])
    def test_after_a_sigterm_a_part_of_the_end_that_fails_leaves_the_status_a_sigterm_s(self, failing):
        status, lines, err, exit_s = self.run("playing", failing=failing)

        assert status == TinkerRun.TERMINATED_STATUS, err
        assert "SESSION_CLOSED interrupted" in lines and "RAY_SHUTDOWN" in lines
        # a session's close that fails is logged where it fails; the others reach the run's end
        logged = "the session's close failed" if failing == "session" else "the run's end after a SIGTERM failed"
        assert logged in err

    @pytest.mark.parametrize("failing", ["none", "ray"])
    def test_without_a_sigterm_the_run_s_failure_is_raised(self, failing):
        status, lines, err, _ = self.run("none", failing=failing, play="fail")

        assert status != 0 and status != TinkerRun.TERMINATED_STATUS
        assert "RuntimeError: the play failed" in err and "SESSION_CLOSED errored" in lines

    @pytest.mark.parametrize("term_at", ["ray_init", "renderer", "service_client"])
    def test_a_sigterm_as_the_run_starts_starts_nothing_more(self, term_at):
        status, lines, err, exit_s = self.run(term_at)

        assert status == TinkerRun.TERMINATED_STATUS and exit_s < self.TEST_EXIT_S + self.SLACK_S, err
        assert "PLAYING" not in lines  # no play: no sampling, no update
        # a session made as the signal came is closed; none is made after it
        expected_session = ["SESSION_MADE", "SESSION_CLOSED interrupted"] if term_at == "service_client" else []
        assert [line for line in lines if line.startswith("SESSION")] == expected_session
