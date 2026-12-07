import json
import os
import time

from pear.monitor.driver_log import DriverLog

BATCH_GROUPS = 129  # the groups a step trains on
FILLER_BYTES = 1_200_000  # the log a rollout writes after its gen line: three times the first window
T0 = time.mktime((2026, 10, 4, 0, 0, 0, 0, 0, -1))  # an earlier launch's last lines
LAUNCHED = T0 + 1800  # this launch's tracker starts
T1 = T0 + 3600  # this launch's step begins
RAY_PREFIX = "\x1b[36m(TaskRunnerV1 pid=1, ip=192.0.2.1)\x1b[0m "  # a line a Ray worker's driver wrote
# a step's trainer-side timers in a launch's metrics file, and the seconds they add up to
TIMERS = {"timing_s/old_log_prob": 30.0, "timing_s/adv": 1.0, "timing_s/update_actor": 200.0, "timing_s/gen": 900.0}
TIMERS_S = 231.0
# a step's times in the run's one metrics file: its wait for the batch, and the whole step
STEP_TIMES = {"time/wait_s": 700.0, "time/step_s": 950.0}
STEP_TIMES_S = 250.0


class FakeDriverLog:
    """A synthetic driver log in train.log's format: the driver's stamped lines (phases, sampler polls) and filler, each
    after a prefix: a Ray worker's, or none for a driver that logs in its own process."""

    def __init__(self, path, prefix: str = RAY_PREFIX) -> None:
        self.path = path
        self.prefix = prefix  # what comes before a line's level and stamp
        self.lines: list[str] = []

    def phase(self, at: float, name: str) -> "FakeDriverLog":
        return self.stamped(at, f"phase {name}")

    def poll(self, at: float, running: int, finished: int) -> "FakeDriverLog":
        return self.stamped(at, f"pending: 0, running: {running}, finished: {finished}, failure: 0")

    def filler(self, at: float) -> "FakeDriverLog":
        size = 0
        while size < FILLER_BYTES:
            self.stamped(at, "episode finished " + "x" * 100)
            size += len(self.lines[-1])
        return self

    def stamped(self, at: float, body: str) -> "FakeDriverLog":
        stamp = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(at))
        self.lines.append(f"{self.prefix}INFO:{stamp},529:{body}")
        return self

    def write(self) -> str:
        self.path.write_text("\n".join(self.lines) + "\n")
        return str(self.path)


class FakeMetrics:
    """A synthetic metrics file: a record per line, the first one cut as in a tail read from a file's middle."""

    CUT_LINE = '{"step": 0, "da'

    @classmethod
    def write(cls, path, records: list[dict], at: float = T1) -> None:
        """Writes ``records`` to ``path``, last modified ``at``."""
        path.write_text(cls.CUT_LINE + "\n" + "".join(json.dumps(record) + "\n" for record in records))
        os.utime(path, (at, at))


def test_the_gen_phase_is_read_from_a_line_far_back_in_the_log(tmp_path):
    log = FakeDriverLog(tmp_path / "train.log").phase(T1, "step").phase(T1, "gen").filler(T1 + 60)

    state = DriverLog.read(log.poll(T1 + 2400, 600, 90).write(), BATCH_GROUPS, LAUNCHED)

    assert (state.phase, state.phase_start) == ("gen", T1)
    assert (state.available_group_n, state.inflight_group_n) == (90, 600)
    assert not state.is_training


def test_the_training_started_at_the_first_phase_after_gen(tmp_path):
    log = FakeDriverLog(tmp_path / "train.log").phase(T1, "step").phase(T1, "gen").filler(T1 + 60)
    log.poll(T1 + 2340, 600, 140).phase(T1 + 2400, "old_log_prob").filler(T1 + 2460)

    state = DriverLog.read(log.phase(T1 + 2700, "update_actor").write(), BATCH_GROUPS, LAUNCHED)

    assert (state.phase, state.phase_start, state.training_start) == ("update_actor", T1 + 2700, T1 + 2400)
    assert state.available_group_n == 140 - BATCH_GROUPS  # the trainer took its batch after the poll


def test_the_lines_of_an_earlier_launch_are_left_out(tmp_path):
    # a cold start: the earlier launch's gen line and its last poll, then this launch's lines without a phase yet
    log = FakeDriverLog(tmp_path / "train.log").phase(T0, "gen").poll(T0 + 60, 500, 70).filler(LAUNCHED + 60)

    state = DriverLog.read(log.write(), BATCH_GROUPS, LAUNCHED)

    fields = (state.phase, state.phase_start, state.available_group_n, state.inflight_group_n)
    assert fields == (None, None, None, None)


def test_this_launch_s_step_is_read_past_the_lines_of_an_earlier_launch(tmp_path):
    log = FakeDriverLog(tmp_path / "train.log").phase(T0, "update_actor").poll(T0 + 60, 500, 70).filler(LAUNCHED + 60)
    log.phase(T1, "step").phase(T1, "gen").poll(T1 + 60, 600, 10)

    state = DriverLog.read(log.write(), BATCH_GROUPS, LAUNCHED)

    assert (state.phase, state.phase_start, state.available_group_n) == ("gen", T1, 10)


def test_a_driver_s_own_lines_without_a_ray_prefix_are_read(tmp_path):
    log = FakeDriverLog(tmp_path / "train.log", prefix="").phase(T1, "gen").filler(T1 + 60)

    state = DriverLog.read(log.poll(T1 + 2400, 512, 40).write(), BATCH_GROUPS, LAUNCHED)

    assert (state.phase, state.phase_start) == ("gen", T1)
    assert (state.available_group_n, state.inflight_group_n) == (40, 512)


def test_a_step_s_training_is_timed_by_the_run_s_one_metrics_file_of_flat_records(tmp_path):
    FakeMetrics.write(tmp_path / "metrics.jsonl", [{"step": 1, **STEP_TIMES}, {"step": 2, "rollout/groups": 9}])
    log = FakeDriverLog(tmp_path / "train.log", prefix="").phase(T1, "gen").poll(T1 + 60, 512, 140)
    log.phase(T1 + 120, "update_actor")

    state = DriverLog.read(log.phase(T1 + 300, "save_checkpoint").write(), BATCH_GROUPS, LAUNCHED)

    assert state.is_training
    assert (state.phase, state.phase_start, state.training_start) == ("save_checkpoint", T1 + 300, T1 + 120)
    assert state.expected_training_s == STEP_TIMES_S  # the last record with the step's times
    assert state.available_group_n == 140 - BATCH_GROUPS


def test_a_step_s_training_is_timed_by_the_timers_of_the_newest_launch_s_metrics_file(tmp_path):
    FakeMetrics.write(tmp_path / "metrics_2.jsonl", [{"step": 2, "data": TIMERS}], at=T1)
    FakeMetrics.write(tmp_path / "metrics_1.jsonl", [{"step": 1, "data": {"timing_s/update_actor": 1.0}}], at=T0)
    FakeMetrics.write(tmp_path / "metrics.jsonl", [{"step": 2, **STEP_TIMES}])  # a launch's files come first
    log = FakeDriverLog(tmp_path / "train.log").phase(T1, "step").phase(T1, "gen")

    state = DriverLog.read(log.phase(T1 + 60, "old_log_prob").write(), BATCH_GROUPS, LAUNCHED)

    assert state.expected_training_s == TIMERS_S


def test_a_run_without_a_timed_step_has_no_expected_training_time(tmp_path):
    FakeMetrics.write(tmp_path / "metrics.jsonl", [{"step": 1, "rollout/groups": 9}])
    log = FakeDriverLog(tmp_path / "train.log", prefix="").phase(T1, "gen")

    state = DriverLog.read(log.phase(T1 + 60, "update_actor").write(), BATCH_GROUPS, LAUNCHED)

    assert state.is_training and state.expected_training_s is None
