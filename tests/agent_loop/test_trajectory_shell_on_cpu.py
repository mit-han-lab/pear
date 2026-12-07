import asyncio
import json
import logging
import os

import pytest

from pear.agent_loop.episode import EndReason, Episode
from pear.agent_loop.protocol import JsonBlockProtocol, NoAction
from pear.agent_loop.trajectory import TrajectoryShell
from pear.monitor.progress_tracker import ProgressTracker
from pear.sim.env import EpisodeLost

ENV_ARGS = {"task": "stack_bowls"}


class ShellRig:
    """A shell on a logger of its own whose lines the test reads, with the progress tracker's reports recorded."""

    def __init__(self, monkeypatch, caplog) -> None:
        logger = logging.getLogger("tests.trajectory_shell")
        # the shell writes to the loop's logger alone: the test's capture in the place of its handler
        monkeypatch.setattr(logger, "handlers", [caplog.handler])
        monkeypatch.setattr(logger, "propagate", False)
        logger.setLevel(logging.INFO)
        self.caplog = caplog
        self.shell = TrajectoryShell(logger)
        # the progress tracker is a Ray actor: a report from here would start a Ray cluster in the test's process
        self.reports = []
        monkeypatch.setattr(ProgressTracker, "report_trajectory", staticmethod(self.reports.append))
        self.events = []  # ("run", episode) and ("close", episode), in order

    def play(self, *failures: BaseException | None) -> tuple[Episode, str]:
        """Plays runs that raise the next of ``failures`` each (None: the run returns "played")."""
        remaining = list(failures)

        async def run(episode: Episode) -> str:
            self.events.append(("run", episode))
            failure = remaining.pop(0)
            if failure is not None:
                raise failure
            return "played"

        async def close(episode: Episode) -> None:
            self.events.append(("close", episode))

        return asyncio.run(self.shell.play(ENV_ARGS, run, close))

    def runs(self) -> list[Episode]:
        return [episode for event, episode in self.events if event == "run"]


@pytest.fixture
def rig(monkeypatch, caplog) -> ShellRig:
    return ShellRig(monkeypatch, caplog)


def test_a_lost_run_starts_over_in_a_new_episode_every_run_closed(rig):
    episode, played = rig.play(EpisodeLost("the process crashed"), None)

    first, second = rig.runs()
    assert (episode, played) == (second, "played") and first is not second
    assert rig.events == [("run", first), ("close", first), ("run", second), ("close", second)]
    assert first.env_args == second.env_args == ENV_ARGS
    assert rig.caplog.messages == [f"TRAJECTORY_RESTART env={ENV_ARGS} uid={first.uid} restart=1: the process crashed"]


@pytest.mark.parametrize(
    "failures",
    [[EpisodeLost("the process crashed")] * (TrajectoryShell.MAX_RESTARTS + 1), [RuntimeError("the run failed")]],
)
def test_the_last_lost_run_or_any_other_error_ends_the_trajectory_its_episode_closed(rig, failures):
    with pytest.raises(type(failures[0])):
        rig.play(*failures)

    assert [event for event, _ in rig.events] == ["run", "close"] * len(failures)


def test_an_episode_s_end_is_logged_and_reported_as_one_record(rig):
    episode = Episode(ENV_ARGS)
    episode.update({"actions": [[0.0], [1.0]], "rewards": [1.0], "done": True})

    record = rig.shell.end(episode, EndReason.ENV, "stack_bowls", "the group", 3)

    assert record == {
        "env": ENV_ARGS,
        "task": "stack_bowls",
        "success": True,
        "done": True,
        "end_reason": "env",
        "num_chunks": 1,
        "executed_steps": 2,
        "uid": "the group",
        "step": 3,
    }
    assert rig.reports == [record] and rig.caplog.messages == [f"EPISODE_END {record}"]


def test_a_parse_failure_names_its_reason_and_the_answer_s_tail_when_there_is_one(rig):
    answer = "x" * TrajectoryShell.LOG_TAIL_CHARS + "the tail"

    rig.shell.parse_failure(Episode(ENV_ARGS), "no ```json block found", answer)
    rig.shell.parse_failure(Episode(ENV_ARGS), "not an action")

    tail = answer[-TrajectoryShell.LOG_TAIL_CHARS :]
    assert rig.caplog.messages == [
        f"PARSE_FAILURE env={ENV_ARGS} error='no ```json block found' answer_tail={tail!r}",
        f"PARSE_FAILURE env={ENV_ARGS} error='not an action'",
    ]


def test_a_turn_is_one_line_of_the_process_s_turn_log(rig, tmp_path, monkeypatch):
    monkeypatch.setenv("PEAR_LOG_DIR", str(tmp_path))
    monkeypatch.delenv("PEAR_LOG_TURNS", raising=False)
    episode = Episode(ENV_ARGS)

    rig.shell.log_turn(episode, lambda: "the turn's text")

    [line] = (tmp_path / f"turns_{os.getpid()}.jsonl").read_text().splitlines()
    record = json.loads(line)
    assert {key: record[key] for key in ("uid", "env", "turn", "text")} == {
        "uid": episode.uid,
        "env": ENV_ARGS,
        "turn": 0,
        "text": "the turn's text",
    }


def test_the_turn_log_is_off_with_pear_log_turns_0_and_never_ends_an_episode(rig, tmp_path, monkeypatch):
    monkeypatch.setenv("PEAR_LOG_DIR", str(tmp_path))
    monkeypatch.setenv("PEAR_LOG_TURNS", "0")

    # the callers look first: with the log off they never hand a turn over
    assert not rig.shell.logs_turns()
    monkeypatch.delenv("PEAR_LOG_TURNS")
    assert rig.shell.logs_turns()
    rig.shell.log_turn(Episode(ENV_ARGS), lambda: 1 / 0)

    assert not list(tmp_path.iterdir())
    assert rig.caplog.messages == ["turn log failed: ZeroDivisionError('division by zero')"]


@pytest.mark.parametrize(
    ("answer", "block"),
    [('```json\n{"a": 1}\n```', '{"a": 1}'), ('```json\n{"a": 1}\n``` then ```json {"b": 2} ```', '{"b": 2}')],
)
def test_an_answer_s_action_block_is_its_last_json_block(answer, block):
    assert JsonBlockProtocol.action_block(answer) == block


@pytest.mark.parametrize(
    ("answer", "reason"),
    [("no block here", "no ```json block found"), ('```json\n{"a": }\n```', "is not valid JSON")],
)
def test_an_answer_without_a_usable_block_raises_its_reason(answer, reason):
    with pytest.raises(NoAction, match=reason):
        JsonBlockProtocol.action_block(answer)
