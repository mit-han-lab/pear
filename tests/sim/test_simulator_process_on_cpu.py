import errno
import importlib
import os
import pickle
import signal
import sys
import time
from pathlib import Path

import pytest

from pear.sim.process import SimulatorProcess
from pear.sim.schemas import ServerContext
from repository import REPO

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="a process dies with its parent through prctl (Linux)")
START_TIMEOUT_S = ROLLOUT_TIMEOUT_S = 60.0  # a child imports Python and pear in seconds
# The process's env class: a family whose own entries of the path name another pear ahead of its module's directory, and
# whose processes work in a directory without one; a call returns the file its process imported pear's contract from.
ENV = r"""
import os, sys
from pathlib import Path

import pear.sim.env
from pear.sim.env import StatelessEnv
from pear.sim.process import SimulatorProcess

MODULE_DIR = Path(__file__).parent


class ImportedTreeEnv(StatelessEnv):
    @classmethod
    def setup_env(cls, context):
        environment = {**os.environ, "PYTHONPATH": f"{MODULE_DIR / 'decoy'}{os.pathsep}{MODULE_DIR}"}
        return [SimulatorProcess("sim", cls, sys.executable, [], environment, MODULE_DIR, context.log_dir)], 1

    @classmethod
    def task_name(cls, env_args):
        return "imported tree"

    def rollout(self, history, action):
        return {"contract_file": pear.sim.env.__file__}
"""


@pytest.fixture
def env_class(tmp_path, monkeypatch) -> type:
    """ImportedTreeEnv, in a module of the test's directory."""
    (tmp_path / "imported_tree_env.py").write_text(ENV)
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, "imported_tree_env", raising=False)

    return importlib.import_module("imported_tree_env").ImportedTreeEnv


@pytest.mark.parametrize(
    ("family_path", "process_path"),
    [("/family/a:/family/b", f"{REPO}:/family/a:/family/b"), ("", str(REPO)), (None, str(REPO))],
    ids=["entries", "empty", "unset"],
)
def test_a_process_has_this_repository_ahead_of_its_family_s_entries_of_the_path(
    env_class, tmp_path, family_path, process_path
):
    environment = {"HOME": "/home"} if family_path is None else {"HOME": "/home", "PYTHONPATH": family_path}

    process = SimulatorProcess("sim", env_class, sys.executable, [], environment, tmp_path, tmp_path)

    assert process.variables == {"HOME": "/home", "PYTHONPATH": process_path}


def test_a_process_imports_pear_from_the_tree_of_its_starter(env_class, tmp_path):
    (tmp_path / "decoy" / "pear").mkdir(parents=True)
    (tmp_path / "decoy" / "pear" / "__init__.py").write_text("raise ImportError('the decoy tree')")
    [process], _ = env_class.setup_env(ServerContext({}, tmp_path / "logs", [], print))
    process.log_dir.mkdir()

    process.start()
    assert process.wait_ready(START_TIMEOUT_S), f"the process ended in its start; see {process.log_path}"
    reply = pickle.loads(process.call({"env_args": {}, "history": [], "action": None}, ROLLOUT_TIMEOUT_S))
    process.close()
    process.wait_or_kill(None)

    assert Path(reply["contract_file"]) == REPO / "pear" / "sim" / "env.py"


class TestKillOwnership:
    """A kill reaches the process's group while the process is unreaped, and nothing once it was reaped: never a group
    of a process that took its pid since."""

    SLEEP_S = 60.0  # the stand-in processes' life: past any test
    KILL_WAIT_S = 1.0  # the timed wait that gives up before the kill
    GONE_WAIT_S = 10.0  # how long a killed child may take to be gone
    POLL_S = 0.05  # between two looks at a child's state

    @pytest.fixture(autouse=True, params=["pidfd", "no_pidfd"])
    def platform(self, request, monkeypatch):
        """With a pidfd, or on a platform that refuses one (an older kernel, a seccomp filter): the wait falls back."""
        if request.param == "no_pidfd":

            def refused(pid):
                raise OSError(errno.ENOSYS, "pidfd_open")

            monkeypatch.setattr(os, "pidfd_open", refused, raising=False)

    @pytest.fixture
    def sleeper(self, tmp_path):
        """A SimulatorProcess whose command is a sleeping Python, started."""
        yield from self.started(tmp_path, f"import time; time.sleep({self.SLEEP_S})")

    @pytest.fixture
    def parent(self, tmp_path):
        """A SimulatorProcess whose command starts a sleeping child, writes the child's pid to a file, then sleeps."""
        child_file = tmp_path / "child.pid"
        code = (
            "import pathlib, subprocess, sys, time; "
            f"child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep({self.SLEEP_S})']); "
            f"pathlib.Path({str(child_file)!r}).write_text(str(child.pid)); time.sleep({self.SLEEP_S})"
        )
        for process in self.started(tmp_path, code):
            yield process, child_file

    def started(self, tmp_path, code):
        """Yields a started SimulatorProcess running ``code``, killed at the end if it still runs."""
        process = SimulatorProcess("stand-in", object, sys.executable, [], dict(os.environ), tmp_path, tmp_path)
        process.command = [sys.executable, "-c", code]
        process.start()
        yield process
        if process.popen.poll() is None:
            os.killpg(process.popen.pid, signal.SIGKILL)
            process.popen.wait()

    def test_a_process_reaped_between_the_wait_and_the_kill_is_not_signalled_by_its_old_pid(self, sleeper, monkeypatch):
        signalled_groups = []
        monkeypatch.setattr(os, "killpg", lambda pgid, sig: signalled_groups.append(pgid))
        real_ended = sleeper._ended

        def wait_that_loses_the_race(timeout):
            if timeout == self.KILL_WAIT_S:  # the timed wait gives up just as another thread reaps the process
                sleeper.popen.kill()
                assert real_ended(None)
                sleeper.poll()
                return False
            return real_ended(timeout)

        monkeypatch.setattr(sleeper, "_ended", wait_that_loses_the_race)

        sleeper.wait_or_kill(self.KILL_WAIT_S)

        assert signalled_groups == []  # its pid, free to be reused, was never signalled
        assert sleeper.popen.returncode == -signal.SIGKILL

    def test_a_process_that_does_not_end_is_killed_and_reaped(self, sleeper):
        sleeper.wait_or_kill(self.KILL_WAIT_S)

        assert sleeper.popen.returncode == -signal.SIGKILL

    def test_the_children_a_process_started_are_killed_with_it(self, parent):
        process, child_file = parent
        deadline = time.monotonic() + self.GONE_WAIT_S
        while not child_file.exists() or not child_file.read_text():
            assert time.monotonic() < deadline, "the child did not start"
            time.sleep(self.POLL_S)
        child_pid = int(child_file.read_text())

        process.wait_or_kill(self.KILL_WAIT_S)

        assert process.popen.returncode == -signal.SIGKILL
        while self.alive(child_pid):  # an orphan, reaped by init once killed
            assert time.monotonic() < deadline, f"the child {child_pid} outlived its parent's kill"
            time.sleep(self.POLL_S)

    @staticmethod
    def alive(pid: int) -> bool:
        """Whether ``pid`` names a process that has not ended (a zombie counts as ended)."""
        try:
            with open(f"/proc/{pid}/stat") as stat_file:
                return stat_file.read().rsplit(")", 1)[1].split()[0] != "Z"
        except (FileNotFoundError, ProcessLookupError):  # gone before the open, or reaped between the open and the read
            return False
