import json
import os
import signal
import sys
import time
from pathlib import Path

import pytest

from pear.deploy.router.lmcache import LMCacheSidecar

SIDECAR_PROGRAM = """
import http.server
import json
import os
import signal
import sys


class Sidecar(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b"ok")

    def log_message(self, *args):
        pass

    @classmethod
    def main(cls):
        arguments = sys.argv[1:]
        if os.environ.get("SIDECAR_IGNORES_STOP"):
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
        names = ("CUDA_VISIBLE_DEVICES", "LMCACHE_DISABLE_BANNER", "LMCACHE_LOG_LEVEL")
        environment = {name: os.environ.get(name) for name in names}
        with open(os.environ["SIDECAR_RECORD"], "w") as record:
            json.dump({"pid": os.getpid(), "arguments": arguments, "environment": environment}, record)

        http_port = int(arguments[arguments.index("--http-port") + 1])
        print("LazyMemoryAllocator: Expanded 1024 MB pinned memory, now total is 1024 MB / 1024 MB (100.0%)", flush=True)
        http.server.ThreadingHTTPServer(("127.0.0.1", http_port), cls).serve_forever()


Sidecar.main()
"""

NUMACTL = '#!/bin/sh\nexec "$SIDECAR_PYTHON" "$SIDECAR_PROGRAM" "$@"\n'
NUMASTAT = "#!/bin/sh\necho 'Total 1000.00 0.00 1000.00'\n"
REPLICA_GPU = "2"
REPLICA_CPUS = "72-107"
DEVICE_ORDER = {"CUDA_DEVICE_ORDER": "PCI_BUS_ID"}
TIER_GB = 1
ROOMY_NODE_MB = 1 << 20
END_TIMEOUT_S = 10.0


class StandIn:
    """A fake numactl/numastat/lmcache sidecar binary directory for testing LMCacheSidecar on CPU."""

    def __init__(self, root: Path):
        self.bin_dir = root / "bin"
        self.log_dir = root / "logs"
        self.bin_dir.mkdir()
        self.log_dir.mkdir()
        self.program = root / "sidecar.py"
        self.program.write_text(SIDECAR_PROGRAM)
        self.record_path = root / "record.json"
        for name, script in (("numactl", NUMACTL), ("numastat", NUMASTAT)):
            path = self.bin_dir / name
            path.write_text(script)
            path.chmod(0o755)

    def record(self) -> dict:
        return json.loads(self.record_path.read_text())

    def is_running(self) -> bool:
        try:
            os.kill(self.record()["pid"], 0)
        except (FileNotFoundError, ProcessLookupError):
            return False
        return True

    def stop(self) -> None:
        try:
            pid = self.record()["pid"]
        except FileNotFoundError:
            return
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            return
        deadline = time.monotonic() + END_TIMEOUT_S
        while time.monotonic() < deadline:
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                return
            time.sleep(0.05)


@pytest.fixture
def stand_in(tmp_path, monkeypatch):
    fake = StandIn(tmp_path)
    monkeypatch.setenv("PATH", f"{fake.bin_dir}{os.pathsep}{os.environ.get('PATH', '')}")
    monkeypatch.setenv("SIDECAR_PYTHON", sys.executable)
    monkeypatch.setenv("SIDECAR_PROGRAM", str(fake.program))
    monkeypatch.setenv("SIDECAR_RECORD", str(fake.record_path))
    monkeypatch.setattr(LMCacheSidecar, "_available_mb", staticmethod(lambda numa_node: ROOMY_NODE_MB))
    monkeypatch.setattr(LMCacheSidecar, "_numa_node", staticmethod(lambda cuda_visible_devices: 0))

    yield fake

    fake.stop()


def test_a_sidecar_given_its_numa_node_its_cores_and_variables_starts_on_them(stand_in, monkeypatch):
    monkeypatch.setattr(LMCacheSidecar, "_numa_node", staticmethod(lambda cuda_visible_devices: 1))
    sidecar = LMCacheSidecar(
        REPLICA_GPU, TIER_GB, stand_in.log_dir / "sidecar.log", numa_node=0, cpus=REPLICA_CPUS, environment=DEVICE_ORDER
    )

    sidecar.start()

    record = stand_in.record()
    variables = Path(f"/proc/{record['pid']}/environ").read_bytes().split(b"\0")
    assert record["arguments"][:2] == [f"--physcpubind={REPLICA_CPUS}", "--membind=0"]
    assert record["environment"]["CUDA_VISIBLE_DEVICES"] == REPLICA_GPU
    assert b"CUDA_DEVICE_ORDER=PCI_BUS_ID" in variables
    sidecar.stop()


def test_a_stopped_sidecar_has_ended_and_one_that_does_not_run_stops_at_once(stand_in):
    sidecar = LMCacheSidecar(REPLICA_GPU, TIER_GB, stand_in.log_dir / "sidecar.log")
    sidecar.stop()
    sidecar.start()
    assert stand_in.is_running()

    sidecar.stop()

    assert sidecar.process.returncode == -signal.SIGTERM
    assert not Path(f"/proc/{stand_in.record()['pid']}").exists()
    sidecar.stop()


def test_a_sidecar_that_does_not_end_when_told_to_is_killed(stand_in, monkeypatch):
    monkeypatch.setenv("SIDECAR_IGNORES_STOP", "1")
    monkeypatch.setattr(LMCacheSidecar, "STOP_TIMEOUT_S", 0.5)
    sidecar = LMCacheSidecar(REPLICA_GPU, TIER_GB, stand_in.log_dir / "sidecar.log")
    sidecar.start()

    sidecar.stop()

    assert sidecar.process.returncode == -signal.SIGKILL
    assert not Path(f"/proc/{stand_in.record()['pid']}").exists()


def test_a_sidecar_starts_in_its_own_session_and_parses_non_contiguous_numastat_headers(stand_in):
    sidecar = LMCacheSidecar(REPLICA_GPU, TIER_GB, stand_in.log_dir / "sidecar.log")
    sidecar.start()
    try:
        pid = stand_in.record()["pid"]
        assert os.getsid(pid) == pid
    finally:
        sidecar.stop()

    numastat_out = (
        "Per-node process memory usage (in MBs)\n"
        "                           Node 0          Node 2           Total\n"
        "------------------ --------------- --------------- ---------------\n"
        "Total                        12.00         988.00         1000.00\n"
    )
    assert LMCacheSidecar._numastat_nodes_mb(numastat_out) == {0: 12, 2: 988}
