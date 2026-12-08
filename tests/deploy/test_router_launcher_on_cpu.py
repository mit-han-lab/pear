import asyncio
import functools
import io
import json
import os
import signal
import socket
import subprocess
import sys
import urllib.error
import urllib.request
from http import HTTPStatus
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlsplit

import psutil
import pytest
import yaml
from aiohttp import web
from aiohttp.test_utils import TestServer
from omegaconf import OmegaConf

from pear.deploy.router import node_launcher
from pear.deploy.router.engine_metrics import EngineMetrics
from pear.deploy.router.main import RouterCommand
from pear.deploy.router.node_launcher import NodeLauncher
from pear.deploy.router.numa_affinity import NumaAffinityVerifier, ReplicaAffinity
from pear.deploy.router.router import PrefixAwareRouter
from pear.deploy.router.verify_numa import NumaCommand
from repository import REPO

ROUTER_PORT = 9000  # the router's port on a launch's command line: the router is a stand-in too
# what a node config sets of its router: where it listens, a transport limit of its proxy and a number of its policy
ROUTER_SECTION = {
    "host": "0.0.0.0",
    "port": 8080,
    "proxy": {"connect_timeout_s": 3.0},
    "policy": {"max_running_requests": 64},
}
REPLICA_COUNT = 4  # one replica per GPU of the machine
NODE_CPUS = 4  # cores of each of the machine's two NUMA nodes, two per replica
GPU_ADDRESSES = ("0008:06:00.0", "0009:06:00.0", "0018:06:00.0", "0019:06:00.0")  # in PCI bus order, two per NUMA node
BASE_PORT = 8001  # the first replica's port in the node config: the engines are stand-ins, nothing listens there
PID_BASE = 1 << 30  # the stand-in processes' pids, past every pid a Linux kernel gives: none names a process
ENGINE_PID_OFFSET = 1000  # from a replica's pid to its engine's, a child of the replica
ENGINE_PID = PID_BASE + ENGINE_PID_OFFSET  # the first replica's engine
ENGINE_PROC = f"proc/{ENGINE_PID}"  # its records in /proc, under the machine's directory
PROCESS_STAT = "{pid} (engine) S " + "0 " * 18 + "1000 0\n"  # /proc's stat: the start time 20 fields after the command
# an engine's own memory in /proc's numa_maps: bound to its NUMA node, 96 of its 100 resident pages there
OWN_MAPPING = "1000 bind:{node} anon=100 N{node}=96 N{other_node}=4 kernelpagesize_kB=4\n"
LOCAL_FRACTION = 0.96  # of those pages, above the verifier's floor
# what a real engine maps besides: host memory its driver pins, shared and bound by the driver itself, and the page
# cache of a library every replica maps, on the other NUMA node
DRIVER_MAPPINGS = (
    "2000 default file=/dev/zero N{node}=1 kernelpagesize_kB=2048\n"
    "3000 default file=/library.so N{other_node}=64 kernelpagesize_kB=4\n"
)
PINNED_BYTES, LIBRARY_BYTES = 2048 * 1024, 64 * 4 * 1024  # of those two mappings: a huge page, 64 pages
# an engine's metrics: its cache config's gauge, beside a label named like its cache's size and a value with a comma
ENGINE_METRICS = (
    'vllm:cache_config_info{{mamba_block_size="7",skip_layers="[1, 2]",block_size="1568",'
    'kv_cache_size_tokens="{}"}} 1\n'
)
# the node config's sizes of the router's tiers: a prompt's key per token, a host tier's bytes per token
TIER_SIZES = {"units_per_token": 5, "host_bytes_per_token": 65536}
# the tokens of each engine's KV cache, the second the smallest: 900,030 tokens, 5 units each, in the router's blocks of
# 256 units, and no host tier without LMCache
CACHES = [1_000_000, 900_030, 1_000_000, 1_000_000]
TIER_BLOCKS = {"hbm_blocks": 17578, "host_blocks": 0}
# the node config's LMCache: a server per replica with a tier of 2 GB, and what a replica's command takes then
LMCACHE = {"enable": True, "l1_size_gb": 2, "engine_arguments": ["--kv-transfer-config=${replica.kv_transfer_config}"]}
LMCACHE_HOST_BLOCKS = 640  # 2 GB at 65,536 bytes a token, 5 units each, in the router's blocks of 256 units
SIDECAR_PID_BASE = PID_BASE + (1 << 20)  # the stand-in LMCache servers' pids, past the replicas' and their engines'
SIDECAR_BASE_PORT = 5560  # the first stand-in server's port, which its connector names


class Machine:
    """A node under a test's directory: the kernel's records of its two NUMA nodes with two GPUs each, and the node
    config of its four replicas."""

    def __init__(self, root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self.root = root
        self.monkeypatch = monkeypatch
        self.sys_root, self.proc_root, self.gpu_directory = root / "sys", root / "proc", root / "gpus"
        self.run_dir = root / "run"  # a launch's run directory
        self.ports = [BASE_PORT + index for index in range(REPLICA_COUNT)]  # of the replicas, in the node config
        self.write(self.sys_root / "devices/system/cpu/online", f"0-{2 * NODE_CPUS - 1}")
        for cpu in range(2 * NODE_CPUS):
            self.write(self.sys_root / f"devices/system/cpu/cpu{cpu}/topology/thread_siblings_list", str(cpu))
        for index, address in enumerate(GPU_ADDRESSES):
            node = index // 2
            cpus = f"{node * NODE_CPUS}-{(node + 1) * NODE_CPUS - 1}"
            self.write(self.sys_root / f"devices/system/node/node{node}/cpulist", cpus)
            self.write(self.sys_root / f"bus/pci/devices/{address}/numa_node", str(node))
            self.write(self.sys_root / f"bus/pci/devices/{address}/local_cpulist", cpus)
            (self.gpu_directory / address).mkdir(parents=True)

    def launcher(self, *options: str, lmcache: dict | None = None, **router: object) -> NodeLauncher:
        """The launcher a command line starts on the node's config, written with a test's settings of its router and
        of its LMCache."""
        replicas = [
            {"gpu": index, "cpus": f"{2 * index}-{2 * index + 1}", "numa_node": index // 2, "port": self.ports[index]}
            for index in range(REPLICA_COUNT)
        ]
        variables = {"REPLICA_LABEL": "replica${replica.index}"}
        command = ["engine", "--host=${replica.host}", "--port=${replica.port}"]
        engine = {"start_timeout_s": 600.0, "env": variables, "command": command}
        node_config = {"router": router, "engine": engine, "replicas": replicas}
        if lmcache is not None:
            node_config["lmcache"] = lmcache
        self.write(self.root / "node.yaml", yaml.safe_dump(node_config))
        # as a serving recipe launches it, into its run directory, with a test's options after
        command_line = ["--node-config", str(self.root / "node.yaml"), "--run-dir", str(self.run_dir), *options]
        self.monkeypatch.setattr(sys, "argv", ["node_launcher", *command_line])

        return NodeLauncher.from_cli()

    def add_process(self, pid: int, cpus: str, node: int, mappings: str = "") -> None:
        """Records a process of one thread on its cores, with its own memory and a test's other mappings."""
        process = self.proc_root / str(pid)
        self.write(process / "stat", PROCESS_STAT.format(pid=pid))
        self.write(process / "task" / str(pid) / "stat", PROCESS_STAT.format(pid=pid))
        self.write(process / "task" / str(pid) / "status", f"Cpus_allowed_list:\t{cpus}\nMems_allowed_list:\t0-1\n")
        self.write(process / "numa_maps", (OWN_MAPPING + mappings).format(node=node, other_node=1 - node))

    @staticmethod
    def write(path: Path, text: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)


class StandInSidecar:
    """An LMCache server in place of the launcher's: how it was made, what the node had started and stopped when it
    started and stopped, and vLLM's connector to its port."""

    def __init__(self, node: "StandInNode", cuda_visible_devices: str, l1_size_gb: int, log_path: Path, **placement):
        self.node = node
        self.index = len(node.sidecars)
        self.settings = (cuda_visible_devices, l1_size_gb, log_path, placement)
        self.process = None
        self.replicas_at_start = None  # replicas the launcher had started when this server started
        self.pinned_at_start = None  # servers whose tier was pinned by then
        self.group_signals_at_stops = []  # the signals the node's process groups had got at each stop of this server
        node.sidecars.append(self)

    def start(self) -> None:
        """Pins the tier at once, or fails as the node's test has this server fail."""
        self.replicas_at_start = len(self.node.processes)
        self.pinned_at_start = sum(sidecar.process is not None for sidecar in self.node.sidecars)
        if self.index == self.node.failing_sidecar:
            raise RuntimeError("the lmcache server did not pin its tier")
        self.process = SimpleNamespace(pid=SIDECAR_PID_BASE + self.index, returncode=None)
        self.process.poll = lambda: self.process.returncode

    def connector_config(self) -> dict:
        return {
            "kv_connector": "LMCacheMPConnector",
            "kv_connector_extra_config": {"port": SIDECAR_BASE_PORT + self.index},
        }

    def stop(self) -> None:
        self.group_signals_at_stops.append(list(self.node.group_signals))


class StandInNode:
    """A node's processes in place of the launcher's: each start recorded, engines that serve their metrics at once, a
    clock that the launcher's sleeps alone advance, the signals the process groups get, and stand-in LMCache servers."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, launcher: NodeLauncher, machine: Machine) -> None:
        self.launcher = launcher
        self.processes = []  # in start order: the replicas, then the router
        self.sidecars = []  # the LMCache servers the launcher made, in its order
        self.failing_sidecar = None  # the index of a server whose start fails
        self.answered_ports = set()  # of the engines that answered the launcher
        self.first_replica_served = []  # whether the first replica had answered, at each start
        self.caches = list(CACHES)
        self.stubborn_pids = set()  # of the process groups that outlive SIGTERM
        self.group_signals = []  # each signal a process group got, with the group's pid
        self.handlers = {}  # the launcher's signal handlers
        self.stop_handlers = {}  # and what they were when it signalled its first group
        self.clock_s = 0.0
        self.sleep_events = []  # what happens during the launcher's next sleeps, one each
        monkeypatch.setattr(node_launcher, "time", SimpleNamespace(monotonic=lambda: self.clock_s, sleep=self.sleep))
        monkeypatch.setattr(subprocess, "Popen", self.start)
        monkeypatch.setattr(launcher, "loopback_opener", SimpleNamespace(open=self.answer))
        monkeypatch.setattr(os, "killpg", self.signal_group)
        monkeypatch.setattr(signal, "signal", self.handlers.__setitem__)
        monkeypatch.setattr(psutil, "Process", self.process_tree)
        monkeypatch.setattr(NodeLauncher, "GPU_DIRECTORY", machine.gpu_directory)
        monkeypatch.setattr(NodeLauncher, "gpu_memory", staticmethod(self.gpu_memory))
        monkeypatch.setattr(node_launcher, "LMCacheSidecar", functools.partial(StandInSidecar, self))

    def start(self, command: list[str], **options: object) -> SimpleNamespace:
        """Records a process the launcher starts, in place of subprocess.Popen."""
        process = SimpleNamespace(pid=PID_BASE + len(self.processes), command=command, options=options, returncode=None)
        process.poll = lambda: process.returncode
        self.first_replica_served.append(BASE_PORT in self.answered_ports)
        self.processes.append(process)

        return process

    def answer(self, url: str, timeout: float) -> io.BytesIO:
        """An engine's answer to a GET on its port, once it is started: its metrics."""
        index = urlsplit(url).port - BASE_PORT
        if index >= len(self.processes):
            raise urllib.error.URLError("connection refused")
        self.answered_ports.add(urlsplit(url).port)

        response = io.BytesIO(ENGINE_METRICS.format(self.caches[index]).encode())
        response.status = HTTPStatus.OK

        return response

    def sleep(self, seconds: float) -> None:
        """Advances the clock in place of a sleep, during which the next of a test's events happens."""
        self.clock_s += seconds
        if self.sleep_events:
            self.sleep_events.pop(0)()

    def signal_group(self, pid: int, signal_number: int) -> None:
        """Signals a process group in place of os.killpg: it ends on SIGKILL, and on SIGTERM unless it is stubborn."""
        process = self.processes[pid - PID_BASE]
        if process.returncode is not None:
            raise ProcessLookupError
        if signal_number:  # signal 0 only asks whether the group has a process
            self.stop_handlers = self.stop_handlers or dict(self.handlers)
            self.group_signals.append((pid, signal_number))
            if signal_number == signal.SIGKILL or pid not in self.stubborn_pids:
                process.returncode = -signal_number

    def process_tree(self, pid: int) -> SimpleNamespace:
        """psutil's view of a replica's process: a helper and its engine as its children."""
        children = [SimpleNamespace(pid=pid + 1), SimpleNamespace(pid=pid + ENGINE_PID_OFFSET)]
        return SimpleNamespace(pid=pid, children=lambda recursive: children)

    def gpu_memory(self, gpu_address: str) -> dict[int, int]:
        """The driver's table of a GPU's processes: its replica's helper and engine, and an earlier launch's engine,
        which holds the most."""
        pid = self.processes[GPU_ADDRESSES.index(gpu_address)].pid
        return {pid + 1: 1 << 20, pid + ENGINE_PID_OFFSET: 1 << 30, PID_BASE - 1: 1 << 31}


class LoopbackEngine:
    """An engine that listens on a loopback port: its health route answers, and its metrics name its cache's sizes."""

    def __init__(self) -> None:
        self.app = web.Application()
        self.app.add_routes([web.get(NodeLauncher.HEALTH_PATH, self.health), web.get(EngineMetrics.PATH, self.metrics)])

    async def health(self, request: web.Request) -> web.Response:
        return web.Response()

    async def metrics(self, request: web.Request) -> web.Response:
        return web.Response(text=ENGINE_METRICS.format(CACHES[0]))


@pytest.fixture
def machine(tmp_path, monkeypatch) -> Machine:
    return Machine(tmp_path, monkeypatch)


@pytest.fixture
def node(monkeypatch, machine) -> StandInNode:
    return StandInNode(monkeypatch, machine.launcher("--port", str(ROUTER_PORT)), machine)


@pytest.fixture
def lmcache_node(monkeypatch, machine) -> StandInNode:
    # the node with an LMCache server per replica
    return StandInNode(monkeypatch, machine.launcher("--port", str(ROUTER_PORT), lmcache=LMCACHE), machine)


def test_the_first_replica_serves_alone_before_the_others_start(node):
    launcher = node.launcher
    launcher.run_dir.mkdir()
    for stale_file in (launcher.manifest_file, launcher.router_config_file):
        stale_file.write_text("of a launch before")

    launcher.start_replicas()

    # the first replica tunes into the caches the others load: none of them starts before it serves
    assert node.first_replica_served == [False] + [True] * (REPLICA_COUNT - 1)
    assert not launcher.manifest_file.exists() and "of a launch before" not in launcher.router_config_file.read_text()
    for index, process in enumerate(node.processes):
        placement, variables = process.options["preexec_fn"].__self__, process.options["env"]
        assert process.command == ["engine", f"--host={NodeLauncher.HOST}", f"--port={BASE_PORT + index}"]
        assert process.options["start_new_session"]
        assert (placement.cpus, placement.numa_node) == (frozenset({2 * index, 2 * index + 1}), index // 2)
        assert (variables["CUDA_VISIBLE_DEVICES"], variables["CUDA_DEVICE_ORDER"]) == (str(index), "PCI_BUS_ID")
        assert variables["REPLICA_LABEL"] == f"replica{index}"


def test_each_replica_starts_behind_its_lmcache_server_on_its_own_cores_and_numa_node(
    lmcache_node, machine, monkeypatch, capsys
):
    launcher = lmcache_node.launcher

    launcher.start_replicas()
    launcher.write_manifest()

    assert len(lmcache_node.sidecars) == REPLICA_COUNT
    for index, (sidecar, process) in enumerate(zip(lmcache_node.sidecars, lmcache_node.processes, strict=True)):
        # the replica's GPU in the launcher's order, its cores and its NUMA node, the tier's log in the run directory
        placement = {"numa_node": index // 2, "cpus": f"{2 * index}-{2 * index + 1}"}
        placement["environment"] = {"CUDA_DEVICE_ORDER": "PCI_BUS_ID"}
        log_path = machine.run_dir / f"lmcache_replica{index}.log"
        assert sidecar.settings == (str(index), LMCACHE["l1_size_gb"], log_path, placement)
        # pinned before its engine starts, and one at a time: a server's memory check counts the tiers before it
        assert (sidecar.replicas_at_start, sidecar.pinned_at_start) == (index, index)
        # and its engine's command names vLLM's connector to it, as the node config's lmcache section has it
        connector = json.dumps(sidecar.connector_config())
        engine_command = ["engine", f"--host={NodeLauncher.HOST}", f"--port={BASE_PORT + index}"]
        assert process.command == [*engine_command, f"--kv-transfer-config={connector}"]
    # the first replica still serves alone before the others' servers and engines start
    assert lmcache_node.first_replica_served == [False] + [True] * (REPLICA_COUNT - 1)
    # the manifest names each server's process beside its replica's engine, whose placement the verifier still passes
    entries = yaml.safe_load(launcher.manifest_file.read_text())["replicas"]
    assert [entry["lmcache_pid"] for entry in entries] == [SIDECAR_PID_BASE + index for index in range(REPLICA_COUNT)]
    assert [entry["pid"] for entry in entries] == [
        process.pid + ENGINE_PID_OFFSET for process in lmcache_node.processes
    ]
    for entry in entries:
        machine.add_process(entry["pid"], entry["cpus"], entry["memory_node"], DRIVER_MAPPINGS)
    roots = ["--sys-root", str(machine.sys_root), "--proc-root", str(machine.proc_root)]
    owned_memory = ["--shared-memory-policy", "resident", "--locality-scope", "anonymous-and-shared"]
    monkeypatch.setattr(sys, "argv", ["verify_numa", str(launcher.manifest_file), *roots, *owned_memory])
    NumaCommand.from_cli().run()
    assert [report["replica"] for report in json.loads(capsys.readouterr().out)] == list(range(REPLICA_COUNT))


@pytest.mark.parametrize("lmcache", [None, {"enable": False}], ids=["no_section", "turned_off"])
def test_a_node_without_lmcache_starts_no_server_and_names_no_connector(machine, monkeypatch, lmcache):
    launcher = machine.launcher(lmcache=lmcache)
    node = StandInNode(monkeypatch, launcher, machine)

    launcher.start_replicas()
    launcher.write_manifest()
    launcher.stop()

    assert node.sidecars == []
    assert [process.command for process in node.processes] == [
        ["engine", f"--host={NodeLauncher.HOST}", f"--port={port}"] for port in machine.ports
    ]
    assert all("lmcache_pid" not in entry for entry in yaml.safe_load(launcher.manifest_file.read_text())["replicas"])


@pytest.mark.parametrize(
    ("lmcache", "host_blocks"), [(None, 0), (LMCACHE, LMCACHE_HOST_BLOCKS)], ids=["without_lmcache", "lmcache"]
)
def test_the_router_s_tiers_are_the_smallest_engine_s_kv_cache_and_a_replica_s_lmcache_tier(
    machine, monkeypatch, lmcache, host_blocks
):
    launcher = machine.launcher(lmcache=lmcache, tier_sizes=TIER_SIZES)
    node = StandInNode(monkeypatch, launcher, machine)
    defaults = OmegaConf.to_container(OmegaConf.load(PrefixAwareRouter.ROUTER_CONFIG))
    replica_urls = [f"http://{NodeLauncher.HOST}:{port}" for port in machine.ports]
    tier_blocks = {**TIER_BLOCKS, "host_blocks": host_blocks}

    launcher.start_replicas()
    sized_config = OmegaConf.to_container(OmegaConf.load(launcher.router_config_file))
    node.caches[-1] = None  # at a later start, an engine whose KV cache is not sized yet
    with pytest.raises(RuntimeError, match=f"replica {REPLICA_COUNT - 1} reports no KV cache size"):
        launcher.start_replicas()

    # the defaults with the replicas' addresses, the two tiers alone sized, and without the launcher's own key
    assert sized_config == {**defaults, "replica_urls": replica_urls, "policy": {**defaults["policy"], **tier_blocks}}
    assert not launcher.router_config_file.exists()


@pytest.mark.parametrize(
    ("router", "error"),
    [
        ({"tier_sizes": {**TIER_SIZES, "units_per_token": 0}}, "units_per_token is 0"),
        ({"tier_sizes": TIER_SIZES, "policy": {"hbm_blocks": 8}}, "router.policy sizes the tiers"),
        ({"policy": {"max_kv_usage": 2.0}}, "the router policy's max_kv_usage is 2.0"),
        ({"policy": {"host_tier_blocks": 0}}, "host_tier_blocks"),
        ({"front_end": "module"}, "front_end"),
    ],
    ids=["tier_size_out_of_range", "tier_sized_twice", "policy_out_of_range", "policy_key_unknown", "key_unknown"],
)
def test_a_router_setting_the_node_config_gets_wrong_fails_the_launch_at_once(machine, router, error):
    with pytest.raises((ValueError, KeyError), match=error):
        machine.launcher(**router)


@pytest.mark.parametrize(
    ("lmcache", "error"),
    [
        ({**LMCACHE, "l1_size_gb": 0}, "l1_size_gb is 0"),
        ({"enable": True, "l1_size_gb": 2}, "lmcache has"),
        ({**LMCACHE, "numa_headroom_gb": 100}, "numa_headroom_gb"),
    ],
    ids=["tier_size_out_of_range", "no_engine_arguments", "key_unknown"],
)
def test_an_lmcache_setting_the_node_config_gets_wrong_fails_the_launch_at_once(machine, lmcache, error):
    with pytest.raises((ValueError, KeyError), match=error):
        machine.launcher(lmcache=lmcache)


def test_a_launch_without_a_run_directory_is_refused_on_its_command_line(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["node_launcher", "--node-config", "node.yaml"])

    with pytest.raises(SystemExit):
        NodeLauncher.from_cli()

    assert "the following arguments are required: --run-dir" in capsys.readouterr().err


def test_the_router_starts_on_the_one_config_the_launcher_wrote(machine, monkeypatch):
    launcher = machine.launcher("--port", str(ROUTER_PORT), **ROUTER_SECTION)
    StandInNode(monkeypatch, launcher, machine)
    defaults = OmegaConf.load(PrefixAwareRouter.ROUTER_CONFIG)

    launcher.start_replicas()
    launcher.write_manifest()
    router = launcher.start_router()

    config_file = machine.run_dir / "router_config.yaml"
    assert router.command == [sys.executable, "-m", NodeLauncher.ROUTER_MODULE, "--config", str(config_file)]
    assert router.options == {"start_new_session": True}
    assert sorted(path.name for path in machine.run_dir.iterdir()) == ["numa_manifest.yaml", "router_config.yaml"]
    # the config as the router reads it from its command line: the node's listener with the launch's port over it, the
    # replicas' addresses, the node's proxy limit and its number of the policy over the defaults
    monkeypatch.setattr(sys, "argv", router.command[2:])
    config = OmegaConf.to_container(RouterCommand.from_cli().config)
    policy = {**OmegaConf.to_container(defaults.policy), **ROUTER_SECTION["policy"]}
    assert config == {
        "host": ROUTER_SECTION["host"],
        "port": ROUTER_PORT,
        "backlog": defaults.backlog,
        "replica_urls": [f"http://{NodeLauncher.HOST}:{port}" for port in machine.ports],
        "proxy": ROUTER_SECTION["proxy"],
        "policy": policy,
    }


def test_a_launch_without_a_port_keeps_the_node_config_s(machine):
    assert machine.launcher(**ROUTER_SECTION).router_config.port == ROUTER_SECTION["port"]
    assert machine.launcher().router_config.port == OmegaConf.load(PrefixAwareRouter.ROUTER_CONFIG).port


def test_the_launcher_s_process_imports_neither_the_router_s_server_nor_an_event_loop():
    # the launcher parses the engines' metrics as the router does, and takes the router's defaults from its class
    code = (
        "import sys, json, pear.deploy.router.node_launcher\n"
        "print(json.dumps(sorted(name for name in sys.modules if name.startswith('pear.deploy.router.')"
        " or name in ('aiohttp', 'uvloop'))))"
    )

    launcher = subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, text=True, cwd=REPO)

    # aiohttp alone of the two, the client of the LMCache server's clear, without the event loop the router runs on
    assert json.loads(launcher.stdout) == [
        "aiohttp",
        *(
            f"pear.deploy.router.{module}"
            for module in (
                "engine_metrics",
                "lmcache",
                "node_launcher",
                "numa_affinity",
                "prefix_shadow",
                "replica_load",
                "router",
            )
        ),
    ]


def test_a_proxy_the_environment_names_gets_none_of_the_launcher_s_loopback_probes(machine, monkeypatch):
    async def probe() -> tuple[bool, int]:
        async with TestServer(LoopbackEngine().app) as server:
            machine.ports[0] = server.port
            launcher = machine.launcher()
            is_serving = await asyncio.to_thread(launcher.is_serving, server.port)
            return is_serving, await asyncio.to_thread(launcher.engine_cache_tokens, 0)

    # bound and not listening: a connection to the proxy is refused
    with socket.socket() as proxy_socket:
        proxy_socket.bind((NodeLauncher.HOST, 0))
        for variable in ("http_proxy", "HTTP_PROXY"):
            monkeypatch.setenv(variable, "http://{}:{}".format(*proxy_socket.getsockname()))
        for variable in ("no_proxy", "NO_PROXY"):
            monkeypatch.delenv(variable, raising=False)
        # urlopen's own opener reads the proxy variables when its first call builds it: built anew, it reads these
        monkeypatch.setattr(urllib.request, "_opener", None)

        probes = asyncio.run(probe())

    assert probes == (True, CACHES[0])


# the last replica, which a launcher that counts from one or names its first process misnames, then the router
@pytest.mark.parametrize(("index", "name"), [(REPLICA_COUNT - 1, "replica 3"), (-1, "the router")])
def test_the_node_stops_whole_naming_the_process_that_exits_while_it_serves(node, index, name):
    node.sleep_events.append(lambda: setattr(node.processes[index], "returncode", -signal.SIGKILL))

    with pytest.raises(RuntimeError, match=f"{name} exited with -9 while the node served"):
        node.launcher.run()

    surviving_pids = [process.pid for process in node.processes if process is not node.processes[index]]
    assert node.group_signals == [(pid, signal.SIGTERM) for pid in surviving_pids]


def test_an_lmcache_server_that_exits_while_the_node_serves_stops_it_whole_the_servers_last(lmcache_node):
    sidecars = lmcache_node.sidecars  # filled as the launcher starts them
    lmcache_node.sleep_events.append(lambda: setattr(sidecars[1].process, "returncode", -signal.SIGKILL))

    with pytest.raises(RuntimeError, match="replica 1's LMCache server exited with -9 while the node served"):
        lmcache_node.launcher.run()

    # every replica and the router, then each server: the engines whose KV cache a server maps have ended by then
    group_signals = [(process.pid, signal.SIGTERM) for process in lmcache_node.processes]
    assert lmcache_node.group_signals == group_signals and len(group_signals) == REPLICA_COUNT + 1
    assert [sidecar.group_signals_at_stops for sidecar in lmcache_node.sidecars] == [[group_signals]] * REPLICA_COUNT


def test_an_lmcache_server_that_does_not_start_stops_the_replicas_and_servers_before_it(lmcache_node):
    lmcache_node.failing_sidecar = 2

    with pytest.raises(RuntimeError, match="the lmcache server did not pin its tier"):
        lmcache_node.launcher.run()

    # the replicas started before it, no router; and the failed server is stopped too, as one an exit interrupts
    group_signals = [(process.pid, signal.SIGTERM) for process in lmcache_node.processes]
    assert [len(process.command) for process in lmcache_node.processes] == [4, 4]
    assert lmcache_node.group_signals == group_signals
    assert [sidecar.group_signals_at_stops for sidecar in lmcache_node.sidecars] == [[group_signals]] * 3


@pytest.mark.parametrize("exit_signal", NodeLauncher.EXIT_SIGNALS)
def test_an_exit_signal_stops_every_group_and_kills_the_one_that_ignores_sigterm(node, exit_signal):
    node.stubborn_pids.add(PID_BASE + 1)  # an engine stuck in its shutdown
    node.sleep_events.append(lambda: node.handlers[exit_signal](exit_signal, None))

    with pytest.raises(SystemExit) as launcher_exit:
        node.launcher.run()

    pids = [process.pid for process in node.processes]
    assert launcher_exit.value.code == 128 + exit_signal and len(pids) == REPLICA_COUNT + 1
    assert node.group_signals == [*((pid, signal.SIGTERM) for pid in pids), (PID_BASE + 1, signal.SIGKILL)]
    # no later signal ends the launcher before the SIGKILL, which comes once the group's stop timeout is over
    assert node.stop_handlers == dict.fromkeys((signal.SIGINT, *NodeLauncher.EXIT_SIGNALS), signal.SIG_IGN)
    assert node.clock_s >= NodeLauncher.STOP_TIMEOUT_S


# a kernel record replaced under the machine's directory, and what the verifier says of the placement then
@pytest.mark.parametrize(
    ("record", "text", "error"),
    [
        ("sys/devices/system/cpu/cpu0/topology/thread_siblings_list", "0,2", "share a physical core"),
        (f"sys/bus/pci/devices/{GPU_ADDRESSES[0]}/numa_node", "1", "must match the PCI device"),
        (f"{ENGINE_PROC}/task/{ENGINE_PID}/status", "Cpus_allowed_list:\t0-2\nMems_allowed_list:\t0\n", "escapes"),
        (f"{ENGINE_PROC}/numa_maps", "1000 default anon=9 N0=9 kernelpagesize_kB=4\n", "bind policy"),
        (f"{ENGINE_PROC}/numa_maps", "1000 bind:0 anon=9 N0=94 N1=6 kernelpagesize_kB=4\n", "below the required"),
    ],
    ids=["smt_sibling", "gpu_node", "thread_cores", "unbound_memory", "remote_memory"],
)
def test_a_replica_off_its_cores_its_gpu_s_node_or_its_memory_is_refused(machine, record, text, error):
    machine.add_process(ENGINE_PID, cpus="0-1", node=0)
    verifier = NumaAffinityVerifier(machine.sys_root, machine.proc_root)
    # the first replica with its engine, the second by its topology alone
    engine_replica = ReplicaAffinity(0, GPU_ADDRESSES[0], frozenset({0, 1}), 0, ENGINE_PID)
    replicas = [engine_replica, ReplicaAffinity(1, GPU_ADDRESSES[1], frozenset({2, 3}), 0)]
    local_fractions = [report.local_fraction for report in verifier.verify(replicas)]
    (machine.root / record).write_text(text)

    with pytest.raises(ValueError, match=error):
        verifier.verify(replicas)

    assert local_fractions == [LOCAL_FRACTION, None]


def test_the_command_passes_the_launcher_s_manifest_or_prints_no_report(node, machine, monkeypatch, capsys):
    launcher = node.launcher
    launcher.start_replicas()
    launcher.write_manifest()
    manifest = launcher.manifest_file.read_text()
    entries = yaml.safe_load(manifest)["replicas"]
    for entry in entries:
        machine.add_process(entry["pid"], entry["cpus"], entry["memory_node"], DRIVER_MAPPINGS)
    roots = ["--sys-root", str(machine.sys_root), "--proc-root", str(machine.proc_root)]
    owned_memory = ["--shared-memory-policy", "resident", "--locality-scope", "anonymous-and-shared"]

    # by the memory each engine owns, then by the verifier's defaults, then with a replica on two NUMA nodes
    monkeypatch.setattr(sys, "argv", ["verify_numa", str(launcher.manifest_file), *roots, *owned_memory])
    NumaCommand.from_cli().run()
    reports = json.loads(capsys.readouterr().out)
    monkeypatch.setattr(sys, "argv", ["verify_numa", str(launcher.manifest_file), *roots])
    with pytest.raises(ValueError, match=rf"Replica 0 \(pid={ENGINE_PID}, memory_node=0\): .* bind policy"):
        NumaCommand.from_cli().run()
    launcher.manifest_file.write_text(manifest.replace("memory_node: 0\n", "memory_node: 1\n  memory_node: 0\n", 1))
    with pytest.raises(yaml.constructor.ConstructorError, match="duplicate key: memory_node"):
        NumaCommand.from_cli().run()

    # each replica's engine: the process of its tree that holds the most memory on its GPU
    assert [entry["pid"] for entry in entries] == [process.pid + ENGINE_PID_OFFSET for process in node.processes]
    for index, report in enumerate(reports):
        assert (report["replica"], report["unbound_shared_bytes"]) == (index, PINNED_BYTES)
        assert report["resident_bytes"] - report["checked_resident_bytes"] == LIBRARY_BYTES
    assert len(reports) == REPLICA_COUNT and capsys.readouterr().out == ""
