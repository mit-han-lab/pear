import argparse
import contextlib
import ctypes
import http
import json
import math
import os
import platform
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import psutil
import pynvml
import yaml
from omegaconf import DictConfig, OmegaConf

from pear.deploy.router.engine_metrics import EngineMetrics
from pear.deploy.router.lmcache import LMCacheSidecar
from pear.deploy.router.numa_affinity import NumaAffinityVerifier
from pear.deploy.router.router import PrefixAwareRouter
from pear.utils.file_utils import write_text_atomically


class ReplicaPlacement:
    """The cores and the NUMA node a replica's processes run on, without address space randomization."""

    MPOL_BIND = 2  # set_mempolicy's mode that allocates on the given nodes only (linux/mempolicy.h)
    SET_MEMPOLICY = {"aarch64": 237, "x86_64": 238}  # the syscall's number by machine: glibc has no wrapper
    ADDR_NO_RANDOMIZE = 0x0040000  # the personality flag setarch -R sets (linux/personality.h)
    PERSONALITY_QUERY = 0xFFFFFFFF  # the personality argument that returns the current one unchanged

    def __init__(self, cpus: frozenset[int], numa_node: int) -> None:
        self.cpus = cpus
        self.numa_node = numa_node
        self.libc = ctypes.CDLL(None, use_errno=True)

    def apply(self) -> None:
        """Binds the calling process to the cores and the NUMA node's memory and turns off its address randomization."""
        # what taskset, numactl --membind and setarch -R do: the program the process executes next keeps all three
        os.sched_setaffinity(0, self.cpus)

        # the kernel reads one bit fewer than the maxnode it is given
        node_mask = (ctypes.c_ulong * 1)(1 << self.numa_node)
        node_bits = ctypes.sizeof(node_mask) * 8 + 1
        if self.libc.syscall(self.SET_MEMPOLICY[platform.machine()], self.MPOL_BIND, node_mask, node_bits) != 0:
            raise OSError(ctypes.get_errno(), "set_mempolicy")

        personality = self.libc.personality(self.PERSONALITY_QUERY)
        if self.libc.personality(personality | self.ADDR_NO_RANDOMIZE) == -1:
            raise OSError(ctypes.get_errno(), "personality")


class NodeLauncher:
    """Starts a node's replicas on their GPUs, cores and NUMA nodes, each behind its LMCache server when the node
    config has one, and the router in front, and stops them whole."""

    # the loopback address the replicas' engines listen on: a replica's ${replica.host} in the node config
    HOST = "127.0.0.1"
    HEALTH_PATH = "/health"  # the engine's route that answers once it serves
    METRICS_TIMEOUT_S = 30.0  # seconds a serving engine has to answer its metrics route
    # the node config's router.tier_sizes, the launcher's own key of that section: characters of a prompt's key per
    # token, and bytes of a host tier per token it holds
    TIER_SIZES_KEY = "tier_sizes"
    TIER_SIZE_KEYS = ("units_per_token", "host_bytes_per_token")
    # the node config's lmcache section: whether each replica has a server, the GB of its tier, and what a replica's
    # command takes then, ${replica.kv_transfer_config} among it
    LMCACHE_KEYS = ("enable", "l1_size_gb", "engine_arguments")
    LMCACHE_LOG_FILE = "lmcache_replica{index}.log"  # a replica's LMCache server's log, in the run directory
    # seconds between two polls of the replicas' health and of the node's processes, and a health route has to answer
    POLL_S = 2.0
    # the signals the launcher stops the node on, besides SIGINT: the replicas, in sessions of their own, receive none
    # of its terminal's
    EXIT_SIGNALS = (signal.SIGTERM, signal.SIGHUP)
    STOP_SIGNALS = (signal.SIGTERM, signal.SIGKILL)  # what a process group still running gets, in turn
    STOP_TIMEOUT_S = 30.0  # seconds a process group has to exit after each of its stop signals
    ROUTER_MODULE = "pear.deploy.router.main"  # the router's entry point, run in a process of its own
    # the run directory's files of a launch: the config the router runs from, and the placement manifest of the serving
    # replicas that pear.deploy.router.verify_numa checks
    ROUTER_CONFIG_FILE = "router_config.yaml"
    MANIFEST_FILE = "numa_manifest.yaml"
    # GPU indices in PCI bus order, as the node config and nvidia-smi count them: CUDA's default order leaves the
    # order of identical GPUs unspecified, so a replica could run on a GPU far from its cores
    CUDA_DEVICE_ORDER = "PCI_BUS_ID"
    # the NVIDIA driver's entries of the node's GPUs, one named by each PCI address: sorted, they count in that order
    GPU_DIRECTORY = Path("/proc/driver/nvidia/gpus")

    def __init__(self, node_config_path: Path, run_dir: Path, port: int | None) -> None:
        self.node_config = OmegaConf.load(node_config_path)
        self.port = port  # the router's, over the node config's; None: the node config's
        self.router_config = self.compose_router_config()
        self.tier_sizes = self.compose_tier_sizes()
        self.lmcache = self.compose_lmcache()

        self.run_dir = run_dir
        self.manifest_file = run_dir / self.MANIFEST_FILE
        self.router_config_file = run_dir / self.ROUTER_CONFIG_FILE
        # opens a replica's routes on the loopback address itself: a proxy the environment names gets none of them
        self.loopback_opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        self.processes: list[subprocess.Popen] = []
        self.sidecars: list[LMCacheSidecar] = []  # the replicas' LMCache servers, in the replicas' order

    @classmethod
    def from_cli(cls) -> "NodeLauncher":
        """The launcher of the node config, the run directory and the router port a command line names."""
        parser = argparse.ArgumentParser(description="Start a node's replicas and the prefix-aware router.")
        parser.add_argument("--node-config", type=Path, required=True)
        parser.add_argument("--run-dir", type=Path, required=True)
        parser.add_argument("--port", type=int)
        args = parser.parse_args()

        return cls(args.node_config, args.run_dir, args.port)

    def run(self) -> None:
        """Serves the node until the launcher is told to stop, failing on the first of its processes to exit before."""
        for exit_signal in self.EXIT_SIGNALS:
            signal.signal(exit_signal, self.on_exit_signal)

        try:
            self.start_replicas()
            self.write_manifest()
            self.processes.append(self.start_router())
            while self.exited_process() is None:
                time.sleep(self.POLL_S)

            raise RuntimeError(f"{self.exited_process()} while the node served")
        finally:
            # the stop ends in its SIGKILL within its timeouts: a later exit signal would end the launcher before that,
            # and leave a replica that ignored the SIGTERM holding its GPU
            for exit_signal in (signal.SIGINT, *self.EXIT_SIGNALS):
                signal.signal(exit_signal, signal.SIG_IGN)
            self.stop()

    def on_exit_signal(self, signum: int, frame: object) -> None:
        """Turns an exit signal into an exit, so that the launcher stops the processes it started."""
        raise SystemExit(128 + signum)  # the exit status of a process a signal ended

    def compose_router_config(self) -> DictConfig:
        """The router's config: its defaults under the node config's router section, with the replicas' addresses and
        the launch's port, its policy checked as the router checks it."""
        defaults = OmegaConf.load(PrefixAwareRouter.ROUTER_CONFIG)
        OmegaConf.set_struct(defaults, True)  # a key the defaults lack is refused, not added
        OmegaConf.set_struct(defaults.proxy, False)  # but the proxy's limits, whose fields the proxy checks itself
        # resolved in the node config, whose keys the section may name, before the defaults hold it
        section = OmegaConf.select(self.node_config, "router", default=OmegaConf.create())
        section = OmegaConf.to_container(section, resolve=True)
        section.pop(self.TIER_SIZES_KEY, None)

        router_config = OmegaConf.merge(defaults, section)
        router_config.replica_urls = [f"http://{self.HOST}:{replica.port}" for replica in self.node_config.replicas]
        if self.port is not None:
            router_config.port = self.port
        # a number out of its range fails the launch here, before any replica starts
        PrefixAwareRouter(router_config.policy, len(self.node_config.replicas))

        return router_config

    def compose_tier_sizes(self) -> dict | None:
        """The node config's router.tier_sizes, checked before any replica starts, or None when it has none."""
        tier_sizes = OmegaConf.select(self.node_config, f"router.{self.TIER_SIZES_KEY}")
        if tier_sizes is None:
            return None

        # units of a prompt's key per engine token, finite and above zero, and a host tier's bytes per token, a count
        tier_sizes = OmegaConf.to_container(tier_sizes, resolve=True)
        if sorted(tier_sizes) != sorted(self.TIER_SIZE_KEYS):
            raise KeyError(f"router.tier_sizes has {sorted(tier_sizes)}, not {sorted(self.TIER_SIZE_KEYS)}")
        units_per_token, host_bytes_per_token = (tier_sizes[key] for key in self.TIER_SIZE_KEYS)
        if not (math.isfinite(units_per_token) and units_per_token > 0):
            raise ValueError(f"router.tier_sizes' units_per_token is {units_per_token}, not a finite number above 0")
        if not (isinstance(host_bytes_per_token, int) and host_bytes_per_token > 0):
            raise ValueError(f"router.tier_sizes' host_bytes_per_token is {host_bytes_per_token}, not a count above 0")

        # the engines then size both tiers: the policy sizes neither
        policy = OmegaConf.select(self.node_config, "router.policy", default=OmegaConf.create())
        if {"hbm_blocks", "host_blocks"} & set(policy):
            raise ValueError("router.policy sizes the tiers that router.tier_sizes sizes from the engines")

        return tier_sizes

    def compose_lmcache(self) -> DictConfig | None:
        """The node config's lmcache section, checked before any replica starts, or None when no replica has a
        server."""
        lmcache = OmegaConf.select(self.node_config, "lmcache")
        if lmcache is None or not lmcache.enable:
            return None

        if sorted(lmcache) != sorted(self.LMCACHE_KEYS):
            raise KeyError(f"lmcache has {sorted(lmcache)}, not {sorted(self.LMCACHE_KEYS)}")
        if not (isinstance(lmcache.l1_size_gb, int) and lmcache.l1_size_gb > 0):
            raise ValueError(f"lmcache's l1_size_gb is {lmcache.l1_size_gb}, not a count of GB above 0")

        return lmcache

    def start_replicas(self) -> None:
        """Starts the replicas' engines, the first alone, the others once it serves, each after its LMCache server,
        then writes the router's config."""
        # the run directory, which a first launch creates, without the files of a launch before
        self.run_dir.mkdir(parents=True, exist_ok=True)
        for stale_file in (self.manifest_file, self.router_config_file):
            stale_file.unlink(missing_ok=True)

        # engines that each tune a kernel by timing its variants may pick different ones and answer a request with other
        # tokens: the first replica compiles and tunes into the caches they share, and the others start once it serves
        # and load what it picked
        first_replica, *other_replicas = range(len(self.node_config.replicas))
        for replica_wave in ([first_replica], other_replicas):
            for index in replica_wave:
                replica = self.node_config.replicas[index]
                if self.lmcache is not None:
                    self.start_sidecar(index)
                placement = ReplicaPlacement(NumaAffinityVerifier.cpu_set(str(replica.cpus)), replica.numa_node)
                # in a session of its own, so in a process group the launcher stops whole
                self.processes.append(
                    subprocess.Popen(
                        self.engine_command(index),
                        env=self.engine_environment(index),
                        preexec_fn=placement.apply,
                        start_new_session=True,
                    )
                )
            self.await_ready(replica_wave)

        if self.tier_sizes is not None:
            self.router_config = self.sized_router_config()
        write_text_atomically(self.router_config_file, OmegaConf.to_yaml(self.router_config))

    def start_sidecar(self, index: int) -> None:
        """Starts a replica's LMCache server on the replica's cores and NUMA node, back once its tier is pinned."""
        replica = self.node_config.replicas[index]
        sidecar = LMCacheSidecar(
            str(replica.gpu),
            self.lmcache.l1_size_gb,
            self.run_dir / self.LMCACHE_LOG_FILE.format(index=index),
            numa_node=replica.numa_node,
            cpus=str(replica.cpus),
            environment={"CUDA_DEVICE_ORDER": self.CUDA_DEVICE_ORDER},  # the GPU the engine's index names
        )
        # the launcher's before it starts: a stop reaches a server whose start an exit signal interrupts. One server
        # pins at a time, so the next one's check of its NUMA node's free memory counts this one's tier
        self.sidecars.append(sidecar)
        sidecar.start()

    def engine_command(self, index: int) -> list[str]:
        """A replica's engine command: the node config's, and its lmcache section's arguments behind an LMCache
        server, with its replica's fields and its index filled in."""
        replica_config = self.replica_config(index)
        command = OmegaConf.to_container(replica_config.engine.command, resolve=True)
        if self.lmcache is not None:
            command += OmegaConf.to_container(replica_config.lmcache.engine_arguments, resolve=True)

        return [str(part) for part in command]

    def engine_environment(self, index: int) -> dict[str, str]:
        """A replica's environment: the launcher's, the node config's engine variables over it, and its GPU."""
        variables = OmegaConf.to_container(self.replica_config(index).engine.env, resolve=True)

        return {
            **os.environ,
            **{name: str(value) for name, value in variables.items()},
            "CUDA_DEVICE_ORDER": self.CUDA_DEVICE_ORDER,
            "CUDA_VISIBLE_DEVICES": str(self.node_config.replicas[index].gpu),
        }

    def replica_config(self, index: int) -> DictConfig:
        """The node config as a replica reads it: its fields, its index, its address and, behind an LMCache server,
        the JSON of vLLM's connector to it under ``replica``."""
        replica = {**OmegaConf.to_container(self.node_config.replicas[index]), "index": index, "host": self.HOST}
        if self.lmcache is not None:
            replica["kv_transfer_config"] = json.dumps(self.sidecars[index].connector_config())

        return OmegaConf.merge(self.node_config, {"replica": replica})

    def await_ready(self, indices: list[int]) -> None:
        """Waits until the replicas of some indices serve, and fails once any replica started exits."""
        deadline = time.monotonic() + self.node_config.engine.start_timeout_s
        waiting_replicas = set(indices)
        while waiting_replicas:
            if time.monotonic() > deadline:
                raise TimeoutError(f"replicas {sorted(waiting_replicas)} do not serve after their start timeout")

            if self.exited_process() is not None:
                raise RuntimeError(f"{self.exited_process()} before the node served")
            for index in sorted(waiting_replicas):
                if self.is_serving(self.node_config.replicas[index].port):
                    waiting_replicas.discard(index)

            if waiting_replicas:
                time.sleep(self.POLL_S)

    def is_serving(self, port: int) -> bool:
        """Whether the engine on a port answers its health route."""
        url = f"http://{self.HOST}:{port}{self.HEALTH_PATH}"
        try:
            with self.loopback_opener.open(url, timeout=self.POLL_S) as response:
                return response.status == http.HTTPStatus.OK
        except OSError:  # urllib's errors among them: no engine listens yet, or it answers with an error
            return False

    def sized_router_config(self) -> DictConfig:
        """The router's config with its picture of a replica's two tiers: HBM as large as the smallest serving
        engine's KV cache, the host tier as large as a replica's LMCache tier."""
        units_per_token = self.tier_sizes["units_per_token"]
        # a replica's LMCache tier in bytes, GB of 1024 MB as its server sizes it: none without LMCache
        host_bytes = self.lmcache.l1_size_gb * 1024**3 if self.lmcache is not None else 0
        # the tokens of the smallest KV cache in HBM, and those a host tier holds
        tier_tokens = {
            "hbm_blocks": min(self.engine_cache_tokens(index) for index in range(len(self.node_config.replicas))),
            "host_blocks": host_bytes // self.tier_sizes["host_bytes_per_token"],
        }
        # in the router's blocks, each block_units of a prompt's key
        block_units = self.router_config.policy.block_units
        tier_blocks = {key: int(tokens * units_per_token / block_units) for key, tokens in tier_tokens.items()}

        return OmegaConf.merge(self.router_config, {"policy": tier_blocks})

    def engine_cache_tokens(self, index: int) -> int:
        """The tokens of a serving replica's KV cache, as its engine's metrics report them."""
        port = self.node_config.replicas[index].port
        url = f"http://{self.HOST}:{port}{EngineMetrics.PATH}"
        with self.loopback_opener.open(url, timeout=self.METRICS_TIMEOUT_S) as response:
            metrics = EngineMetrics(response.read().decode())

        try:
            return metrics.cache_tokens()
        except ValueError as error:
            raise RuntimeError(f"replica {index} reports no KV cache size in its metrics") from error

    def write_manifest(self) -> None:
        """Writes where each serving replica runs, as the NUMA verifier reads it, with its LMCache server's process."""
        gpu_addresses = sorted(entry.name for entry in self.GPU_DIRECTORY.iterdir())
        replicas = [
            {
                "replica": index,
                "pci_bus": gpu_addresses[replica.gpu],
                "cpus": str(replica.cpus),
                "memory_node": replica.numa_node,
                "pid": self.engine_pid(self.processes[index].pid, gpu_addresses[replica.gpu]),
            }
            for index, replica in enumerate(self.node_config.replicas)
        ]
        # beside the engine the verifier checks: a server checks its own tier's NUMA node as it starts
        for entry, sidecar in zip(replicas, self.sidecars):
            entry["lmcache_pid"] = sidecar.process.pid

        write_text_atomically(self.manifest_file, yaml.safe_dump({"replicas": replicas}, sort_keys=False))

    def engine_pid(self, replica_pid: int, gpu_address: str) -> int:
        """The pid of a replica's engine: the process of its tree that holds the most memory on the replica's GPU."""
        # the engine holds the model and its KV cache: more than the API frontend that started it or a helper of either
        replica_process = psutil.Process(replica_pid)
        tree_pids = {replica_pid, *(process.pid for process in replica_process.children(recursive=True))}
        gpu_bytes = {pid: size for pid, size in self.gpu_memory(gpu_address).items() if pid in tree_pids}
        if not gpu_bytes:
            raise RuntimeError(f"no process of replica {replica_pid}'s tree holds memory on GPU {gpu_address}")

        return max(gpu_bytes, key=gpu_bytes.get)

    @staticmethod
    def gpu_memory(gpu_address: str) -> dict[int, int]:
        """The bytes each compute process holds on the GPU at a PCI address, as the NVIDIA driver reports them."""
        pynvml.nvmlInit()
        try:
            device = pynvml.nvmlDeviceGetHandleByPciBusId(gpu_address)
            return {
                process.pid: int(process.usedGpuMemory or 0)
                for process in pynvml.nvmlDeviceGetComputeRunningProcesses(device)
            }
        finally:
            pynvml.nvmlShutdown()

    def start_router(self) -> subprocess.Popen:
        """Starts the router on the config the launcher wrote, in a session of its own."""
        command = [sys.executable, "-m", self.ROUTER_MODULE, "--config", str(self.router_config_file)]

        return subprocess.Popen(command, start_new_session=True)

    def exited_process(self) -> str | None:
        """The first process the launcher started that has exited, named with its status, or None while all run: the
        replicas in their order, the router, then the replicas' LMCache servers."""
        names = [f"replica {index}" for index in range(len(self.node_config.replicas))] + ["the router"]
        processes = list(zip(names, self.processes))
        processes += [(f"{name}'s LMCache server", sidecar.process) for name, sidecar in zip(names, self.sidecars)]

        return next(
            (f"{name} exited with {process.returncode}" for name, process in processes if process.poll() is not None),
            None,
        )

    def stop(self) -> None:
        """Stops the process group of each process the launcher started, by SIGTERM then SIGKILL, then the replicas'
        LMCache servers."""
        # the group, not its leader alone: an engine whose frontend died first, killed or crashed, is in it still
        for stop_signal in self.STOP_SIGNALS:
            for group in self.running_groups():
                with contextlib.suppress(ProcessLookupError):  # its last process exits meanwhile
                    os.killpg(group, stop_signal)

            deadline = time.monotonic() + self.STOP_TIMEOUT_S
            while self.running_groups() and time.monotonic() < deadline:
                time.sleep(self.POLL_S)

        # after the engines, whose KV cache they map
        for sidecar in self.sidecars:
            sidecar.stop()

    def running_groups(self) -> list[int]:
        """The process groups of the processes the launcher started that a process is still in."""
        groups = []
        for process in self.processes:
            process.poll()  # reaps an exited leader, whose zombie would keep its group
            with contextlib.suppress(ProcessLookupError):
                os.killpg(process.pid, 0)  # signal 0 only checks that the group has a process
                groups.append(process.pid)

        return groups


def main() -> None:
    NodeLauncher.from_cli().run()


if __name__ == "__main__":
    main()
