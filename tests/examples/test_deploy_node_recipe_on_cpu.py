import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import NamedTuple

import pytest
from omegaconf import DictConfig, OmegaConf

from pear.deploy.router.lmcache import LMCacheSidecar
from pear.deploy.router.node_launcher import NodeLauncher
from pear.deploy.router.router import PrefixAwareRouter
from repository import REPO
from server_recipe import ServerRecipeConfig
from vllm_serve import ServeCommandLine

RECIPE_DIR = REPO / "examples/models/qwen3_8_27b_pear/deploy"  # the shipped deploy recipes
NODE_CONFIG = RECIPE_DIR / "node/gb300_4xtp1.yaml"  # the default 4xGB300 node config its launcher starts
SERVER_MODULE = "pear.deploy.server.main"  # what each replica's command runs
LAUNCHER_MODULE = "pear.deploy.router.node_launcher"  # what run_node_server.sh runs in the training environment
# what run_node_server.sh exports for node/<NODE>.yaml and the replicas it starts
RECIPE_VARIABLES = ("WORK_DIR", "MODEL", "DRAFT", "KV_DTYPE", "RUN", "VERL_ENV", "LOCAL_DIR")
USER = "node_user"  # who runs the recipe: its default LOCAL_DIR is theirs
LOCAL_DIR = f"/var/tmp/{USER}/pear"  # the recipe's default directory of the node's caches
KV_DTYPE = "fp8_e4m3"  # the recipe's default KV cache dtype
ROUTER_PORT = 8080  # where the clients reach the node by default
# the README's tables, by their header rows and section: the replicas' placement and the node recipe's variables
REPLICA_TABLE = "| Replica | GPU | Grace cores | NUMA node | Port |"
NODE_VARIABLES_SECTION = "### Node Variables"
VARIABLE_TABLE = "| Variable | Default | Meaning |"
USER_SETTING = re.compile(r"^(\w+)=\$\{\1:([?-])", re.MULTILINE)  # a recipe's setting: ? stops without it, - defaults
MAX_CONCURRENCY = 64  # default concurrent requests per replica of the node recipe
TP1_GPU_SHARE = 0.95  # GPU memory fraction of each unified TP1 replica
SINGLE_GPU_SHARE = 0.85  # GPU memory fraction of the single-replica deploy recipe
ROUTER_CAPACITY = 512  # admission limit of the standalone router policy
GPU_CAPABILITY = (10, 3)  # the compute capability of the node's GPUs, by which deploy kernels select their backend
LMCACHE_TIER_GB = 96  # GB of each replica's LMCache tier in the node recipe
NUMA_NODE_GB = 480  # memory of each of the node's two NUMA nodes, which two replicas share
KV_CACHE_TOKENS = 4_622_704  # the tokens of a replica's KV cache, as its engine reports them
# the router's picture of a replica's tiers then, in its blocks of 256 units at 5 units a token: those tokens, and
# those of an LMCache tier of 96 GB at 131,072 bytes each
TIER_BLOCKS = {"hbm_blocks": 90287, "host_blocks": 15360}
# what vLLM's server gets of a replica's cache settings behind an LMCache server, by name, and vLLM's own without
LMCACHE_ENGINE_VALUES = {"enable_extensible_kv_cache": False, "prefix_cache_retention_interval": None}
VLLM_ENGINE_VALUES = {"enable_extensible_kv_cache": None, "prefix_cache_retention_interval": 0}
# the variables of scripts/gpu_process_variables.sh that place the caches of what a process compiles under LOCAL_DIR
CACHE_VARIABLES = (
    "VLLM_CACHE_ROOT",
    "TORCHINDUCTOR_CACHE_DIR",
    "TRITON_CACHE_DIR",
    "TORCH_EXTENSIONS_DIR",
    "CUDA_CACHE_PATH",
    "FLASHINFER_WORKSPACE_BASE",
    "FLASH_ATTENTION_CUTE_DSL_CACHE_DIR",
)
# the variables run_node_server.sh exports for the launcher and every replica it spawns
LAUNCHER_INHERITED_VARIABLES = (*RECIPE_VARIABLES, *CACHE_VARIABLES, "OMP_NUM_THREADS", "MKL_NUM_THREADS")
# an environment's Python: it names its packages' directory, and records its own path, its directory, its arguments
# and its environment
STAND_IN_PYTHON = """#!/bin/sh
[ "$1" != -c ] || exec echo /nowhere
printf '%s\\0' "$0" "$PWD" "$@" > "$RECORD_DIR/process"
env -0 > "$RECORD_DIR/environment"
"""
# a deploy server's run: its config, the names to read and the node's GPU in as JSON, the values out as JSON; the GPU,
# its event loop and vLLM's server are stand-ins, so it returns once vLLM's parser has read and checked its options
SERVER_RUN = """
import dataclasses
import json
import sys
from types import SimpleNamespace

from omegaconf import OmegaConf
from vllm.platforms import current_platform
from vllm.platforms.interface import DeviceCapability

from pear.deploy.server import main

config, names, device_type, capability = json.loads(sys.argv[1])
served_args = []
current_platform.device_type = device_type
current_platform.get_device_capability = lambda *arguments, **options: DeviceCapability(*capability)
main.uvloop = SimpleNamespace(run=served_args.append)
main.run_server = lambda args: args
main.DeployServer(OmegaConf.create(config)).run()
(args,) = served_args
print(json.dumps({name: getattr(args, name) for name in names}, default=dataclasses.asdict))
"""


class Launch(NamedTuple):
    """What a stand-in Python recorded of its run: its own path, its directory, its arguments and its environment."""

    python: str
    directory: str
    arguments: list[str]
    variables: dict[str, str]


class StandInNode:
    """A node under a test's directory whose environments' Pythons are stand-ins, and the recipe's runs on it."""

    def __init__(self, root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self.root, self.monkeypatch = root, monkeypatch
        self.record_dir = root / "record"
        self.record_dir.mkdir()
        self.verl_env = self.add_environment("work/envs/verl")
        # the launcher's LMCache servers are made and not started: vLLM's connector to each names its port
        monkeypatch.setattr(LMCacheSidecar, "start", lambda sidecar: None)
        # what a user must give run_node_server.sh, and who they are
        self.variables = {"WORK_DIR": str(root / "work"), "MODEL": "/model", "RUN": str(root / "run"), "USER": USER}

    def add_environment(self, name: str) -> Path:
        """Writes an environment under the node's directory, its Python a stand-in."""
        python = self.root / name / "bin" / "python"
        python.parent.mkdir(parents=True)
        python.write_text(STAND_IN_PYTHON)
        python.chmod(0o755)

        return python.parents[1]

    def launcher(self, *arguments: str, **variables: str) -> NodeLauncher:
        """The launcher as run_node_server.sh starts it: on the command line and in the environment the recipe gives it,
        with the LMCache server of each replica its node config has one for."""
        launch = self.launch(self.serve(*arguments, **variables))
        for name in LAUNCHER_INHERITED_VARIABLES:
            self.monkeypatch.setenv(name, launch.variables[name])
        self.monkeypatch.setattr(sys, "argv", [LAUNCHER_MODULE, *launch.arguments[2:]])

        launcher = NodeLauncher.from_cli()
        if launcher.lmcache is not None:
            for index in range(len(launcher.node_config.replicas)):
                launcher.start_sidecar(index)

        return launcher

    def launcher_without_lmcache(self) -> NodeLauncher:
        """The launcher of the node recipe with its LMCache turned off, as a user's own node config has it."""
        node_config = OmegaConf.load(NODE_CONFIG)
        node_config.lmcache.enable = False
        OmegaConf.save(node_config, self.root / "node.yaml")

        return self.launcher("--node-config", str(self.root / "node.yaml"))

    def serve(self, *arguments: str, **variables: str) -> subprocess.CompletedProcess:
        """Runs run_node_server.sh with a user's extra arguments and variables, from outside the repository."""
        environment = {"PATH": os.environ["PATH"], **self.variables, **variables}

        return self.run(["bash", str(RECIPE_DIR / "run_node_server.sh"), *arguments], environment, self.root)

    def run(self, command: list[str], environment: dict[str, str], directory: Path) -> subprocess.CompletedProcess:
        """Runs a command of the recipe, whose stand-in Python records its run in place of the run before."""
        (self.record_dir / "process").unlink(missing_ok=True)

        return subprocess.run(
            command,
            env={**environment, "RECORD_DIR": str(self.record_dir)},
            cwd=directory,
            capture_output=True,
            text=True,
        )

    def launch(self, process: subprocess.CompletedProcess) -> Launch:
        """The record of the stand-in Python a run of the recipe ended in."""
        assert process.returncode == 0, process.stderr
        python, directory, *arguments = (self.record_dir / "process").read_text().split("\0")[:-1]
        environment = (self.record_dir / "environment").read_text().split("\0")[:-1]

        return Launch(python, directory, arguments, dict(item.split("=", 1) for item in environment))


class ServeRecipe:
    """The node recipe's replica configs, served as the deploy server serves them."""

    @staticmethod
    def served_values(config: DictConfig, names: tuple[str, ...]) -> dict:
        """The values vLLM's server gets, by name, from the deploy server's run of a composed config on the node's GPU,
        in a process of its own: importing the deploy server imports vLLM's, and vLLM sets up the logging of a process
        that does."""
        gpu = [ServeCommandLine.DEVICE_TYPE, GPU_CAPABILITY]
        payload = json.dumps([OmegaConf.to_container(config, resolve=True), list(names), *gpu])
        process = subprocess.run([sys.executable, "-c", SERVER_RUN, payload], cwd=REPO, capture_output=True, text=True)

        assert process.returncode == 0, process.stderr
        return json.loads(process.stdout.splitlines()[-1])


class ReadmeTable:
    """A table of the deploy README, found by its header row (optionally after a section heading)."""

    @staticmethod
    def rows(header: str, *, section: str | None = None) -> list[dict[str, str]]:
        """The table's rows, each one's cells by their column."""
        lines = (RECIPE_DIR / "README.md").read_text().splitlines()
        start = lines.index(section) + 1 if section is not None else 0
        header_index = lines.index(header, start)
        columns = [cell.strip() for cell in header.strip("|").split("|")]
        rows = []
        # past the header and the rule under it, to the table's end
        for line in lines[header_index + 2 :]:
            if not line.startswith("|"):
                break
            rows.append(dict(zip(columns, (cell.strip() for cell in line.strip("|").split("|")), strict=True)))

        return rows


@pytest.fixture
def node(tmp_path, monkeypatch) -> StandInNode:
    """A node of stand-in environments in the test's directory."""
    return StandInNode(tmp_path, monkeypatch)


@pytest.fixture
def launcher(node) -> NodeLauncher:
    """The launcher of the shipped node recipe, as run_node_server.sh starts it for a user's required variables."""
    return node.launcher()


def test_the_recipe_starts_the_launcher_from_the_repository_s_root_on_its_node_its_run_directory_and_its_port(node):
    launch = node.launch(node.serve())

    work_dir, run_dir = node.variables["WORK_DIR"], node.variables["RUN"]
    assert launch.python == str(node.verl_env / "bin" / "python")
    assert launch.directory == str(REPO)
    assert launch.arguments == [
        *("-m", LAUNCHER_MODULE, "--node-config", str(NODE_CONFIG)),
        *("--run-dir", run_dir, "--port", str(ROUTER_PORT)),
    ]
    assert {name: launch.variables[name] for name in RECIPE_VARIABLES} == {
        "WORK_DIR": work_dir,
        "MODEL": "/model",
        "DRAFT": f"{work_dir}/models/Qwen3.8-27B-PEAR-DFlash2",
        "KV_DTYPE": KV_DTYPE,
        "RUN": run_dir,
        "VERL_ENV": str(node.verl_env),
        "LOCAL_DIR": LOCAL_DIR,
    }
    # the launcher under a GPU machine's process variables, which the replicas and LMCache servers it starts inherit:
    # numactl and numastat where the installer put them, LMCache's usage report off, OpenMP/MKL single-threaded
    assert f"{work_dir}/envs/numactl/bin" in launch.variables["PATH"].split(":")
    assert launch.variables["LMCACHE_TRACK_USAGE"] == "false"
    assert launch.variables["OMP_NUM_THREADS"] == "1"
    assert launch.variables["MKL_NUM_THREADS"] == "1"
    # the node config's own port, which the launcher's --port replaces
    assert OmegaConf.load(NODE_CONFIG).router.port == ROUTER_PORT


def test_the_recipe_hands_the_launcher_a_user_s_settings_and_extra_arguments(node):
    own_env = node.add_environment("own_env")
    settings = {"DRAFT": "/draft", "KV_DTYPE": "bfloat16", "VERL_ENV": str(own_env), "LOCAL_DIR": "/local"}

    launch = node.launch(node.serve("--port", "9191", PORT="9090", NODE="custom_node", **settings))

    assert launch.python == str(own_env / "bin" / "python")
    assert launch.arguments == [
        *("-m", LAUNCHER_MODULE, "--node-config", str(RECIPE_DIR / "node/custom_node.yaml")),
        *("--run-dir", node.variables["RUN"], "--port", "9090", "--port", "9191"),
    ]
    assert {name: launch.variables[name] for name in settings} == settings


@pytest.mark.parametrize("variable", ("WORK_DIR", "MODEL", "RUN"))
def test_the_recipe_stops_before_the_launcher_without_a_required_variable(node, variable):
    del node.variables[variable]

    process = node.serve()

    assert process.returncode != 0
    assert f"{variable}: " in process.stderr
    assert not (node.record_dir / "process").exists()


def test_the_readme_s_variables_are_the_recipe_s_settings_required_where_it_stops_without_them():
    recipe = (RECIPE_DIR / "run_node_server.sh").read_text()
    settings = recipe.partition("# ---- user-adjustable ----\n")[2].partition("# ---- end user-adjustable ----\n")[0]

    required_settings = {name: mark == "?" for name, mark in USER_SETTING.findall(settings)}

    assert required_settings == {
        row["Variable"].strip("`"): row["Default"] == "Required"
        for row in ReadmeTable.rows(VARIABLE_TABLE, section=NODE_VARIABLES_SECTION)
    }


def test_the_node_config_sets_no_variable_of_a_replica_s_environment():
    assert OmegaConf.load(NODE_CONFIG).engine.env == {}


def test_the_node_config_places_the_replicas_as_the_readme_s_table_says():
    replicas = OmegaConf.load(NODE_CONFIG).replicas

    assert ReadmeTable.rows(REPLICA_TABLE) == [
        {
            "Replica": str(index),
            "GPU": str(replica.gpu),
            "Grace cores": str(replica.cpus),
            "NUMA node": str(replica.numa_node),
            "Port": str(replica.port),
        }
        for index, replica in enumerate(replicas)
    ]


def test_the_launcher_keeps_the_router_s_config_and_the_placement_manifest_in_the_recipe_s_run_directory(
    node, launcher
):
    run_dir = Path(node.variables["RUN"])

    assert launcher.node_config == OmegaConf.load(NODE_CONFIG) and launcher.run_dir == run_dir
    assert launcher.router_config_file == run_dir / "router_config.yaml"
    assert launcher.manifest_file == run_dir / "numa_manifest.yaml"


def test_each_replica_keeps_the_environment_its_launcher_s_shell_names(node, launcher):
    for index in range(len(launcher.node_config.replicas)):
        environment = launcher.engine_environment(index)

        assert environment["VERL_ENV"] == str(node.verl_env)
        assert (environment["WORK_DIR"], environment["LOCAL_DIR"]) == (node.variables["WORK_DIR"], LOCAL_DIR)


def test_each_replica_serves_its_port_on_the_loopback_address_with_the_tp1_kernels_and_the_dflash2_draft(
    node, launcher
):
    # the single-GPU recipe's config on a GB300, as its run_server.sh composes it
    assert ServerRecipeConfig.of("gb300").engine.gpu_memory_utilization == SINGLE_GPU_SHARE

    for index, replica in enumerate(launcher.node_config.replicas):
        command = launcher.engine_command(index)
        config = ServerRecipeConfig.of_arguments(command[3:])

        assert command[:3] == [str(node.verl_env / "bin" / "python"), "-m", SERVER_MODULE]
        assert f"hydra.run.dir={node.variables['RUN']}/replica{index}" in command
        assert OmegaConf.to_container(config.server) == {
            "host": NodeLauncher.HOST,
            "port": replica.port,
            "served_model_name": "qwen3_8_27b",
            "enable_prompt_tokens_details": True,
        }
        assert config.engine.kv_cache_dtype == KV_DTYPE
        assert config.engine.gpu_memory_utilization == TP1_GPU_SHARE
        assert config.engine.max_num_seqs == MAX_CONCURRENCY
        assert config.kernels == "pear.models.qwen3_5.deploy.batched_deploy_kernels.Qwen3_5BatchedDeployKernels"
        assert config.speculative.method == "pear_dflash2"
        assert config.draft == f"{node.variables['WORK_DIR']}/models/Qwen3.8-27B-PEAR-DFlash2"


def test_each_replica_s_lmcache_server_is_on_its_gpu_cores_and_numa_node_and_its_engine_names_vllm_s_connector(
    node, launcher
):
    replicas = launcher.node_config.replicas
    run_dir = Path(node.variables["RUN"])

    assert len(launcher.sidecars) == len(replicas)
    for index, (replica, sidecar) in enumerate(zip(replicas, launcher.sidecars, strict=True)):
        config = ServerRecipeConfig.of_arguments(launcher.engine_command(index)[3:])

        # the replica's own GPU, in the launcher's order, its cores and its memory's NUMA node, and the recipe's tier
        assert sidecar.cuda_visible_devices == str(replica.gpu)
        assert sidecar.environment == {"CUDA_DEVICE_ORDER": NodeLauncher.CUDA_DEVICE_ORDER}
        assert (sidecar.cpus, sidecar.numa_node) == (str(replica.cpus), replica.numa_node)
        assert (sidecar.l1_size_gb, sidecar.log_path) == (LMCACHE_TIER_GB, run_dir / f"lmcache_replica{index}.log")
        # LMCache's connector to that server, the KV cache it shares allocated whole, every boundary's state kept
        assert json.loads(config.engine.kv_transfer_config) == sidecar.connector_config()
        assert config.engine.enable_extensible_kv_cache is False
        assert config.engine.prefix_cache_retention_interval == "None"
        assert not {"kv_offloading_size", "kv_offloading_backend"} & set(config.engine)
    # a server a replica, each on a port of its own
    assert len({sidecar.port for sidecar in launcher.sidecars}) == len(replicas)
    assert len({sidecar.http_port for sidecar in launcher.sidecars}) == len(replicas)


def test_the_replicas_lmcache_tiers_fit_the_numa_node_they_share():
    node_config = OmegaConf.load(NODE_CONFIG)

    assert node_config.lmcache.enable and node_config.lmcache.l1_size_gb == LMCACHE_TIER_GB
    for numa_node in {replica.numa_node for replica in node_config.replicas}:
        tier_gb = sum(LMCACHE_TIER_GB for replica in node_config.replicas if replica.numa_node == numa_node)
        # each server starts only where its tier and the memory it leaves free fit, the last one beside the others'
        assert tier_gb + LMCacheSidecar.NUMA_HEADROOM_GB <= NUMA_NODE_GB


def test_a_node_without_lmcache_starts_its_replicas_on_vllm_s_own_cache_settings(node):
    launcher = node.launcher_without_lmcache()

    assert launcher.lmcache is None and launcher.sidecars == []
    for index in range(len(launcher.node_config.replicas)):
        config = ServerRecipeConfig.of_arguments(launcher.engine_command(index)[3:])

        assert not set(config.engine) & {"kv_transfer_config", *LMCACHE_ENGINE_VALUES}


def test_the_router_s_config_is_the_node_s_listener_its_replicas_and_a_replica_full_at_its_engine_s_requests(launcher):
    defaults = OmegaConf.to_container(OmegaConf.load(PrefixAwareRouter.ROUTER_CONFIG))

    # the router's whole config: the node's listener, its replicas on the loopback address, and a replica full at the
    # requests its engine runs
    assert OmegaConf.to_container(launcher.router_config) == {
        **defaults,
        "host": "0.0.0.0",
        "port": ROUTER_PORT,
        "replica_urls": [f"http://{NodeLauncher.HOST}:{replica.port}" for replica in launcher.node_config.replicas],
        "policy": {**defaults["policy"], "max_running_requests": MAX_CONCURRENCY},
    }


@pytest.mark.parametrize("has_lmcache", [True, False], ids=["lmcache", "without_lmcache"])
def test_the_router_s_host_tier_is_a_replica_s_lmcache_tier_and_none_without_lmcache(node, monkeypatch, has_lmcache):
    monkeypatch.setattr(NodeLauncher, "engine_cache_tokens", lambda self, index: KV_CACHE_TOKENS)
    launcher = node.launcher() if has_lmcache else node.launcher_without_lmcache()

    policy = launcher.sized_router_config().policy

    assert policy.hbm_blocks == TIER_BLOCKS["hbm_blocks"]
    assert policy.host_blocks == (TIER_BLOCKS["host_blocks"] if has_lmcache else 0)


@pytest.mark.parametrize("capacity", (MAX_CONCURRENCY // 2, 96, 128, ROUTER_CAPACITY))
def test_router_counts_a_replica_full_at_the_requests_its_engine_runs(node, capacity):
    node_config = OmegaConf.load(NODE_CONFIG)
    node_config.engine.max_num_seqs = capacity
    OmegaConf.save(node_config, node.root / "node.yaml")

    configured_node = node.launcher("--node-config", str(node.root / "node.yaml"))

    for index in range(len(configured_node.node_config.replicas)):
        config = ServerRecipeConfig.of_arguments(configured_node.engine_command(index)[3:])
        assert config.engine.max_num_seqs == capacity
    assert configured_node.router_config.policy.max_running_requests == capacity
    assert OmegaConf.load(PrefixAwareRouter.ROUTER_CONFIG).policy.max_running_requests == ROUTER_CAPACITY


@pytest.mark.parametrize("has_lmcache", [True, False], ids=["lmcache", "without_lmcache"])
def test_vllm_serves_a_replica_s_command_line_as_composed(node, has_lmcache):
    launcher = node.launcher() if has_lmcache else node.launcher_without_lmcache()
    index = len(launcher.node_config.replicas) - 1  # the last replica, whose port is not vLLM's default one
    config = ServerRecipeConfig.of_arguments(launcher.engine_command(index)[3:])
    names = ("port", "enable_prompt_tokens_details", "kv_cache_dtype", "gpu_memory_utilization", "max_num_seqs")
    cache_values = LMCACHE_ENGINE_VALUES if has_lmcache else VLLM_ENGINE_VALUES

    values = ServeRecipe.served_values(config, (*names, "kv_transfer_config", *cache_values))

    # vLLM's connector as it parsed it: LMCache's to the replica's server, or none
    connector = values.pop("kv_transfer_config")
    if has_lmcache:
        sidecar_connector = launcher.sidecars[index].connector_config()
        assert {name: connector[name] for name in sidecar_connector} == sidecar_connector
    else:
        assert connector is None
    assert values == {
        "port": launcher.node_config.replicas[index].port,
        "enable_prompt_tokens_details": True,
        "kv_cache_dtype": KV_DTYPE,
        "gpu_memory_utilization": TP1_GPU_SHARE,
        "max_num_seqs": MAX_CONCURRENCY,
        **cache_values,
    }


def test_every_replica_compiles_and_tunes_into_the_node_s_one_cache(node, monkeypatch):
    for name in CACHE_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    launcher = node.launcher()

    cache_dirs = set()
    for index, replica in enumerate(launcher.node_config.replicas):
        command = launcher.engine_command(index)
        launch = node.launch(node.run(command, launcher.engine_environment(index), REPO))

        assert launch.python == str(node.verl_env / "bin" / "python")
        assert launch.arguments == ["-m", SERVER_MODULE, *command[3:]]
        assert launch.variables["CUDA_VISIBLE_DEVICES"] == str(replica.gpu)
        assert launch.variables["CUDA_DEVICE_ORDER"] == NodeLauncher.CUDA_DEVICE_ORDER
        assert launch.variables["LOCAL_DIR"] == LOCAL_DIR
        assert launch.variables["OMP_NUM_THREADS"] == "1"
        assert launch.variables["MKL_NUM_THREADS"] == "1"
        for name in CACHE_VARIABLES:
            assert os.path.commonpath([launch.variables[name], LOCAL_DIR]) == LOCAL_DIR, name
            cache_dirs.add(launch.variables[name])

    assert len(cache_dirs) == len(CACHE_VARIABLES)
