import os
from types import SimpleNamespace

import pytest
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from omegaconf import DictConfig
from vllm.utils.import_utils import resolve_obj_by_qualname

from pear.deploy.server.main import DeployServer
from pear.deploy.server.worker_extension import DeployWorkerExtension
from pear.models.kernels import DeployKernels, RolloutKernels
from repository import REPO

TEST_VARIABLE = "PEAR_DEPLOY_TEST_VARIABLE"  # an environment variable of the config's env


class RecordingKernels(DeployKernels):
    """Deploy kernels that record what the server and the workers give them, and install nothing."""

    server_settings = []
    worker_configs = []
    checked_models = []

    @classmethod
    def configure_server(cls, compilation_config: dict, max_num_seqs: int, max_num_batched_tokens: int) -> None:
        cls.server_settings.append((compilation_config, max_num_seqs, max_num_batched_tokens))

    @classmethod
    def install_worker(cls, vllm_config: object) -> None:
        cls.worker_configs.append(vllm_config)

    @classmethod
    def check_model(cls, model: object, vllm_config: object) -> None:
        cls.checked_models.append((model, vllm_config))


class ScheduleKernels(RecordingKernels):
    """Deploy kernels that set more than the compilation settings: a draft schedule in the speculative config."""

    SCHEDULE = [[1, 4, 7]]  # a draft schedule, as vLLM's num_speculative_tokens_per_batch_size takes one

    @classmethod
    def configure_engine(cls, engine_args: dict) -> None:
        super().configure_engine(engine_args)
        engine_args["speculative_config"]["num_speculative_tokens_per_batch_size"] = cls.SCHEDULE


class RefusingKernels(RecordingKernels):
    """Deploy kernels that refuse the model a worker built."""

    REFUSAL = "the worker built another model"

    @classmethod
    def check_model(cls, model: object, vllm_config: object) -> None:
        raise RuntimeError(cls.REFUSAL)


class LoadingWorker:
    """What the extension reads of a vLLM worker: its load, which builds the model its runner then holds."""

    MODEL = object()  # the model a load builds

    def __init__(self, vllm_config: object) -> None:
        self.model_runner = None
        self.load_options = None

    def load_model(self, **load_options: bool) -> None:
        self.load_options = load_options
        self.model_runner = SimpleNamespace(get_model=lambda: self.MODEL)


class DeployConfig:
    """The deploy config composed with overrides, as its entry points compose it."""

    KERNELS = f"{RecordingKernels.__module__}.{RecordingKernels.__qualname__}"
    SCHEDULE_KERNELS = f"{ScheduleKernels.__module__}.{ScheduleKernels.__qualname__}"
    REFUSING_KERNELS = f"{RefusingKernels.__module__}.{RefusingKernels.__qualname__}"

    @staticmethod
    def of(overrides: list[str]) -> DictConfig:
        GlobalHydra.instance().clear()
        with initialize_config_dir(config_dir=str(REPO / "pear" / "configs"), version_base=None):
            return compose(config_name="server", overrides=["model=checkpoint", *overrides])


@pytest.fixture
def worker_cls(monkeypatch) -> type:
    # vLLM adds the extension to its worker class's bases: the extension's __new__ then makes each worker
    for records in ("worker_configs", "checked_models"):
        monkeypatch.setattr(RecordingKernels, records, [])

    return type("ExtendedWorker", (LoadingWorker, DeployWorkerExtension), {})


def test_the_server_names_the_deploy_worker_extension():
    # vLLM resolves the name in every worker process, as here
    assert resolve_obj_by_qualname(DeployServer.WORKER_EXTENSION) is DeployWorkerExtension


def test_the_options_become_vllm_s_command_line():
    options = {
        "enable_prefix_caching": True,
        "enforce_eager": False,
        "cudagraph_capture_sizes": [1, 4],
        "limit_mm_per_prompt": {"image": 2},
        "seed": 0,
        "quantization": None,
    }

    assert DeployServer.command_line(options) == [
        "--enable-prefix-caching",
        "--no-enforce-eager",
        "--cudagraph-capture-sizes",
        "1",
        "4",
        "--limit-mm-per-prompt",
        '{"image": 2}',
        "--seed",
        "0",
    ]


def test_a_draft_decodes_as_the_speculative_config_says():
    config = DeployConfig.of(["draft=drafter", "+speculative.method=dflash", "+speculative.num_speculative_tokens=7"])

    speculative_config = DeployServer(config).engine_args()["speculative_config"]

    assert speculative_config == {"method": "dflash", "num_speculative_tokens": 7, "model": "drafter"}


def test_without_a_draft_the_engine_decodes_alone():
    assert "speculative_config" not in DeployServer(DeployConfig.of([])).engine_args()


def test_the_kernels_configure_the_server_and_are_named_to_its_engine_processes(monkeypatch):
    for variable in (DeployKernels.ENV, TEST_VARIABLE):
        monkeypatch.delenv(variable, raising=False)
    monkeypatch.setattr(RecordingKernels, "server_settings", [])
    overrides = [
        f"kernels={DeployConfig.KERNELS}",
        f"+env.{TEST_VARIABLE}='1'",
        "+engine.compilation_config={cudagraph_mode: FULL}",
        "+engine.max_num_batched_tokens=8192",
    ]
    server = DeployServer(DeployConfig.of(overrides))

    server.prepare(server.engine_args())

    assert os.environ[TEST_VARIABLE] == "1"
    assert DeployKernels.from_env() is RecordingKernels
    assert RecordingKernels.server_settings == [({"cudagraph_mode": "FULL"}, 1, 8192)]


def test_kernels_that_set_more_take_the_engine_s_whole_arguments(monkeypatch):
    monkeypatch.delenv(DeployKernels.ENV, raising=False)
    monkeypatch.setattr(RecordingKernels, "server_settings", [])
    overrides = [
        f"kernels={DeployConfig.SCHEDULE_KERNELS}",
        "draft=drafter",
        "+speculative.num_speculative_tokens=7",
        "+engine.compilation_config={cudagraph_mode: FULL}",
        "+engine.max_num_batched_tokens=8192",
    ]
    server = DeployServer(DeployConfig.of(overrides))
    engine_args = server.engine_args()

    server.prepare(engine_args)

    # the compilation settings as before, and the arguments vLLM then parses hold what the kernels set in them
    assert RecordingKernels.server_settings == [({"cudagraph_mode": "FULL"}, 1, 8192)]
    assert engine_args["speculative_config"] == {
        "num_speculative_tokens": 7,
        "model": "drafter",
        "num_speculative_tokens_per_batch_size": ScheduleKernels.SCHEDULE,
    }


@pytest.mark.parametrize("kernels", [[], [f"kernels={DeployConfig.KERNELS}"]], ids=["vllm", "kernels"])
def test_the_server_drops_rollout_kernels_from_its_shell(monkeypatch, kernels):
    # a training run's shell names them: the server's vLLM plugins would register their model
    monkeypatch.setenv(RolloutKernels.ENV, "pear.models.kernels.RolloutKernels")
    monkeypatch.delenv(DeployKernels.ENV, raising=False)
    overrides = ["+engine.compilation_config={}", "+engine.max_num_batched_tokens=8192"]
    server = DeployServer(DeployConfig.of([*kernels, *overrides]))

    server.prepare(server.engine_args())

    assert RolloutKernels.ENV not in os.environ


def test_the_server_keeps_the_rollout_kernels_its_config_names(monkeypatch):
    monkeypatch.setenv(RolloutKernels.ENV, "pear.models.kernels.TrainingKernels")
    server = DeployServer(DeployConfig.of([f"+env.{RolloutKernels.ENV}=pear.models.kernels.RolloutKernels"]))

    server.prepare(server.engine_args())

    assert RolloutKernels.from_env() is RolloutKernels


def test_without_kernels_the_server_drops_a_class_path_from_its_shell(monkeypatch):
    monkeypatch.setenv(DeployKernels.ENV, DeployConfig.KERNELS)
    server = DeployServer(DeployConfig.of([]))

    server.prepare(server.engine_args())

    assert DeployKernels.ENV not in os.environ


def test_a_worker_installs_the_kernels_the_server_named(monkeypatch, worker_cls):
    monkeypatch.setenv(DeployKernels.ENV, DeployConfig.KERNELS)
    vllm_config = object()

    worker_cls(vllm_config=vllm_config)

    # before the worker has a model: nothing to check yet
    assert RecordingKernels.worker_configs == [vllm_config]
    assert RecordingKernels.checked_models == []


def test_a_worker_checks_the_model_it_loaded_against_the_kernels(monkeypatch, worker_cls):
    monkeypatch.setenv(DeployKernels.ENV, DeployConfig.KERNELS)
    vllm_config = object()
    worker = worker_cls(vllm_config=vllm_config)

    worker.load_model(load_dummy_weights=True)

    # vLLM's own load with its options, then the check of the model it built
    assert worker.load_options == {"load_dummy_weights": True}
    assert RecordingKernels.checked_models == [(LoadingWorker.MODEL, vllm_config)]


def test_a_worker_whose_model_the_kernels_refuse_fails_its_load(monkeypatch, worker_cls):
    monkeypatch.setenv(DeployKernels.ENV, DeployConfig.REFUSING_KERNELS)
    worker = worker_cls(vllm_config=object())

    with pytest.raises(RuntimeError, match=RefusingKernels.REFUSAL):
        worker.load_model()


def test_without_kernels_a_worker_loads_as_vllm_does(monkeypatch, worker_cls):
    monkeypatch.delenv(DeployKernels.ENV, raising=False)
    worker = worker_cls(vllm_config=object())

    worker.load_model()

    assert "load_model" not in vars(worker)
    assert RecordingKernels.worker_configs == [] and RecordingKernels.checked_models == []


def test_kernels_on_vllm_s_own_model_check_nothing():
    # the contract's default, which kernels that patch vLLM's runner and not its model keep
    assert "check_model" not in DeployKernels.__abstractmethods__
    assert DeployKernels.check_model(LoadingWorker.MODEL, object()) is None


def test_server_converts_omegaconf_env_and_server_containers(monkeypatch):
    from omegaconf import OmegaConf

    config = OmegaConf.create(
        {
            "model": "checkpoint",
            "draft": None,
            "kernels": None,
            "env": {"PEAR_TEST_INT_ENV": 42, "PEAR_TEST_SKIP_ENV": None},
            "server": {
                "served_model_name": ["a", "b"],
                "default_chat_template_kwargs": {"enable_thinking": True},
            },
            "engine": {"tensor_parallel_size": 1},
        }
    )
    server = DeployServer(config)
    monkeypatch.delenv("PEAR_TEST_INT_ENV", raising=False)
    monkeypatch.delenv("PEAR_TEST_SKIP_ENV", raising=False)
    engine_args = server.engine_args()
    server.prepare(engine_args)

    assert os.environ["PEAR_TEST_INT_ENV"] == "42"
    assert "PEAR_TEST_SKIP_ENV" not in os.environ
    server_args = OmegaConf.to_container(config.server, resolve=True)
    cli = server.command_line({**engine_args, **server_args})
    assert ["--served-model-name", "a", "b"] == cli[
        cli.index("--served-model-name") : cli.index("--served-model-name") + 3
    ]
    assert cli[cli.index("--default-chat-template-kwargs") + 1] == '{"enable_thinking": true}'
