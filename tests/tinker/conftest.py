import pytest
from omegaconf import DictConfig, OmegaConf
from tinker_cookbook import renderers
from tinker_cookbook.tokenizer_utils import get_tokenizer

from pear.envs.conversation import EnvironmentConversation
from pear.monitor.progress_tracker import ProgressTracker
from tinker_rigs import MODEL, ScriptedEnvClient, ToyEnv


@pytest.fixture(scope="session")
def renderer() -> renderers.Renderer:
    """The cookbook's renderer of a model whose prompts extend each other, from the tokenizer its package carries."""
    return renderers.get_renderer("tml_v0", get_tokenizer(MODEL))


@pytest.fixture
def config() -> DictConfig:
    """What a rollout reads of a run's config, an episode's budget far past the tests' answers."""
    return OmegaConf.create(
        {
            "model": {"render_kwargs": {"effort": 0.5}, "max_context": 100_000},
            "rollout": {
                "n": 4,
                "max_response_tokens": 50_000,
                "max_inflight_sessions": 64,
                "sampling": {"temperature": 1.0, "top_p": 1.0, "top_k": -1},
            },
        }
    )


@pytest.fixture
def conversation(tmp_path, monkeypatch) -> EnvironmentConversation:
    """ToyEnv's conversation on its scripted client, the run's logs under the test's directory."""
    monkeypatch.setenv("PEAR_LOG_DIR", str(tmp_path))
    for name, value in ScriptedEnvClient.DEFAULTS.items():  # a test's script ends with the test
        monkeypatch.setattr(ScriptedEnvClient, name, value)

    return EnvironmentConversation(
        {"env_class": f"{ToyEnv.__module__}.{ToyEnv.__qualname__}", "log_dir": str(tmp_path)}
    )


@pytest.fixture(autouse=True)
def trajectory_records(monkeypatch) -> list[dict]:
    """The records the trajectories report at their ends, which no Ray actor takes here."""
    records: list[dict] = []
    monkeypatch.setattr(ProgressTracker, "report_trajectory", staticmethod(records.append))

    return records
