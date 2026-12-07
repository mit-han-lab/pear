import json

import hydra
import pytest
from omegaconf import DictConfig, OmegaConf
from omegaconf.errors import MissingMandatoryValue

from pear.tinker.async_trainer import AsyncTrainer
from repository import REPO

CONFIG_DIR = str(REPO / "pear" / "configs" / "tinker")
# what a recipe gives every run: its directory, its model, its families and its sizes
RUN_VALUES = [
    "run_dir=/runs/a_run",
    "model.name=a/model",
    "model.max_context=65536",
    "rollout.tool_config_path=/a/tool_config.yaml",
    "rollout.max_response_tokens=60000",
    "rollout.max_inflight_sessions=256",
]


class ShippedConfig:
    """An entry point's config as Hydra composes it from pear/configs with a recipe's overrides."""

    @staticmethod
    def compose(name: str, overrides: list[str]) -> DictConfig:
        with hydra.initialize_config_dir(config_dir=CONFIG_DIR, version_base=None):
            return hydra.compose(name, overrides=overrides)


def test_a_training_is_grpo_with_the_group_filter_on_the_full_policy():
    config = ShippedConfig.compose("training", [*RUN_VALUES, "optim.learning_rate=1e-5"])

    assert (config.rollout.n, config.data.train_batch_size, config.algorithm.filter_groups) == (8, 128, True)
    # the sampler's distribution is the one the update's log-probs are of
    assert OmegaConf.to_container(config.rollout.sampling) == {"temperature": 1.0, "top_p": 1.0, "top_k": -1}
    # every value the run reads is set: nothing of it is left for a recipe to give
    OmegaConf.to_container(config, resolve=True, throw_on_missing=True)


def test_a_training_s_learning_rate_is_the_recipe_s_to_give():
    config = ShippedConfig.compose("training", RUN_VALUES)

    with pytest.raises(MissingMandatoryValue, match="optim.learning_rate"):
        OmegaConf.to_container(config, resolve=True, throw_on_missing=True)


def test_a_training_s_config_builds_its_trainer(tmp_path):
    episode_file = tmp_path / "episodes.json"
    episode_file.write_text(json.dumps({"env_class": "a.Env", "data_source": "task", "env": {"task": ["push"]}}))
    overrides = [*RUN_VALUES, "optim.learning_rate=1e-5", f"data.train_files=[{episode_file}]"]

    trainer = AsyncTrainer(ShippedConfig.compose("training", overrides))

    assert trainer.schedule.take(1) == [("a.Env", {"task": "push"}, "push")]
    assert str(trainer.checkpoint_dir) == "/runs/a_run/ckpt"
    # as many groups sample at once as the sessions take
    assert trainer.slot_n == trainer.config.rollout.max_inflight_sessions // trainer.config.rollout.n


def test_a_training_s_defaults_are_the_production_run_s():
    config = ShippedConfig.compose("training", [*RUN_VALUES, "optim.learning_rate=1e-5"])

    assert (config.algorithm.loss_agg_mode, config.algorithm.max_sample_age_s) == ("seq-mean-token-mean", 72000)
    assert (config.async_rollout.max_staleness, config.async_rollout.max_waiting_groups) == (2, None)
    # sampler weights kept a day; no update for two days ends the run
    assert (config.rollout.sampler_weights_ttl_seconds, config.trainer.max_update_interval_s) == (86400, 172800)
    assert (config.trainer.keep_every, config.trainer.keep_early_every, config.trainer.keep_early_until) == (10, 2, 10)


def test_an_evaluation_plays_each_episode_once_at_its_own_sampling():
    config = ShippedConfig.compose("embodied", [*RUN_VALUES, "trainer.eval_step=40"])

    assert config.rollout.n == 1
    assert OmegaConf.to_container(config.rollout.sampling) == {"temperature": 1.0, "top_p": 0.95, "top_k": -1}
    OmegaConf.to_container(config, resolve=True, throw_on_missing=True)


class TestSuiteWeightsConfig:
    """data.suite_weights, a Hydra override by data source, reaches the trainer's schedule; without it, it is null and
    every data source is drawn."""

    POOL = str(REPO / "pear" / "envs" / "libero" / "configs" / "libero_gso_all.json")
    DRAW_N = 1000  # two thirds of a pass of the unweighted pool, a whole pass of the weighted one

    def test_without_it_it_is_null_and_every_suite_is_drawn(self):
        overrides = [*RUN_VALUES, "optim.learning_rate=1e-5", f"data.train_files=[{self.POOL}]"]

        config = ShippedConfig.compose("training", overrides)

        assert config.data.suite_weights is None
        suites = {episode.env_args["suite"] for episode in AsyncTrainer(config).schedule.take(self.DRAW_N)}
        assert suites == {"libero_goal", "libero_object", "libero_spatial"}

    def test_with_it_the_trainer_draws_no_episode_of_a_suite_of_weight_0(self):
        overrides = [
            *RUN_VALUES,
            "optim.learning_rate=1e-5",
            f"data.train_files=[{self.POOL}]",
            "data.suite_weights={libero_spatial: 0}",
        ]

        config = ShippedConfig.compose("training", overrides)

        assert OmegaConf.to_container(config.data.suite_weights) == {"libero_spatial": 0}
        suites = {episode.env_args["suite"] for episode in AsyncTrainer(config).schedule.take(self.DRAW_N)}
        assert suites == {"libero_goal", "libero_object"}
