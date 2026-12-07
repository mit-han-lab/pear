import os
import shutil
import subprocess
from pathlib import Path

import hydra
import pytest
from omegaconf import OmegaConf

from repository import REPO

EXAMPLES = REPO / "examples"
RECIPE_DIR = EXAMPLES / "models" / "inkling_2_mini_pear"
SMALL_RECIPE_DIR = EXAMPLES / "models" / "inkling_2_small_pear"
EVAL_DIR = EXAMPLES / "eval" / "tinker"  # the evaluation recipes of every model on Tinker
CONFIG_DIR = str(REPO / "pear" / "configs" / "tinker")
LIBERO_CONFIGS = REPO / "pear" / "envs" / "libero" / "configs"
LIBERO_ALL = str(LIBERO_CONFIGS / "libero_all.json")
SHELLCHECK_ARGS = ["--external-sources", "--source-path=SCRIPTDIR"]  # pre-commit's (.pre-commit-config.yaml)


class Recipe:
    """A recipe script, the entry point it launches, the config that entry point composes and the variables it needs
    besides WORK_DIR and RUN."""

    def __init__(self, script: str, module: str, config_name: str, required: dict[str, str]) -> None:
        self.script, self.module, self.config_name = EXAMPLES / script, module, config_name
        self.required = required

    def __repr__(self) -> str:
        return str(self.script.relative_to(EXAMPLES))


TRAINING_MODULE, TRAINING_CONFIG = "pear.tinker.main", "training"
EVALUATION_MODULE, EVALUATION_CONFIG = "pear.tinker.evaluation", "embodied"
STAGE1 = Recipe("models/inkling_2_mini_pear/train/run_stage1.sh", TRAINING_MODULE, TRAINING_CONFIG, {})
SMALL_STAGE1 = Recipe("models/inkling_2_small_pear/train/run_stage1.sh", TRAINING_MODULE, TRAINING_CONFIG, {})
EVAL_LIBERO = Recipe("eval/tinker/eval_libero.sh", EVALUATION_MODULE, EVALUATION_CONFIG, {"EVAL_STEP": "40"})
RECIPES = [STAGE1, SMALL_STAGE1, EVAL_LIBERO]
REQUIRED_VARIABLES = [(recipe, variable) for recipe in RECIPES for variable in ("WORK_DIR", "RUN", *recipe.required)]


class RecipeLaunch:
    """What a recipe hands its driver, caught by a stand-in for the Tinker environment's python: a launch's arguments
    and environment recorded by module."""

    # -m <module> <arguments>: the arguments and the environment recorded under the module's name
    PYTHON = """#!/bin/bash
record=$RECORD_DIR/$2
env -0 > "$record.environment"
printf '%s\\n' "$@" > "$record.arguments"
"""

    def __init__(self, tmp_path: Path, recipe: Recipe) -> None:
        self.recipe = recipe
        self.work_dir = tmp_path / "work"
        self.record_dir = tmp_path / "records"
        self.record_dir.mkdir(parents=True)
        self.run_dir = tmp_path / "run"
        python = self.work_dir / "envs" / "tinker" / "bin" / "python"
        python.parent.mkdir(parents=True)
        python.write_text(self.PYTHON)
        python.chmod(0o755)

    def run(self, **variables: str | None) -> subprocess.CompletedProcess:
        """Runs the recipe with its required variables and ``variables`` (None: unset), to its end, after the records
        of an earlier run are cleared."""
        for record in self.record_dir.iterdir():
            record.unlink()
        # the shell's own PATH alone: a variable the developer's shell exports never reaches a recipe's defaults
        environment = {
            "PATH": os.environ["PATH"],
            "WORK_DIR": str(self.work_dir),
            "RUN": str(self.run_dir),
            "RECORD_DIR": str(self.record_dir),
            **self.recipe.required,
            **variables,
        }
        environment = {name: value for name, value in environment.items() if value is not None}

        return subprocess.run(["bash", str(self.recipe.script)], env=environment, capture_output=True, text=True)

    def arguments(self, **variables: str | None) -> list[str]:
        """The driver's arguments of a launch that ended well."""
        process = self.run(**variables)
        assert process.returncode == 0, process.stderr

        return self.recorded(self.recipe.module, "arguments").splitlines()

    def environment(self) -> dict[str, str]:
        """The driver's environment."""
        items = self.recorded(self.recipe.module, "environment").split("\0")[:-1]

        return dict(item.split("=", 1) for item in items)

    def config(self, arguments: list[str]):
        """The run's config as the driver's Hydra composes it from the recipe's overrides."""
        assert arguments[:2] == ["-m", self.recipe.module]
        overrides = [argument for argument in arguments[2:] if not argument.startswith("hydra.")]
        with hydra.initialize_config_dir(config_dir=CONFIG_DIR, version_base=None):
            return hydra.compose(self.recipe.config_name, overrides=overrides)

    def recorded(self, module: str, kind: str) -> str:
        return (self.record_dir / f"{module}.{kind}").read_text()


@pytest.fixture
def launch_of(tmp_path):
    """The launch of a recipe."""
    launches: list[RecipeLaunch] = []

    def launch(recipe: Recipe) -> RecipeLaunch:
        launches.append(RecipeLaunch(tmp_path / str(len(launches)), recipe))
        return launches[-1]

    return launch


@pytest.mark.parametrize("recipe", RECIPES, ids=str)
def test_a_recipe_composes_its_entry_point_s_config_with_its_defaults(launch_of, recipe):
    launch = launch_of(recipe)

    config = launch.config(launch.arguments())

    assert config.run_dir == str(launch.run_dir.resolve())
    assert Path(config.rollout.tool_config_path).is_file()
    assert all(Path(path).is_file() for path in [*config.data.train_files, *config.data.val_files])
    # a training's episodes or an evaluation's, never both
    assert bool(config.data.train_files) != bool(config.data.val_files)
    OmegaConf.to_container(config, resolve=True, throw_on_missing=True)


@pytest.mark.parametrize(("recipe", "variable"), REQUIRED_VARIABLES, ids=str)
def test_a_recipe_without_a_required_variable_launches_nothing(launch_of, recipe, variable):
    launch = launch_of(recipe)

    process = launch.run(**{variable: None})

    assert process.returncode != 0 and variable in process.stderr
    assert not list(launch.record_dir.iterdir())


def test_an_eval_takes_another_model_s_file(launch_of, tmp_path):
    model_file = tmp_path / "another_model.sh"
    model_file.write_text("MAX_CONTEXT=32768\nMODEL_ARGS=(model.name=another/model model.max_context=$MAX_CONTEXT)\n")
    launch = launch_of(EVAL_LIBERO)

    config = launch.config(launch.arguments(MODEL_FILE=str(model_file)))

    assert (config.model.name, config.model.max_context) == ("another/model", 32768)
    assert config.rollout.max_response_tokens == 32768 - 4096  # the default MAX_PROMPT off the model's context


def test_an_eval_refuses_a_training_s_state_path_as_its_checkpoint(launch_of):
    launch = launch_of(EVAL_LIBERO)

    process = launch.run(CHECKPOINT="tinker://a-run/weights/keep_step_40")  # a state_path: no sampler's weights

    assert process.returncode != 0 and "sampler_path" in process.stderr
    assert not list(launch.record_dir.iterdir())


@pytest.mark.skipif(shutil.which("shellcheck") is None, reason="shellcheck is not installed")
@pytest.mark.parametrize(
    "script",
    sorted([*RECIPE_DIR.rglob("*.sh"), *SMALL_RECIPE_DIR.rglob("*.sh"), *EVAL_DIR.glob("*.sh")]),
    ids=lambda path: str(path.relative_to(EXAMPLES)),
)
def test_a_recipe_passes_shellcheck(script):
    process = subprocess.run(["shellcheck", *SHELLCHECK_ARGS, str(script)], capture_output=True, text=True)

    assert process.returncode == 0, process.stdout


def test_stage_1_composes_the_training_config(launch_of):
    launch = launch_of(STAGE1)

    config = launch.config(launch.arguments())

    # the paid model, 128 groups of 8 over 2048 sessions and 32 sampling workers, a staleness of at most 2
    assert (config.model.name, config.model.max_context) == ("thinkingmachines/Inkling-2-Mini", 65536)
    assert config.model.checkpoint is None
    assert list(config.data.train_files) == [str(LIBERO_CONFIGS / "libero_gso_all.json")]
    assert (config.data.train_batch_size, config.rollout.n) == (128, 8)
    assert (config.rollout.max_inflight_sessions, config.rollout.sampling_clients) == (2048, 32)
    assert (config.optim.learning_rate, config.async_rollout.max_staleness) == (5e-5, 2)
    assert (config.algorithm.loss_agg_mode, config.algorithm.max_sample_age_s) == ("seq-mean-token-mean", 72000)
    assert (config.trainer.keep_every, config.trainer.keep_early_every, config.trainer.keep_early_until) == (10, 2, 10)
    assert config.data.suite_weights is None
    assert launch.environment()["PEAR_SIM_MAX_PROCESS_RSS_GB"] == "3.5"


def test_inkling_2_small_s_stage_1_composes_the_settings_its_runs_trained_with(launch_of):
    launch = launch_of(SMALL_STAGE1)

    config = launch.config(launch.arguments())

    # the paid model, 64 groups of 8 over 768 sessions and 32 sampling workers, rank 16, token-mean, 96 groups waiting
    assert (config.model.name, config.model.max_context) == ("thinkingmachines/Inkling-2-Small", 65536)
    assert (config.model.lora_rank, config.model.checkpoint) == (16, None)
    assert list(config.data.train_files) == [str(LIBERO_CONFIGS / "libero_gso_all.json")]
    assert (config.data.train_batch_size, config.rollout.n) == (64, 8)
    assert (config.rollout.max_inflight_sessions, config.rollout.sampling_clients) == (768, 32)
    assert (config.optim.learning_rate, config.async_rollout.max_staleness) == (3e-5, 2)
    assert (config.algorithm.loss_agg_mode, config.async_rollout.max_waiting_groups) == ("token-mean", 96)
    assert (config.trainer.keep_every, config.trainer.keep_early_every, config.trainer.keep_early_until) == (10, 5, 10)


def test_inkling_2_small_s_256k_id_gives_its_longer_context(launch_of):
    launch = launch_of(SMALL_STAGE1)
    model = "thinkingmachines/Inkling-2-Small:peft:262144"

    config = launch.config(launch.arguments(TINKER_MODEL=model))

    assert (config.model.name, config.model.max_context) == (model, 262144)
    assert config.rollout.max_response_tokens == 262144 - 4096


def test_the_libero_eval_takes_inkling_2_small_s_model_file(launch_of):
    launch = launch_of(EVAL_LIBERO)

    config = launch.config(launch.arguments(MODEL_FILE=str(SMALL_RECIPE_DIR / "inkling_2_small.sh")))

    assert (config.model.name, config.model.max_context) == ("thinkingmachines/Inkling-2-Small", 65536)
    assert config.rollout.max_response_tokens == 65536 - 4096


def test_a_launch_may_take_another_model_and_its_sizes(launch_of):
    launch = launch_of(STAGE1)
    model = "thinkingmachines/Inkling-2-Mini:peft:65536:free"

    config = launch.config(launch.arguments(TINKER_MODEL=model, SESSIONS="512", SAMPLING_CLIENTS="16", BATCH="32"))

    assert (config.model.name, config.rollout.max_inflight_sessions, config.rollout.sampling_clients) == (
        model,
        512,
        16,
    )
    assert config.data.train_batch_size == 32


def test_a_launch_s_suite_weights_reach_the_training(launch_of):
    launch = launch_of(STAGE1)

    config = launch.config(launch.arguments(SUITE_WEIGHTS="{libero_spatial: 0}"))

    assert OmegaConf.to_container(config.data.suite_weights) == {"libero_spatial": 0}


def test_the_episode_files_reach_the_training_each_as_many_times_as_listed(launch_of, tmp_path):
    launch = launch_of(STAGE1)
    files = [str(tmp_path / "goal.json")] * 3 + [str(tmp_path / "object.json")]

    config = launch.config(launch.arguments(EPISODES=",".join(files)))

    assert list(config.data.train_files) == files


def test_the_libero_eval_composes_the_evaluation_config(launch_of):
    launch = launch_of(EVAL_LIBERO)

    config = launch.config(launch.arguments())

    # the paid model's base weights, every LIBERO episode once over 256 sessions, the prompt's room off the context
    assert (config.model.name, config.model.max_context) == ("thinkingmachines/Inkling-2-Mini", 65536)
    assert config.model.checkpoint is None and config.trainer.eval_step == 40
    assert list(config.data.val_files) == [LIBERO_ALL]
    assert (config.rollout.n, config.rollout.max_inflight_sessions, config.rollout.sampling_clients) == (1, 256, 1)
    assert config.rollout.max_response_tokens == 65536 - 4096


@pytest.mark.parametrize("recipe", [EVAL_LIBERO], ids=str)
def test_an_eval_launch_takes_its_checkpoint_episodes_and_sizes(launch_of, tmp_path, recipe):
    launch = launch_of(recipe)
    checkpoint = "tinker://a-run/sampler_weights/keep_step_40"
    files = [str(tmp_path / "goal.json"), str(tmp_path / "object.json")]

    arguments = launch.arguments(
        CHECKPOINT=checkpoint,
        EPISODES=",".join(files),
        N="2",
        SESSIONS="64",
        SAMPLING_CLIENTS="8",
        MAX_PROMPT="8192",
    )
    config = launch.config(arguments)

    assert (config.model.checkpoint, list(config.data.val_files)) == (checkpoint, files)
    assert (config.rollout.n, config.rollout.max_inflight_sessions, config.rollout.sampling_clients) == (2, 64, 8)
    assert config.rollout.max_response_tokens == 65536 - 8192
