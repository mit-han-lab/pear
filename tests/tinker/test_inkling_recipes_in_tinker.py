import os
import shutil
import signal
import subprocess
import time
from pathlib import Path

import hydra
import pytest
from omegaconf import OmegaConf

from pear.envs.conversation import EnvironmentConversation
from repository import REPO

EXAMPLES = REPO / "examples"
RECIPE_DIR = EXAMPLES / "models" / "inkling_2_mini_pear"
SMALL_RECIPE_DIR = EXAMPLES / "models" / "inkling_2_small_pear"
EVAL_DIR = EXAMPLES / "eval" / "tinker"  # the evaluation recipes of every model on Tinker
CONFIG_DIR = str(REPO / "pear" / "configs" / "tinker")
LIBERO_CONFIGS = REPO / "pear" / "envs" / "libero" / "configs"
LIBERO_ALL = str(LIBERO_CONFIGS / "libero_all.json")
PICKUP_ALIGN_ALL = str(REPO / "pear" / "envs" / "robodojo" / "configs" / "pickup_align_all.json")
SIM_NNODES = "2"  # the simulator machines a recipe of a family on GPU machines is given
SIM_GPU = {"GPU": "h100", "SIM_NNODES": SIM_NNODES}  # H100 machines: 8 GPUs, a server each
STATE_PATH = "tinker://a-run/weights/keep_step_40"  # a checkpoint a stage starts from
SHELLCHECK_ARGS = ["--external-sources", "--source-path=SCRIPTDIR"]  # pre-commit's (.pre-commit-config.yaml)
FAILED_DRIVER_STATUS = 3  # a driver stand-in's failing exit status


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
STAGE2 = Recipe(
    "models/inkling_2_mini_pear/train/run_stage2.sh", TRAINING_MODULE, TRAINING_CONFIG, {"CHECKPOINT": STATE_PATH}
)
STAGE3 = Recipe(
    "models/inkling_2_mini_pear/train/run_stage3.sh",
    TRAINING_MODULE,
    TRAINING_CONFIG,
    {"CHECKPOINT": STATE_PATH, **SIM_GPU},
)
LENGTH_PENALTY = Recipe(
    "models/inkling_2_mini_pear/train/run_length_penalty.sh",
    TRAINING_MODULE,
    TRAINING_CONFIG,
    {"CHECKPOINT": STATE_PATH, **SIM_GPU},
)
SMALL_STAGE2 = Recipe(
    "models/inkling_2_small_pear/train/run_stage2.sh", TRAINING_MODULE, TRAINING_CONFIG, {"CHECKPOINT": STATE_PATH}
)
SMALL_STAGE3 = Recipe(
    "models/inkling_2_small_pear/train/run_stage3.sh",
    TRAINING_MODULE,
    TRAINING_CONFIG,
    {"CHECKPOINT": STATE_PATH, **SIM_GPU},
)
SMALL_LENGTH_PENALTY = Recipe(
    "models/inkling_2_small_pear/train/run_length_penalty.sh",
    TRAINING_MODULE,
    TRAINING_CONFIG,
    {"CHECKPOINT": STATE_PATH, **SIM_GPU},
)
EVAL_LIBERO = Recipe("eval/tinker/eval_libero.sh", EVALUATION_MODULE, EVALUATION_CONFIG, {"EVAL_STEP": "40"})
EVAL_LIBERO_PLUS = Recipe("eval/tinker/eval_libero_plus.sh", EVALUATION_MODULE, EVALUATION_CONFIG, {"EVAL_STEP": "40"})
EVAL_LIBERO_PRO = Recipe("eval/tinker/eval_libero_pro.sh", EVALUATION_MODULE, EVALUATION_CONFIG, {"EVAL_STEP": "40"})
EVAL_ROBODOJO = Recipe(
    "eval/tinker/eval_robodojo.sh", EVALUATION_MODULE, EVALUATION_CONFIG, {"EVAL_STEP": "40", **SIM_GPU}
)
EVAL_ROBOLAB = Recipe(
    "eval/tinker/eval_robolab.sh", EVALUATION_MODULE, EVALUATION_CONFIG, {"EVAL_STEP": "40", **SIM_GPU}
)
TRAININGS = [STAGE1, STAGE2, STAGE3, LENGTH_PENALTY, SMALL_STAGE1, SMALL_STAGE2, SMALL_STAGE3, SMALL_LENGTH_PENALTY]
MINI_256K, SMALL_256K = "thinkingmachines/Inkling-2-Mini:peft:262144", "thinkingmachines/Inkling-2-Small:peft:262144"
EVALUATIONS = [EVAL_LIBERO, EVAL_LIBERO_PLUS, EVAL_LIBERO_PRO, EVAL_ROBODOJO, EVAL_ROBOLAB]
RECIPES = TRAININGS + EVALUATIONS
REQUIRED_VARIABLES = [(recipe, variable) for recipe in RECIPES for variable in ("WORK_DIR", "RUN", *recipe.required)]


class RecipeLaunch:
    """What a recipe hands its driver and its progress panel, caught by a stand-in for the Tinker environment's python:
    a launch's arguments and environment recorded by module, the panel left running as a real one is, until the
    recipe ends it."""

    PANEL_MODULE = "pear.monitor.progress_panel"
    PANEL_WAIT_S = 120  # for the panel to have started when the driver's stand-in starts: a bound, not a delay
    PANEL_END_S = 60  # for the panel to be gone once the recipe has ended: a bound, not a delay
    POLL_S = 0.05  # between two looks
    # -m <module> <arguments>: the arguments and the environment recorded under the module's name; the panel stays up
    # (its own pid recorded whole, by a rename) until it is killed, the driver waits for it and ends with
    # DRIVER_EXIT_CODE
    PYTHON = """#!/bin/bash
record=$RECORD_DIR/$2
env -0 > "$record.environment"
printf '%s\\n' "$@" > "$record.arguments"
if [ "$2" = "$PANEL_MODULE" ]; then
  echo $$ > "$RECORD_DIR/panel.partial"
  mv "$RECORD_DIR/panel.partial" "$RECORD_DIR/panel.pid"
  exec sleep 600
fi
until [ -e "$RECORD_DIR/panel.pid" ]; do
  if [ "$SECONDS" -ge "$PANEL_WAIT_S" ]; then
    echo "the recipe started no progress panel" >&2
    exit 1
  fi
  sleep "$POLL_S"
done
exit "${DRIVER_EXIT_CODE:-0}"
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
            "PANEL_MODULE": self.PANEL_MODULE,
            "PANEL_WAIT_S": str(self.PANEL_WAIT_S),
            "POLL_S": str(self.POLL_S),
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

    def panel_arguments(self) -> list[str]:
        return self.recorded(self.PANEL_MODULE, "arguments").splitlines()

    def config(self, arguments: list[str]):
        """The run's config as the driver's Hydra composes it from the recipe's overrides."""
        assert arguments[:2] == ["-m", self.recipe.module]
        overrides = [argument for argument in arguments[2:] if not argument.startswith("hydra.")]
        with hydra.initialize_config_dir(config_dir=CONFIG_DIR, version_base=None):
            return hydra.compose(self.recipe.config_name, overrides=overrides)

    def panel_pid(self) -> int | None:
        pid_file = self.record_dir / "panel.pid"
        return int(pid_file.read_text()) if pid_file.exists() else None

    def is_panel_running(self) -> bool:
        """Whether the panel's process is still there, past the time a killed one takes to go (a zombie is gone)."""
        pid, deadline = self.panel_pid(), time.monotonic() + self.PANEL_END_S
        while pid is not None and time.monotonic() < deadline:
            try:
                state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
            except FileNotFoundError:
                return False
            if state == "Z":
                return False
            time.sleep(self.POLL_S)

        return pid is not None

    def recorded(self, module: str, kind: str) -> str:
        return (self.record_dir / f"{module}.{kind}").read_text()


@pytest.fixture
def launch_of(tmp_path):
    """The launch of a recipe; a panel a failed test left running is ended with it."""
    launches: list[RecipeLaunch] = []

    def launch(recipe: Recipe) -> RecipeLaunch:
        launches.append(RecipeLaunch(tmp_path / str(len(launches)), recipe))
        return launches[-1]

    yield launch

    for recipe_launch in launches:
        if (pid := recipe_launch.panel_pid()) is not None:
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass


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


@pytest.mark.parametrize("recipe", RECIPES, ids=str)
def test_the_progress_panel_runs_beside_the_driver_and_ends_with_the_recipe(launch_of, recipe):
    launch = launch_of(recipe)

    launch.arguments()

    group_n = 8 if recipe in TRAININGS else 1  # a training's groups of N, an evaluation's single trajectories
    batch = 64 if recipe.script.is_relative_to(SMALL_RECIPE_DIR) else 128  # Inkling 2 Small's BATCH, Mini's
    target_n = batch * group_n if recipe in TRAININGS else group_n
    assert launch.panel_arguments() == [
        "-m",
        launch.PANEL_MODULE,
        "--target",
        str(target_n),
        "--group",
        str(group_n),
        "--run",
        str(launch.run_dir),
        "--json",
    ]
    assert not launch.is_panel_running()


@pytest.mark.parametrize("recipe", [STAGE1, EVAL_LIBERO], ids=str)
def test_the_progress_panel_ends_with_a_driver_that_fails(launch_of, recipe):
    launch = launch_of(recipe)

    process = launch.run(DRIVER_EXIT_CODE=str(FAILED_DRIVER_STATUS))

    assert process.returncode == FAILED_DRIVER_STATUS  # passed on through the log's pipe
    assert launch.panel_pid() is not None and not launch.is_panel_running()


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


@pytest.mark.parametrize(
    "recipe", [STAGE2, STAGE3, LENGTH_PENALTY, SMALL_STAGE2, SMALL_STAGE3, SMALL_LENGTH_PENALTY], ids=str
)
def test_a_later_stage_refuses_a_sampler_path_as_its_checkpoint(launch_of, recipe):
    launch = launch_of(recipe)

    process = launch.run(CHECKPOINT="tinker://a-run/sampler_weights/keep_step_40")  # no training state

    assert process.returncode != 0 and "state_path" in process.stderr
    assert not list(launch.record_dir.iterdir())


@pytest.mark.parametrize(
    "recipe", [STAGE3, LENGTH_PENALTY, SMALL_STAGE3, SMALL_LENGTH_PENALTY, EVAL_ROBODOJO, EVAL_ROBOLAB], ids=str
)
def test_a_recipe_on_simulator_gpus_refuses_an_unknown_gpu(launch_of, recipe):
    launch = launch_of(recipe)

    process = launch.run(GPU="a100")

    assert process.returncode != 0 and "unknown GPU a100" in process.stderr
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
    assert (config.algorithm.adv_estimator, config.algorithm.length_penalty_coeff) == ("grpo", None)
    assert (config.trainer.keep_every, config.trainer.keep_early_every, config.trainer.keep_early_until) == (10, 2, 10)
    assert list(config.trainer.logger) == ["console", "file"]
    assert config.data.suite_weights is None
    assert launch.environment()["PEAR_SIM_MAX_PROCESS_RSS_GB"] == "3.5"
    assert launch.environment()["WANDB_DIR"] == str(launch.run_dir)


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
    assert launch.panel_arguments()[3] == str(32 * 8)  # the panel's target: the batch's trajectories


@pytest.mark.parametrize("recipe", TRAININGS, ids=str)
def test_a_training_s_metrics_may_go_to_more_loggers(launch_of, recipe):
    launch = launch_of(recipe)

    config = launch.config(launch.arguments(LOGGER="[console,file,wandb]"))

    assert list(config.trainer.logger) == ["console", "file", "wandb"]


def test_a_launch_s_suite_weights_reach_the_training(launch_of):
    launch = launch_of(STAGE1)

    config = launch.config(launch.arguments(SUITE_WEIGHTS="{libero_spatial: 0}"))

    assert OmegaConf.to_container(config.data.suite_weights) == {"libero_spatial": 0}


def test_the_episode_files_reach_the_training_each_as_many_times_as_listed(launch_of, tmp_path):
    launch = launch_of(STAGE1)
    files = [str(tmp_path / "goal.json")] * 3 + [str(tmp_path / "object.json")]

    config = launch.config(launch.arguments(EPISODES=",".join(files)))

    assert list(config.data.train_files) == files


@pytest.mark.parametrize(
    ("recipe", "model"),
    [*((recipe, MINI_256K) for recipe in (STAGE2, STAGE3, LENGTH_PENALTY))]
    + [*((recipe, SMALL_256K) for recipe in (SMALL_STAGE2, SMALL_STAGE3, SMALL_LENGTH_PENALTY))],
    ids=str,
)
def test_a_later_stage_starts_from_its_checkpoint_on_the_256k_model(launch_of, recipe, model):
    launch = launch_of(recipe)

    config = launch.config(launch.arguments())

    assert config.model.checkpoint == STATE_PATH
    assert (config.model.name, config.model.max_context) == (model, 262144)
    assert config.rollout.max_response_tokens == 262144 - 4096


@pytest.mark.parametrize("recipe", [STAGE2, SMALL_STAGE2], ids=str)
def test_stage_2_trains_on_libero_s_four_suites(launch_of, recipe):
    launch = launch_of(recipe)

    config = launch.config(launch.arguments())

    assert list(config.data.train_files) == [LIBERO_ALL]
    assert config.rollout.tool_config_path == str(LIBERO_CONFIGS / "tool_config.yaml")


@pytest.mark.parametrize(
    ("recipe", "recipe_dir"),
    [
        (STAGE3, RECIPE_DIR),
        (LENGTH_PENALTY, RECIPE_DIR),
        (SMALL_STAGE3, SMALL_RECIPE_DIR),
        (SMALL_LENGTH_PENALTY, SMALL_RECIPE_DIR),
    ],
    ids=str,
)
def test_stage_3_mixes_libero_with_robodojo_on_its_servers(launch_of, recipe, recipe_dir, monkeypatch):
    launch = launch_of(recipe)

    config = launch.config(launch.arguments())

    assert list(config.data.train_files) == [LIBERO_ALL] + [PICKUP_ALIGN_ALL] * 6
    assert config.rollout.tool_config_path == str(recipe_dir / "train" / "libero_robodojo_tool_config.yaml")
    # the driver resolves the tool config in its own environment: 8 GPUs of each of the 2 machines a server each
    for name, value in launch.environment().items():
        monkeypatch.setenv(name, value)
    libero, robodojo = EnvironmentConversation.configs(config.rollout.tool_config_path)
    # the variables' values are text, which the env classes read as numbers
    assert libero["env_class"] == "pear.envs.libero.env.LiberoEnv" and float(libero["max_process_rss_gb"]) == 3.5
    sizes = (robodojo["server_n"], robodojo["apps_per_gpu"], robodojo["response_budget"])
    assert tuple(map(int, sizes)) == (16, 8, 160000)


def test_stage_3_takes_the_size_of_its_robodojo_machines(launch_of):
    launch = launch_of(STAGE3)

    launch.arguments(GPU="gb300", ROBODOJO_APPS_PER_GPU="24", ROBODOJO_RESPONSE_BUDGET="100000")

    environment = launch.environment()
    assert (environment["ROBODOJO_SERVER_N"], environment["ROBODOJO_APPS_PER_GPU"]) == ("8", "24")
    assert environment["ROBODOJO_RESPONSE_BUDGET"] == "100000"


def test_only_the_length_penalty_recipe_shapes_the_rewards_by_length(launch_of):
    stage3, length_penalty = launch_of(STAGE3), launch_of(LENGTH_PENALTY)

    stage3_config = stage3.config(stage3.arguments())
    config = length_penalty.config(length_penalty.arguments())
    coefficient_config = length_penalty.config(length_penalty.arguments(LENGTH_PENALTY_COEFF="1.0"))

    assert stage3_config.algorithm.adv_estimator == "grpo"
    assert (config.algorithm.adv_estimator, config.algorithm.length_penalty_coeff) == ("grpo_length_penalty", 0.5)
    assert coefficient_config.algorithm.length_penalty_coeff == 1.0


def test_the_libero_eval_composes_the_evaluation_config(launch_of):
    launch = launch_of(EVAL_LIBERO)

    config = launch.config(launch.arguments())

    # the paid model's base weights, every LIBERO episode once over 256 sessions, the prompt's room off the context
    assert (config.model.name, config.model.max_context) == ("thinkingmachines/Inkling-2-Mini", 65536)
    assert config.model.checkpoint is None and config.trainer.eval_step == 40
    assert list(config.data.val_files) == [LIBERO_ALL]
    assert (config.rollout.n, config.rollout.max_inflight_sessions, config.rollout.sampling_clients) == (1, 256, 1)
    assert config.rollout.max_response_tokens == 65536 - 4096


@pytest.mark.parametrize("recipe", EVALUATIONS, ids=str)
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


@pytest.mark.parametrize(
    ("recipe", "family", "episodes"),
    [(EVAL_LIBERO_PLUS, "libero_plus", "all.json"), (EVAL_LIBERO_PRO, "libero_pro", "all.json")],
    ids=str,
)
def test_a_libero_variant_s_eval_runs_its_own_simulator_environment(launch_of, recipe, family, episodes):
    launch = launch_of(recipe)

    config = launch.config(launch.arguments())

    configs = REPO / "pear" / "envs" / family / "configs"
    assert list(config.data.val_files) == [str(configs / episodes)]
    assert config.rollout.tool_config_path == str(configs / "tool_config.yaml")
    env_vars = config.ray_init.runtime_env.env_vars
    assert env_vars.LIBERO_PYTHON == str(launch.work_dir / "envs" / family / "bin" / "python")
    assert env_vars.LIBERO_CONFIG_PATH == str(launch.work_dir / "envs" / family / "etc" / "libero")
    assert ("MAGICK_HOME" in env_vars) == (family == "libero_plus")  # LIBERO-plus's sensor noise runs ImageMagick


@pytest.mark.parametrize(
    ("recipe", "family", "episodes", "apps_per_gpu"),
    [(EVAL_ROBODOJO, "robodojo", "pickup_align_all.json", 8), (EVAL_ROBOLAB, "robolab", "benchmark.json", 10)],
    ids=str,
)
def test_a_gpu_simulator_s_eval_counts_its_servers(launch_of, monkeypatch, recipe, family, episodes, apps_per_gpu):
    launch = launch_of(recipe)

    config = launch.config(launch.arguments())

    configs = REPO / "pear" / "envs" / family / "configs"
    assert list(config.data.val_files) == [str(configs / episodes)]
    for name, value in launch.environment().items():
        monkeypatch.setenv(name, value)
    [tool_config] = EnvironmentConversation.configs(config.rollout.tool_config_path)
    assert (int(tool_config["server_n"]), int(tool_config["apps_per_gpu"])) == (16, apps_per_gpu)


@pytest.mark.parametrize(("recipe", "variable"), [(EVAL_ROBODOJO, "ROBODOJO"), (EVAL_ROBOLAB, "ROBOLAB")], ids=str)
def test_a_gpu_simulator_s_eval_takes_the_size_of_its_machines(launch_of, recipe, variable):
    launch = launch_of(recipe)

    launch.arguments(GPU="gb300", **{f"{variable}_APPS_PER_GPU": "24"})

    environment = launch.environment()
    assert (environment[f"{variable}_SERVER_N"], environment[f"{variable}_APPS_PER_GPU"]) == ("8", "24")
