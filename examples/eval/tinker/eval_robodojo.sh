#!/usr/bin/env bash
# Evaluates a model on Tinker (pear/tinker/evaluation.py; MODEL_FILE, Inkling 2 Mini by default) on RoboDojo's
# general_pickup and align_blocks (pickup_align_all, 328 episodes): every episode once on the model's weights, each
# finished trajectory recorded, the progress panel beside it (RUN/progress.log). Records and a summary land in
# RUN/val_dumps/eval_<EVAL_STEP>{.jsonl,_summary.json}, the driver's log in RUN/train.log. Run it on the Ray head of a
# cluster of CPU machines started with scripts/start_ray_node.sh cpu and RoboDojo's GPU machines started as robodojo,
# with the service's credentials (tinker auth login, or TINKER_API_KEY). Extra arguments are Hydra overrides:
#   WORK_DIR=<work dir> GPU=<gb300 | h100> SIM_NNODES=<RoboDojo machines> \
#     EVAL_STEP=<an integer, the checkpoint's step> RUN=<run dir> \
#     bash examples/eval/tinker/eval_robodojo.sh
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/../../.." && pwd -P)
cd "$ROOT"

# ---- user-adjustable ----
WORK_DIR=${WORK_DIR:?the directory scripts/install.sh built}
RUN=${RUN:?the run directory}
EVAL_STEP=${EVAL_STEP:?an integer: the step of the evaluated checkpoint}
GPU=${GPU:?gb300 | h100: the GPUs of the RoboDojo machines}
SIM_NNODES=${SIM_NNODES:?the RoboDojo simulator machines}
# the Apps of a RoboDojo server, an episode each; unset: the tool config's own number, an H100's (a GB300 holds 24)
ROBODOJO_APPS_PER_GPU=${ROBODOJO_APPS_PER_GPU:-}
# what a recipe knows of the model: its file of examples/models
MODEL_FILE=${MODEL_FILE:-$ROOT/examples/models/inkling_2_mini_pear/inkling_2_mini.sh}
TINKER_ENV=${TINKER_ENV:-$WORK_DIR/envs/tinker}
# the weights to evaluate: a Tinker path of the weights a training kept for sampling (RUN/ckpt/kept.jsonl); empty:
# the base model's
CHECKPOINT=${CHECKPOINT:-}
# the episodes: files of pear/envs/robodojo/configs or your own, comma-separated
EPISODES=${EPISODES:-$ROOT/pear/envs/robodojo/configs/pickup_align_all.json}
# trajectories per episode
N=${N:-1}
# the trajectories that run at once: each holds a session of the service
SESSIONS=${SESSIONS:-256}
# the sampling worker processes, all in the evaluation's session (rollout.sampling_clients): each has its own SDK
# upload window; 1: the evaluation's process samples
SAMPLING_CLIENTS=${SAMPLING_CLIENTS:-1}
# the room of an episode's initial prompt in the model's longest sequence; the rest is its response tokens
MAX_PROMPT=${MAX_PROMPT:-4096}
# ---- end user-adjustable ----

# the model on Tinker: its arguments and its longest sequence
# shellcheck source=../../models/inkling_2_mini_pear/inkling_2_mini.sh
source "$MODEL_FILE"

# what the Ray workers read
ENV_VAR=+ray_init.runtime_env.env_vars

# ---- environment family ----
# RoboDojo: the run's servers, a GPU of a simulator machine each, whose Apps, an episode each, cap the sessions in
# flight; the driver resolves the tool config, so its own environment holds them
TOOL_CONFIG=$ROOT/pear/envs/robodojo/configs/tool_config.yaml
# shellcheck source=../../../scripts/gpus_per_node.sh
source "$ROOT/scripts/gpus_per_node.sh"
export ROBODOJO_SERVER_N=$((SIM_NNODES * GPUS_PER_NODE))
if [ -n "$ROBODOJO_APPS_PER_GPU" ]; then
  export ROBODOJO_APPS_PER_GPU
fi
FAMILY_ARGS=()

# ---- derived ----
MAX_RESPONSE=${MAX_RESPONSE:-$((MAX_CONTEXT - MAX_PROMPT))}
# the run directory, resolved: every machine's workers write there
RUN_DIR=$(readlink -m "$RUN")
PEAR_LOG_DIR=$RUN_DIR/sim
START_TIME=$(date -u +%Y%m%dT%H%M%SZ)

# ---- parameter arrays ----
RUN_ARGS=(
  run_dir="$RUN_DIR"
  trainer.eval_step="$EVAL_STEP"
  "data.val_files=[$EPISODES]"
  rollout.n="$N"
  rollout.max_response_tokens="$MAX_RESPONSE"
  rollout.max_inflight_sessions="$SESSIONS"
  rollout.sampling_clients="$SAMPLING_CLIENTS"
  rollout.tool_config_path="$TOOL_CONFIG"
  # Hydra's record of a launch (composed config, overrides) goes to the run, not to the working directory
  hydra.run.dir="$RUN/hydra/$START_TIME"
)
if [ -n "$CHECKPOINT" ]; then
  # weights saved for sampling: a training's state_path (.../weights/...) is no sampler's
  case "$CHECKPOINT" in
    */sampler_weights/*) ;;
    *)
      echo "CHECKPOINT is a sampler_path of RUN/ckpt/kept.jsonl (.../sampler_weights/...): got $CHECKPOINT" >&2
      exit 1
      ;;
  esac
  RUN_ARGS+=(model.checkpoint="$CHECKPOINT")
fi

RAY_ARGS=(
  # this tree's pear; pear/utils/sitecustomize presizes each process's descriptor table
  "$ENV_VAR.PYTHONPATH='$ROOT/pear/utils/sitecustomize:$ROOT'"
  "${FAMILY_ARGS[@]+"${FAMILY_ARGS[@]}"}"
)

# ---- launch ----
mkdir -p "$RUN"
export RAY_ADDRESS=${RAY_ADDRESS:-auto}
export PEAR_LOG_DIR
export PYTHONPATH=$ROOT/pear/utils/sitecustomize:$ROOT${PYTHONPATH:+:$PYTHONPATH}
# next to the driver, the progress panel's non-interactive mode: a line per refresh into RUN/progress.log, the numbers
# in RUN/progress.json
"$TINKER_ENV/bin/python" -m pear.monitor.progress_panel \
  --target "$N" \
  --group "$N" \
  --run "$RUN" \
  --json \
  >> "$RUN/progress.log" 2>&1 &
PROGRESS_PID=$!
# it may have ended already
trap 'kill "$PROGRESS_PID" 2> /dev/null || true' EXIT
# appended: a run that is started again keeps one log; the log outlives a SIGTERM (a preemption) until the run's own
# quick end closes it
"$TINKER_ENV/bin/python" -m pear.tinker.evaluation \
  "${MODEL_ARGS[@]}" \
  "${RUN_ARGS[@]}" \
  "${RAY_ARGS[@]}" \
  "$@" 2>&1 | (trap '' TERM && exec tee -a "$RUN/train.log")
