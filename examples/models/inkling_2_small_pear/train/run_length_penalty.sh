#!/usr/bin/env bash
# Stage 3 of Inkling 2 Small's training on Tinker continued under a length penalty, from a checkpoint of stage 3
# (CHECKPOINT): of two successes of a group the shorter one is reinforced more (LENGTH_PENALTY_COEFF below), which
# shortens the model's thinking. GRPO on LIBERO's four suites (libero_all, 2000 episodes) and RoboDojo's pickup_align
# (328 episodes) as one dataset on the model's 256K Tinker ID (RoboDojo's episodes stop at 160K tokens) with Tinker's
# stable_reinforce, BATCH groups x N per update, fully asynchronous: sampling never waits for an update. Tinker serves
# and trains the model; this driver runs the rollout and LIBERO's simulators on a Ray cluster of CPU machines started
# with scripts/start_ray_node.sh cpu, RoboDojo's on GPU machines of their own started as robodojo, the progress panel
# beside it (RUN/progress.log). Run it on the Ray head, with the service's credentials (tinker auth login, or
# TINKER_API_KEY). Extra arguments are Hydra overrides; a new RUN starts from CHECKPOINT, an existing one resumes from
# RUN/ckpt:
#   WORK_DIR=<work dir> GPU=<gb300 | h100> SIM_NNODES=<RoboDojo machines> \
#     CHECKPOINT=<a state_path of stage 3's RUN/ckpt/kept.jsonl> \
#     RUN=<run dir> bash examples/models/inkling_2_small_pear/train/run_length_penalty.sh
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/../../../.." && pwd -P)
cd "$ROOT"

# ---- user-adjustable ----
WORK_DIR=${WORK_DIR:?the directory scripts/install.sh built}
RUN=${RUN:?the run directory}
SIM_NNODES=${SIM_NNODES:?the RoboDojo simulator machines}
GPU=${GPU:?gb300 | h100: the GPUs of the RoboDojo machines}
# the Apps of a RoboDojo server, an episode each; unset: the tool config's own number, an H100's (a GB300 holds 24)
ROBODOJO_APPS_PER_GPU=${ROBODOJO_APPS_PER_GPU:-}
# pickup_align's episodes stop at 160K tokens, LIBERO's at MAX_RESPONSE
export ROBODOJO_RESPONSE_BUDGET=${ROBODOJO_RESPONSE_BUDGET:-160000}
# the weights a new run starts from: a Tinker path of a checkpoint stage 3 kept, a state_path of its RUN/ckpt/kept.jsonl
CHECKPOINT=${CHECKPOINT:?a state_path of RUN/ckpt/kept.jsonl of stage 3}
# the model's Tinker ID: its 256K one, episodes of up to 256K tokens
TINKER_MODEL=${TINKER_MODEL:-thinkingmachines/Inkling-2-Small:peft:262144}
TINKER_ENV=${TINKER_ENV:-$WORK_DIR/envs/tinker}
# by data source (an episode's value of the argument its file's data_source key names: the suite in LIBERO's files),
# how many times an episode counts in the draw, as {libero_spatial: 0}; empty: every episode once
SUITE_WEIGHTS=${SUITE_WEIGHTS:-}
# an upper bound: a run ends when you stop it
STEPS=${STEPS:-1000}
# BATCH groups with signal x N trajectories per update
BATCH=${BATCH:-64}
N=${N:-8}
# the trajectories that run at once: each holds a session of the service (96 groups of 8)
SESSIONS=${SESSIONS:-768}
# the room of an episode's initial prompt in the model's longest sequence; the rest is its response tokens
MAX_PROMPT=${MAX_PROMPT:-4096}
# the adapter's learning rate and rank
LEARNING_RATE=${LEARNING_RATE:-3e-5}
LORA_RANK=${LORA_RANK:-16}
# checkpoints that stay, with the weights an evaluation samples from: every KEEP_EARLY_EVERY steps up to
# KEEP_EARLY_UNTIL, every KEEP_EVERY after; 0: none
KEEP_EVERY=${KEEP_EVERY:-10}
KEEP_EARLY_EVERY=${KEEP_EARLY_EVERY:-5}
KEEP_EARLY_UNTIL=${KEEP_EARLY_UNTIL:-10}
# the updates a group may train after the one it was issued on
MAX_STALENESS=${MAX_STALENESS:-2}
# the sampling worker processes, all in the training's session (rollout.sampling_clients): each has its own SDK
# upload window, and an episode re-sends its frames with every prompt, so several upload side by side
SAMPLING_CLIENTS=${SAMPLING_CLIENTS:-32}
# a simulator process past this many GB resident is started anew between two calls (the LIBERO tool config reads it)
export PEAR_SIM_MAX_PROCESS_RSS_GB=${PEAR_SIM_MAX_PROCESS_RSS_GB:-3.5}
# where a step's metrics go besides RUN/metrics.jsonl: add tensorboard for RUN/tensorboard, wandb for Weights & Biases
# (WANDB_API_KEY in the driver's environment)
LOGGER=${LOGGER:-[console,file]}
# the length penalty's exponent: a success r times as long as its group's shortest keeps r ** -LENGTH_PENALTY_COEFF of
# its reward
LENGTH_PENALTY_COEFF=${LENGTH_PENALTY_COEFF:-0.5}
# ---- end user-adjustable ----

# weights a new run trains on from: a training's state_path (.../weights/...); a sampler_path is no training's
case "$CHECKPOINT" in
  */weights/*) ;;
  *)
    echo "CHECKPOINT is a state_path of RUN/ckpt/kept.jsonl (.../weights/...): got $CHECKPOINT" >&2
    exit 1
    ;;
esac

# the model on Tinker: its arguments and its longest sequence
# shellcheck source=../inkling_2_small.sh
source "$ROOT/examples/models/inkling_2_small_pear/inkling_2_small.sh"

# ---- derived ----
# the run's RoboDojo servers, a GPU of a simulator machine each, whose Apps, an episode each, cap RoboDojo's sessions
# in flight; the driver resolves the tool config, so its own environment holds them
# shellcheck source=../../../../scripts/gpus_per_node.sh
source "$ROOT/scripts/gpus_per_node.sh"
export ROBODOJO_SERVER_N=$((SIM_NNODES * GPUS_PER_NODE))
if [ -n "$ROBODOJO_APPS_PER_GPU" ]; then
  export ROBODOJO_APPS_PER_GPU
fi
# pickup_align's 328 rows this many times next to libero_all's 2000: the draw takes about one of each
PICKUP_ALIGN_REPEAT_N=6
EPISODES=$ROOT/pear/envs/libero/configs/libero_all.json
for _ in $(seq "$PICKUP_ALIGN_REPEAT_N"); do
  EPISODES+=",$ROOT/pear/envs/robodojo/configs/pickup_align_all.json"
done
# both families' tools in one tool config, this recipe's own file
TOOL_CONFIG=$ROOT/examples/models/inkling_2_small_pear/train/libero_robodojo_tool_config.yaml
MAX_RESPONSE=${MAX_RESPONSE:-$((MAX_CONTEXT - MAX_PROMPT))}
# the run directory, resolved: every machine's workers write there
RUN_DIR=$(readlink -m "$RUN")
PEAR_LOG_DIR=$RUN_DIR/sim
START_TIME=$(date -u +%Y%m%dT%H%M%SZ)
# what the Ray workers read
ENV_VAR=+ray_init.runtime_env.env_vars

# ---- parameter arrays ----
RUN_ARGS=(
  run_dir="$RUN_DIR"
  # a new run's weights; an existing one resumes from its own last checkpoint, in RUN/ckpt
  model.checkpoint="$CHECKPOINT"
  # a file listed k times weighs k
  "data.train_files=[$EPISODES]"
  rollout.n="$N"
  rollout.max_response_tokens="$MAX_RESPONSE"
  rollout.max_inflight_sessions="$SESSIONS"
  rollout.tool_config_path="$TOOL_CONFIG"
  data.train_batch_size="$BATCH"
  optim.learning_rate="$LEARNING_RATE"
  model.lora_rank="$LORA_RANK"
  # as Inkling 2 Small's runs trained: each token of the batch weighs the same, and at most 96 groups wait for an
  # update or are under way
  algorithm.loss_agg_mode=token-mean
  async_rollout.max_waiting_groups=96
  trainer.total_training_steps="$STEPS"
  trainer.keep_every="$KEEP_EVERY"
  trainer.keep_early_every="$KEEP_EARLY_EVERY"
  trainer.keep_early_until="$KEEP_EARLY_UNTIL"
  async_rollout.max_staleness="$MAX_STALENESS"
  rollout.sampling_clients="$SAMPLING_CLIENTS"
  trainer.logger="$LOGGER"
  # GRPO on the rewards the length penalty shapes, which only this recipe turns on
  algorithm.adv_estimator=grpo_length_penalty
  algorithm.length_penalty_coeff="$LENGTH_PENALTY_COEFF"
  # Hydra's record of a launch (composed config, overrides) goes to the run, not to the working directory
  hydra.run.dir="$RUN/hydra/$START_TIME"
)
if [ -n "$SUITE_WEIGHTS" ]; then
  RUN_ARGS+=("data.suite_weights=$SUITE_WEIGHTS")
fi

RAY_ARGS=(
  # this tree's pear; pear/utils/sitecustomize presizes each process's descriptor table
  "$ENV_VAR.PYTHONPATH='$ROOT/pear/utils/sitecustomize:$ROOT'"
  # LIBERO's servers (the tool config's first tool), one per slot the CPU machines offer as libero
  # (scripts/start_ray_node.sh), each a simulator process in LIBERO's environment, rendering on the CPU
  "$ENV_VAR.LIBERO_CONFIG_PATH=$WORK_DIR/envs/libero/etc/libero"
  "$ENV_VAR.LIBERO_PYTHON=$WORK_DIR/envs/libero/bin/python"
  "$ENV_VAR.LIBERO_MESA_DIR=$WORK_DIR/envs/mesa"
)

# ---- launch ----
mkdir -p "$RUN"
export RAY_ADDRESS=${RAY_ADDRESS:-auto}
export PEAR_LOG_DIR
export WANDB_DIR=$RUN
export PYTHONPATH=$ROOT/pear/utils/sitecustomize:$ROOT${PYTHONPATH:+:$PYTHONPATH}
# next to the driver, the progress panel's non-interactive mode: a line per refresh into RUN/progress.log, the numbers
# in RUN/progress.json
"$TINKER_ENV/bin/python" -m pear.monitor.progress_panel \
  --target $((BATCH * N)) \
  --group "$N" \
  --run "$RUN" \
  --json \
  >> "$RUN/progress.log" 2>&1 &
PROGRESS_PID=$!
# it may have ended already
trap 'kill "$PROGRESS_PID" 2> /dev/null || true' EXIT
# appended: a resumed run keeps one log; the log outlives a SIGTERM (a preemption) until the run's own quick end
# closes it
"$TINKER_ENV/bin/python" -m pear.tinker.main \
  "${MODEL_ARGS[@]}" \
  "${RUN_ARGS[@]}" \
  "${RAY_ARGS[@]}" \
  "$@" 2>&1 | (trap '' TERM && exec tee -a "$RUN/train.log")
