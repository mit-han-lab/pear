#!/usr/bin/env bash
# Qwen3.8-27B training through Tinker Cookbook on PEAR's episode files and simulator pools.
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/../../../.." && pwd -P)
cd "$ROOT"

WORK_DIR=${WORK_DIR:?the directory scripts/install.sh built}
RUN=${RUN:?the run directory}
TINKER_ENV=${TINKER_ENV:-$WORK_DIR/envs/tinker}
EPISODES=${EPISODES:-$ROOT/pear/envs/libero/configs/libero_gso_all.json}
TOOL_CONFIG=${TOOL_CONFIG:-$ROOT/pear/envs/libero/configs/tool_config.yaml}
MAX_PROMPT=${MAX_PROMPT:-4096}
MAX_RESPONSE=${MAX_RESPONSE:-160000}

# Read the model metadata as scripts/download_model.sh does; sourcing the file also configures local GPUs.
MODEL_FILE=$ROOT/examples/models/qwen3_8_27b_pear/qwen3_8_27b.sh
MODEL_REPO=$(sed -n 's/^MODEL_REPO=//p' "$MODEL_FILE")
MODEL_REVISION=$(sed -n 's/^MODEL_REVISION=//p' "$MODEL_FILE")

mkdir -p "$RUN"
RUN=$(cd "$RUN" && pwd -P)
export RAY_ADDRESS=${RAY_ADDRESS:-auto}
export PYTHONPATH=$ROOT${PYTHONPATH:+:$PYTHONPATH}

"$TINKER_ENV/bin/python" -m pear.backends.tinker \
  run_dir="$RUN" \
  "data.train_files=[$EPISODES]" \
  data.train_batch_size="${BATCH:-128}" \
  data.max_prompt_length="$MAX_PROMPT" \
  data.max_response_length="$MAX_RESPONSE" \
  actor_rollout_ref.rollout.n="${N:-8}" \
  actor_rollout_ref.rollout.max_model_len="$((MAX_PROMPT + MAX_RESPONSE))" \
  actor_rollout_ref.rollout.multi_turn.tool_config_path="$TOOL_CONFIG" \
  trainer.total_training_steps="${STEPS:-1000}" \
  trainer.total_epochs="${EPOCHS:-100}" \
  trainer.default_local_dir="$RUN/ckpt" \
  trainer.experiment_name="$(basename "$RUN")" \
  trainer.logger="${LOGGER:-'["console","file"]'}" \
  tinker.base_model="$MODEL_REPO:peft:262144" \
  tinker.model_revision="$MODEL_REVISION" \
  tinker.renderer=qwen3_8_xhigh_reasoning \
  'tinker.think_end=</think>' \
  ray_kwargs.ray_init.runtime_env.env_vars.LIBERO_CONFIG_PATH="$WORK_DIR/envs/libero/etc/libero" \
  ray_kwargs.ray_init.runtime_env.env_vars.LIBERO_PYTHON="$WORK_DIR/envs/libero/bin/python" \
  ray_kwargs.ray_init.runtime_env.env_vars.LIBERO_MESA_DIR="$WORK_DIR/envs/mesa" \
  "$@" 2>&1 | tee -a "$RUN/train.log"
