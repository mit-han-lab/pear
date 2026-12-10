#!/usr/bin/env bash
# Serves Qwen4-35B-A3B to one session at a time on one GPU of this machine (pear/deploy/server/main.py), in this
# terminal until it is stopped: vLLM's OpenAI-compatible server in Qwen4's server environment
# (scripts/install.sh qwen4_server), with the Qwen4 MoE family's deploy kernels, which pick the decode megakernel of
# the GPU and the KV cache dtype. The GPU's engine arguments are gpu/<GPU>.yaml; extra arguments are Hydra overrides:
#   export WORK_DIR=<work dir> GPU=<gb300 | rtx5090 | rtxpro6000 | dgx_spark> MODEL=<checkpoint> DRAFT=<DFlash2 draft>
#   export RUN=<run dir>
#   bash examples/models/qwen4_35b_a3b/deploy/run_server.sh [engine.kv_cache_dtype=bfloat16|fp8_e4m3]
set -euo pipefail

RECIPE_DIR=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$RECIPE_DIR/../../../.." && pwd)

# ---- user-adjustable ----
WORK_DIR=${WORK_DIR:?the directory scripts/install.sh built}
# the GPU's engine arguments: a file of gpu/
GPU=${GPU:?gb300 | rtx5090 | rtxpro6000 | dgx_spark}
MODEL=${MODEL:?the checkpoint}
# the DFlash2 draft of the model, whose verify steps the megakernel runs
DRAFT=${DRAFT:?the DFlash2 draft}
RUN=${RUN:?the run directory}
GPU_INDEX=${GPU_INDEX:-0}
PORT=${PORT:-8000}
NAME=${NAME:-qwen4_35b_a3b}
SERVER_ENV=${SERVER_ENV:-$WORK_DIR/envs/qwen4_server}
# the machine's own disk: the caches of what is compiled
LOCAL_DIR=${LOCAL_DIR:-/var/tmp/${USER:-$(id -un)}/pear}
# ---- end user-adjustable ----

# shellcheck source=../../../../scripts/gpu_process_variables.sh
source "$ROOT/scripts/gpu_process_variables.sh" "$SERVER_ENV"
export CUDA_VISIBLE_DEVICES=$GPU_INDEX
# the server starts on the CPUs next to its GPU, so what it allocates lands on their NUMA node; a GPU that is not a PCI
# device names none, and the server keeps the CPUs of this script
BUS=$(nvidia-smi --query-gpu=pci.bus_id --format=csv,noheader -i "$GPU_INDEX" | tr 'A-F' 'a-f')
CPUS=$(cat "/sys/bus/pci/devices/${BUS#0000}/local_cpulist" 2> /dev/null ||
  awk '/^Cpus_allowed_list:/ { print $2 }' /proc/self/status)
START_TIME=$(date -u +%Y%m%dT%H%M%SZ)

exec taskset -c "$CPUS" python -m pear.deploy.server.main --config-dir "$RECIPE_DIR" +qwen4_moe=deploy "+gpu=$GPU" \
  "model=$MODEL" "draft=$DRAFT" "+server={host: 0.0.0.0, port: $PORT, served_model_name: $NAME}" \
  hydra.run.dir="$RUN/hydra/$START_TIME" "$@"
