#!/usr/bin/env bash
# Serves Qwen3.8-27B across the GPUs of one node, in this terminal until it is stopped: node/<NODE>.yaml's TP=1
# replicas behind the prefix-aware router (pear/deploy/router/node_launcher.py). Extra arguments are its options:
#   WORK_DIR=<work dir> MODEL=<checkpoint> RUN=<run dir> bash examples/models/qwen3_8_27b_pear/deploy/run_node_server.sh
set -euo pipefail

RECIPE_DIR=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$RECIPE_DIR/../../../.." && pwd)

# ---- user-adjustable ----
WORK_DIR=${WORK_DIR:?the directory scripts/install.sh built}
# the node's topology and engine arguments: a file of node/
NODE=${NODE:-gb300_4xtp1}
MODEL=${MODEL:?the checkpoint}
# the DFlash2 draft of the model, which every replica drafts with
DRAFT=${DRAFT:-$WORK_DIR/models/Qwen3.8-27B-PEAR-DFlash2}
# the dtype of the replicas' KV cache: fp8_e4m3 or bfloat16
KV_DTYPE=${KV_DTYPE:-fp8_e4m3}
RUN=${RUN:?the run directory}
# the router's port, where the clients reach the node
PORT=${PORT:-8080}
VERL_ENV=${VERL_ENV:-$WORK_DIR/envs/verl}
# the machine's own disk: the caches of what is compiled
LOCAL_DIR=${LOCAL_DIR:-/var/tmp/${USER:-$(id -un)}/pear}
# ---- end user-adjustable ----

# what node/<NODE>.yaml and the replicas it starts read
export WORK_DIR MODEL DRAFT KV_DTYPE RUN VERL_ENV LOCAL_DIR
# the environment of a GPU machine's processes for the launcher, the replicas and the LMCache servers it starts:
# numactl and numastat on their path, the machine's caches
# shellcheck source=../../../../scripts/gpu_process_variables.sh
source "$ROOT/scripts/gpu_process_variables.sh" "$VERL_ENV"
# keep OpenMP/MKL single-threaded so co-located LMCache servers and vLLM CPU ops do not spin-wait on shared cores
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
# node/<NODE>.yaml names this recipe's gpu/ files from the repository's root
cd "$ROOT"

exec "$VERL_ENV/bin/python" -m pear.deploy.router.node_launcher --node-config "$RECIPE_DIR/node/$NODE.yaml" \
  --run-dir "$RUN" --port "$PORT" "$@"
