#!/usr/bin/env bash
# Qwen4's model server environment, $WORK_DIR/envs/qwen4_server: what pear/deploy/server serves Qwen4-35B-A3B with
# (vLLM main at its pinned commit, with the torch and FlashInfer it brings, Hydra and uvloop), FlashInfer's precompiled
# kernels and GB300 JIT modules, and the CUDA toolkit with which the megakernel builds at the server's first start,
# with the machine's C++ compiler; every package at the versions of scripts/install/qwen4_server, and PEAR, editable.
#   WORK_DIR=<work dir> bash scripts/install.sh qwen4_server
set -euo pipefail

# shellcheck source=../common.sh
source "$(dirname "$0")/../common.sh"

QWEN4_SERVER_ENV=$ENVS/qwen4_server
PYTHON=$QWEN4_SERVER_ENV/bin/python

require_tools curl getent tar sha256sum
install_uv
create_environment "$QWEN4_SERVER_ENV" "$QWEN4_SERVER_PYTHON_VERSION"
# in one resolution: the extra qwen4_server of pyproject.toml at this environment's pins, with their hashes; torch's
# CUDA 13.2 build; vLLM's index of the pinned commit's wheels; FlashInfer's precompiled kernels from its own index
uv pip install --python "$PYTHON" --constraint "$INSTALL_DIR/qwen4_server/constraints.txt" \
  --torch-backend="$QWEN4_SERVER_CUDA_TAG" --index "$QWEN4_SERVER_VLLM_WHEELS_INDEX_URL" \
  --find-links "$FLASHINFER_CUBIN_WHEELS_URL" -r "$ROOT/pyproject.toml" --extra qwen4_server
# FlashInfer's prebuilt JIT modules of a GB300 (aarch64), without the other architectures' packages it requires
uv pip install --python "$PYTHON" --no-deps --constraint "$INSTALL_DIR/qwen4_server/constraints.txt" \
  --index "$QWEN4_SERVER_JIT_CACHE_INDEX_URL" -r "$ROOT/pyproject.toml" --extra qwen4_server_jit_cache
# where the environment's CUDA wheels put the toolkit, among the packages of its Python
CUDA_TOOLKIT=$("$PYTHON" -c "import sysconfig; print(sysconfig.get_paths()['purelib'])")/nvidia/cu13
link_cuda_toolkit "$CUDA_TOOLKIT"
# PEAR, editable, as in every environment that runs its code
uv pip install --python "$PYTHON" --no-deps -e "$ROOT"
