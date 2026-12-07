#!/usr/bin/env bash
# The environment of a run on Tinker, $WORK_DIR/envs/tinker, on the CPU machines of the run's simulators: the Tinker
# SDK, its cookbook and the models' renderers, with which the run's driver samples and trains; the training
# environment's Ray, whose kind of cluster the machines form; torch as its CPU build, which the renderers and the
# simulator families' env classes import; the tests; and PEAR, editable. It needs no GPU.
#   WORK_DIR=<work dir> bash scripts/install.sh tinker
set -euo pipefail

# shellcheck source=../common.sh
source "$(dirname "$0")/../common.sh"

TINKER_ENV=$ENVS/tinker
PYTHON=$TINKER_ENV/bin/python

# for every install below: the versions the driver and the machines' Ray run with, each with the hashes of its files
export UV_CONSTRAINT=$INSTALL_DIR/tinker/constraints.txt

require_tools curl getent tar sha256sum
install_uv
create_environment "$TINKER_ENV" "$TINKER_PYTHON_VERSION"
uv pip install --python "$PYTHON" --torch-backend=cpu -r "$ROOT/pyproject.toml" --extra tinker
# PEAR, editable: the driver's package, and the env classes the machines' Ray workers import
uv pip install --python "$PYTHON" --no-deps -e "$ROOT"
