#!/usr/bin/env bash
# RoboDojo's runtime and environment: the checkout at its pinned commit with its submodules and its assets, its uv
# environment $WORK_DIR/envs/robodojo with Isaac Sim, Isaac Lab and cuRobo, the Kit extensions Isaac Sim's packages
# leave out, and the libraries Isaac Sim assumes a GPU machine has. On a CPU machine.
#   WORK_DIR=<work dir> bash scripts/install.sh robodojo
#   SIM_RUNTIME_DIR=<directory>: the runtime directory, which scripts/start_ray_node.sh names too
#     ($WORK_DIR/robodojo_runtime)
#   NVIDIA_GRAPHICS_VERSION=<the machines' driver version>: also extracts the driver's user-space graphics libraries,
#     for machines whose driver is installed with its compute libraries only (x86_64)
set -euo pipefail

# shellcheck source=../../common.sh
source "$(dirname "$0")/../../common.sh"

ROBODOJO_ENV=$ENVS/robodojo
PYTHON=$ROBODOJO_ENV/bin/python
SIM_RUNTIME_DIR=${SIM_RUNTIME_DIR:-$WORK_DIR/robodojo_runtime}
CHECKOUT=$SIM_RUNTIME_DIR/RoboDojo
# the platform Kit names its extensions' builds by
KIT_PLATFORM=lx64
if [ "$MACHINE_TYPE" = aarch64 ]; then
  KIT_PLATFORM=la64
fi
# what Isaac Sim's RTX renderer loads of the driver: the Vulkan ICD's library, the RTX core, the SPIR-V compiler, OptiX
# and NGX, each at the driver's version
GRAPHICS_LIBRARIES=(
  libGLX_nvidia libEGL_nvidia libnvidia-glcore libnvidia-eglcore libnvidia-glsi libnvidia-tls
  libnvidia-rtcore libnvidia-glvkspirv libnvidia-gpucomp libnvoptix libnvidia-ngx
)

# for every install below: the versions RoboDojo runs with, each with the hashes of its files, and the versions that
# replace what another package requires
export UV_CONSTRAINT=$INSTALL_DIR/sim/robodojo/constraints.txt
export UV_OVERRIDE=$INSTALL_DIR/sim/robodojo/overrides.txt

# RoboDojo at its pinned commit, its submodules (Isaac Lab, cuRobo and XPolicyLab) at the commits it records.
checkout_robodojo() {
  if [ ! -d "$CHECKOUT/.git" ]; then
    git clone -q --no-checkout "$ROBODOJO_URL" "$CHECKOUT"
  fi
  git -C "$CHECKOUT" fetch -q origin "$ROBODOJO_COMMIT"
  git -C "$CHECKOUT" checkout -q --detach "$ROBODOJO_COMMIT"
  git -C "$CHECKOUT" submodule update -q --init
}

# The environment's packages (the extra robodojo of pyproject.toml), Isaac Sim from NVIDIA's index; then the checkout's
# Isaac Lab and cuRobo, editable.
install_packages() {
  local isaac_lab=$CHECKOUT/third_party/IsaacLab/source

  create_environment "$ROBODOJO_ENV" "$ROBODOJO_PYTHON_VERSION"
  uv pip install --python "$PYTHON" --torch-backend="$ROBODOJO_CUDA_TAG" --index "$ISAAC_SIM_INDEX_URL" \
    -r "$ROOT/pyproject.toml" --extra robodojo
  uv pip install --python "$PYTHON" --no-deps -e "$isaac_lab/isaaclab" -e "$isaac_lab/isaaclab_assets" \
    -e "$isaac_lab/isaaclab_tasks" -e "$isaac_lab/isaaclab_contrib" -e "$CHECKOUT/third_party/curobo"
}

# The Kit extensions the Apps load and Isaac Sim's packages leave out, from NVIDIA's extension registry, each in the
# directory of its id, by which Kit finds it (scripts/install/sim/robodojo/kit_extensions.txt: the SHA-256, the archive
# and the id of each).
install_kit_extensions() {
  local archives=$SIM_RUNTIME_DIR/downloads/kit_exts kit_exts=$SIM_RUNTIME_DIR/kit_exts
  local sha256 archive extension

  mkdir -p "$archives" "$kit_exts"
  while read -r sha256 archive extension; do
    if [ ! -d "$kit_exts/$extension" ]; then
      download_checked "$KIT_EXTENSIONS_URL/$archive" "$sha256" "$archives/$archive"
      "$PYTHON" -m zipfile -e "$archives/$archive" "$archives/$extension"
      mv "$archives/$extension" "$kit_exts/$extension"
    fi
  done < <(grep "\.$KIT_PLATFORM\." "$INSTALL_DIR/sim/robodojo/kit_extensions.txt")
}

# The scenes' assets at the pinned revision of their dataset, and the robots' configs written from their templates, with
# the absolute path of the checkout.
install_assets() {
  download_from_hub dataset "$ROBODOJO_ASSETS_REPO" "$ROBODOJO_ASSETS_REVISION" "$CHECKOUT" --include 'Assets/*'
  (
    cd "$CHECKOUT"
    "$PYTHON" utils/update_embodiment_config_path.py > /dev/null
  )
}

# The driver's user-space graphics libraries at exactly the kernel module's version, which Isaac Sim's RTX renderer
# needs: taken out of NVIDIA's runfile, which is run only as the file of the checksum NVIDIA serves with it, into the
# runtime's nvidia-graphics/<version>, from which scripts/start_ray_node.sh installs them on a machine.
extract_graphics_libraries() {
  local graphics_dir=$SIM_RUNTIME_DIR/nvidia-graphics/$NVIDIA_GRAPHICS_VERSION
  local runfile=NVIDIA-Linux-x86_64-$NVIDIA_GRAPHICS_VERSION.run
  local file library

  if [ ! -f "$graphics_dir/nvidia_icd.json" ]; then
    RUNFILE_DIR=$(mktemp -d)
    trap 'rm -rf "$RUNFILE_DIR"' EXIT
    for file in "$runfile" "$runfile.sha256sum"; do
      bash "$INSTALL_DIR/download.sh" "$NVIDIA_DRIVERS_URL/$NVIDIA_GRAPHICS_VERSION/$file" "$RUNFILE_DIR/$file"
    done
    (
      cd "$RUNFILE_DIR"
      sha256sum --check --quiet "$runfile.sha256sum"
    )
    sh "$RUNFILE_DIR/$runfile" --extract-only --target "$RUNFILE_DIR/driver" > /dev/null

    rm -rf "$graphics_dir.partial"
    mkdir -p "$graphics_dir.partial"
    for library in "${GRAPHICS_LIBRARIES[@]}"; do
      cp "$RUNFILE_DIR/driver/$library.so.$NVIDIA_GRAPHICS_VERSION" "$graphics_dir.partial/"
    done
    cp "$RUNFILE_DIR/driver/libnvidia-api.so.1" "$RUNFILE_DIR/driver/nvoptix.bin" "$graphics_dir.partial/"
    # the runfile's ICD names the library by a placeholder its installer fills in
    sed 's/__NV_VK_ICD__/libGLX_nvidia.so.0/' "$RUNFILE_DIR/driver/nvidia_icd.json" \
      > "$graphics_dir.partial/nvidia_icd.json"
    mv "$graphics_dir.partial" "$graphics_dir"
  fi
}

require_tools curl getent tar sha256sum git dpkg-deb
install_uv
# shellcheck disable=SC2174  # the mode is for the runtime directory, not for the parents -p makes
mkdir -p -m 700 "$SIM_RUNTIME_DIR"
echo "== 1. RoboDojo's checkout at $ROBODOJO_COMMIT with its submodules"
checkout_robodojo
echo "== 2. the environment (scripts/install/sim/robodojo/constraints.txt)"
install_packages
echo "== 3. the Kit extensions (scripts/install/sim/robodojo/kit_extensions.txt)"
install_kit_extensions
echo "== 4. the host libraries (scripts/install/sim/host_debs.sha256)"
install_host_libraries "$SIM_RUNTIME_DIR"
echo "== 5. the scenes' assets ($ROBODOJO_ASSETS_REPO at $ROBODOJO_ASSETS_REVISION)"
install_assets
if [ -n "${NVIDIA_GRAPHICS_VERSION:-}" ]; then
  echo "== 6. the graphics libraries of driver $NVIDIA_GRAPHICS_VERSION"
  extract_graphics_libraries
fi
