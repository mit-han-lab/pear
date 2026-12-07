# shellcheck shell=bash disable=SC2034
# Sourced, not run: GPUS_PER_NODE, the GPUs of one machine of GPU (gb300 | h100), for a recipe whose simulators run on
# GPU machines of their own, a server each GPU. A GPUS_PER_NODE already set stands for a machine of any other GPU.
if [ -z "${GPUS_PER_NODE:-}" ]; then
  case "$GPU" in
    gb300) GPUS_PER_NODE=4 ;;
    h100) GPUS_PER_NODE=8 ;;
    *)
      echo "unknown GPU $GPU (gb300 | h100; another GPU: set GPUS_PER_NODE)" >&2
      exit 1
      ;;
  esac
fi
