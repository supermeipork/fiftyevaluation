#!/usr/bin/env bash
# Platform-aligned environment setup for Ascend 910B4 (ICT 2323 ConfusionTransposeD)
# Usage: source env.sh

# Clean stale cann-9.1.0 entries if present when running on CANN 9.2.1
_clean_colon_var() {
  local val="$1" drop="$2"
  echo "$val" | tr ':' '\n' | grep -v "$drop" | paste -sd: -
}

if [ -f /usr/local/Ascend/ascend-toolkit/set_env.sh ]; then
  # shellcheck disable=SC1091
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
elif [ -f /usr/local/Ascend/cann/set_env.sh ]; then
  # shellcheck disable=SC1091
  source /usr/local/Ascend/cann/set_env.sh
fi

# Strip stale /home/developer/Ascend/cann-9.1.0 if it doesn't exist
if [ ! -d /home/developer/Ascend/cann-9.1.0 ]; then
  export PATH="$(_clean_colon_var "${PATH:-}" "/home/developer/Ascend/cann-9.1.0")"
  export PYTHONPATH="$(_clean_colon_var "${PYTHONPATH:-}" "/home/developer/Ascend/cann-9.1.0")"
fi

# Persistent user python packages (e.g., ml_dtypes on /opt/atomgit/.pylib)
if [ -d /opt/atomgit/.pylib ]; then
  case ":${PYTHONPATH:-}:" in
    *":/opt/atomgit/.pylib:"*) ;;
    *) export PYTHONPATH="/opt/atomgit/.pylib${PYTHONPATH:+:$PYTHONPATH}" ;;
  esac
fi

# Platform-matched host determinism & single-thread settings (docs/02-software-stack.md §4)
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export TF_NUM_INTEROP_THREADS=1
export TF_NUM_INTRAOP_THREADS=1
export PYTHONHASHSEED=0
export TZ=UTC

# Default logical device ID (single visible NPU is always logical device 0)
export DEVICE_ID="${DEVICE_ID:-0}"
