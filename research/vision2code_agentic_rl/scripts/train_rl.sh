#!/usr/bin/env bash
# Distributed multi-node RL training entrypoint (run identically on all allocated nodes).
# Required distributed env vars on multi-node clusters: MASTER_ADDR, NODE_RANK, NNODES, JOB_ID.
# Usage:
#   bash research/vision2code_agentic_rl/scripts/train_rl.sh --campaign ./outputs/rl_run
set -euo pipefail

v2c_project="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
v2c_repo="$(cd "$v2c_project/../.." && pwd)"
# Use the learner runtime sealed by preparation, including for interpreter selection.
v2c_runtime="$(python3 - "$@" <<'PYTHON'
import argparse
import json
from pathlib import Path

parser = argparse.ArgumentParser(add_help=False)
parser.add_argument("--campaign", type=Path)
args, _ = parser.parse_known_args()
if args.campaign:
    config = json.loads((args.campaign / "configs/rl.json").read_text())
    print(config["vision2code_rl"]["runtime"])
PYTHON
)"
v2c_runtime="${v2c_runtime:-${V2C_LEARNER_RUNTIME:-$v2c_repo/runtime/learner}}"
v2c_compat="${V2C_CUDA_COMPAT:-}"
v2c_packages="$v2c_runtime/mcore_fast/lib/python3.13/site-packages"
v2c_cairo="${V2C_CAIRO_ROOT:-$v2c_runtime/cairo}"

unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
if [[ -n "$v2c_compat" ]]; then
  export LD_LIBRARY_PATH="$v2c_compat:${LD_LIBRARY_PATH-}"
fi
if [[ -d "$v2c_cairo/lib" ]]; then
  export LD_LIBRARY_PATH="$v2c_cairo/lib:${LD_LIBRARY_PATH-}"
  export FONTCONFIG_FILE="$v2c_cairo/fonts.conf" FONTCONFIG_PATH="$v2c_cairo"
fi
if [[ -d "$v2c_packages/nvidia/cudnn/lib" ]]; then
  export LD_LIBRARY_PATH="$v2c_packages/z3/lib:$v2c_packages/nvidia/cudnn/lib:${LD_LIBRARY_PATH-}"
  export CUDNN_HOME="$v2c_packages/nvidia/cudnn" CUDNN_PATH="$v2c_packages/nvidia/cudnn"
fi

export VLLM_USE_V2_MODEL_RUNNER=0 VLLM_GDN_DECODE_KERNEL=triton NRL_REFIT_BUFFER_SIZE_BYTES=1700577935
export SVG_VLLM_MM_PREFIX_REPLAY_WORKAROUND=1
export NCCL_NVLS_ENABLE=0
export RAY_ENABLE_UV_RUN_RUNTIME_ENV=0
export PYTHONDONTWRITEBYTECODE=1
export MASTER_ADDR="${MASTER_ADDR:-${SOFY_MASTER_ADDR:-127.0.0.1}}"
export NODE_RANK="${NODE_RANK:-${SOFY_NODE_RANK:-0}}"
export NNODES="${NNODES:-${SOFY_NUM_NODES:-1}}"
export JOB_ID="${JOB_ID:-${SOFY_TASK_ID:-0}}"
export NODE_ID="${NODE_ID:-${SOFY_NODE_ID:-$(hostname)}}"

if [[ -n "${V2C_LEARNER_PYTHON:-}" ]]; then
  v2c_py="$V2C_LEARNER_PYTHON"
elif [[ -x "$v2c_runtime/mcore_fast/bin/python" ]]; then
  v2c_py="$v2c_runtime/mcore_fast/bin/python"
elif [[ -x "$v2c_runtime/mcore/bin/python" ]]; then
  v2c_py="$v2c_runtime/mcore/bin/python"
else
  v2c_py="python3"
fi

export V2C_REWARD_PYTHON="$v2c_py"
v2c_py_bin="$(dirname "$v2c_py")"
v2c_base_bin="$(dirname "$(readlink -f "$v2c_py")")"
export PATH="$v2c_py_bin:$v2c_base_bin:$PATH"
v2c_dependencies="${V2C_RL_DEPENDENCIES:-${SVG_RL_DEPENDENCIES:-$v2c_repo/3rdparty}}"
export V2C_RL_DEPENDENCIES="$v2c_dependencies"
export SVG_RL_DEPENDENCIES="$v2c_dependencies"
export PYTHONPATH="$v2c_project/src/vision2code_agentic_rl/harness/vision2code_harness_v1/vendor:$v2c_project/src:$v2c_repo:$v2c_dependencies/Gym-workspace/Gym:$v2c_dependencies/Megatron-Bridge-workspace/Megatron-Bridge/src:$v2c_dependencies/Megatron-Bridge-workspace/Megatron-Bridge/3rdparty/Megatron-LM:$v2c_dependencies/Automodel-workspace/Automodel${PYTHONPATH:+:$PYTHONPATH}"

exec "$v2c_py" -u -m vision2code_agentic_rl.training.rl_launch "$@"
