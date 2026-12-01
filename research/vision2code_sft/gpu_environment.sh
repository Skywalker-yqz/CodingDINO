#!/usr/bin/env bash
# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

v2c_source="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
v2c_repo="$(cd "$v2c_source/../.." && pwd)"
v2c_runtime="$(realpath -m -- "${V2C_LEARNER_RUNTIME:-$v2c_repo/runtime/learner}")"
export V2C_LEARNER_RUNTIME="$v2c_runtime"
v2c_deps="$(realpath -m -- "${V2C_RL_DEPENDENCIES:-${SVG_RL_DEPENDENCIES:-$v2c_repo/3rdparty}}")"
v2c_compat="${V2C_CUDA_COMPAT:-}"

if [[ -n "${V2C_LEARNER_PYTHON:-}" ]]; then
  v2c_python="$V2C_LEARNER_PYTHON"
elif [[ -x "$v2c_runtime/mcore_fast/bin/python" ]]; then
  v2c_python="$v2c_runtime/mcore_fast/bin/python"
else
  v2c_python="python3"
fi

v2c_python="$(command -v "$v2c_python")"
# Keep the venv executable name when it is a symlink to a system interpreter.
v2c_python="$(cd -- "$(dirname -- "$v2c_python")" && pwd)/$(basename -- "$v2c_python")"
export V2C_LEARNER_PYTHON="$v2c_python"
v2c_packages="$v2c_runtime/mcore_fast/lib/python3.13/site-packages"
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
export PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
if [[ -d "$v2c_runtime/mcore_fast/bin" ]]; then
  export PATH="$v2c_runtime/mcore_fast/bin:$(dirname "$(readlink -f "$v2c_python")"):$PATH"
fi
export PYTHONPATH="$v2c_source:$v2c_repo/research/vision2code_agentic_rl/src:$v2c_repo:$v2c_deps/Gym-workspace/Gym${PYTHONPATH:+:$PYTHONPATH}"
if [[ -d "$v2c_packages" ]]; then
  export SVG_LEARNER_PACKAGES="$v2c_packages"
  export SVG_INFERENCE_PACKAGES="$v2c_runtime/vllm_fast/lib/python3.13/site-packages"
  export CUDNN_HOME="$v2c_packages/nvidia/cudnn" CUDNN_PATH="$v2c_packages/nvidia/cudnn"
  export LD_LIBRARY_PATH="${v2c_compat:+$v2c_compat:}$v2c_runtime/cairo/lib:$v2c_packages/z3/lib:$v2c_packages/nvidia/cudnn/lib:$v2c_packages/torch/lib:${LD_LIBRARY_PATH-}"
fi
if [[ -d "$v2c_runtime/cairo" ]]; then
  export FONTCONFIG_FILE="$v2c_runtime/cairo/fonts.conf" FONTCONFIG_PATH="$v2c_runtime/cairo"
fi
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
exec "$v2c_python" "$@"
