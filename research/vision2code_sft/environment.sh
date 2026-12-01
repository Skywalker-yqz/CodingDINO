#!/bin/bash
# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

set -euo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
BASE="$HERE/compat/sdk22"
# Only the JSON bootstrap uses system Python. Read the full profile with the
# selected CPU interpreter so that its Pydantic installation is used.
v2c_deployment="${V2C_SFT_DEPLOYMENT:-$HERE/configs/deployment.json}"
v2c_cpu="$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["cpu_python"])' "$v2c_deployment")"
v2c_exports="$("$v2c_cpu" -B "$HERE/settings.py" --env)"
eval "$v2c_exports"
source "$BASE/app/scripts/runtime_env.sh"
export BLENDER_SC_INTEGRATION_ROOT="$BASE"
export PYTHONPATH="$HERE:$BASE:$BASE/bootstrap:$BASE/app/src:$NEMO_RL_CODE_ROOT:$PYTHONPATH"
export IMG2BLENDER_ATTENTION_PROFILE=fa3 FA3_CONTRACT=absolute128 FA3_SOURCE_MODE=row_local_vision PREFIX_ENABLED=1
export FA3_LIBRARY_ROOT="$BLENDER_NEMO_RUNTIME/fa3_rowlocal_vision/lib"
export FA3_LIBRARY_RECEIPT="$BLENDER_NEMO_RUNTIME/fa3_rowlocal_vision/library.json"
export PYTHONPATH="$FA3_LIBRARY_ROOT:$PYTHONPATH"
export BLENDER_GRAD_PHASE_FENCES=1 BLENDER_FULL_CHECKPOINT_AUDIT=1
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export BLENDER_RUN_ROOT="$IMG2BLENDER_ARTIFACTS/$V2C_SFT_MODE/job_${JOB_ID:-0}"
export BLENDER_CLOSURE_RUN_DIR="$BLENDER_RUN_ROOT" PROBE_OUT="$BLENDER_RUN_ROOT"
export BLENDER_COMPILER_CACHE_ROOT="$BLENDER_RUN_ROOT/cache/compiler"
export HF_MODULES_CACHE="$BLENDER_RUN_ROOT/cache/hf/modules"
export TRITON_CACHE_DIR="$BLENDER_RUN_ROOT/cache/$(hostname)/triton"
export TORCHINDUCTOR_CACHE_DIR="$BLENDER_RUN_ROOT/cache/$(hostname)/inductor"
export HF_DATASETS_CACHE="$BLENDER_RUN_ROOT/cache/datasets" XDG_CACHE_HOME="$BLENDER_RUN_ROOT/cache/xdg"
export TMPDIR="$BLENDER_RUN_ROOT/tmp/$(hostname)"
mkdir -p "$TMPDIR" "$HF_MODULES_CACHE" "$BLENDER_COMPILER_CACHE_ROOT"

export UV_CACHE_DIR="$BLENDER_RUN_ROOT/cache/$(hostname)/uv"
