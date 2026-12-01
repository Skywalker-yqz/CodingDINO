#!/usr/bin/env bash
# Launch unified 256-GPU Vision2Code Harness v1 node supervisor (generation or official scoring).
set -euo pipefail

STAGE="${1:?Usage: run_256gpu_node.sh <generate|score> <campaign_dir>}"
CAMPAIGN="${2:?Usage: run_256gpu_node.sh <generate|score> <campaign_dir>}"

unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
export PYTHONDONTWRITEBYTECODE=1
# Pass the same uv executable to every child process.
V2C_UV_BIN="$(command -v -- "${V2C_UV_BIN:-uv}")"
export V2C_UV_BIN

FROZEN_RL="$CAMPAIGN/source/RL"
PY_BIN="$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["scoring_python"])' "$CAMPAIGN/server_config.json")"

export PYTHONPATH="$FROZEN_RL/research/vision2code_bench:$FROZEN_RL/research/vision2code_agentic_rl/src:$FROZEN_RL/research/vision2code_agentic_rl/src/vision2code_agentic_rl/harness/vision2code_harness_v1/vendor:$FROZEN_RL"

if [[ "$STAGE" == "generate" ]]; then
  exec "$V2C_UV_BIN" run --no-project --offline --python "$PY_BIN" python -u \
    "$FROZEN_RL/research/vision2code_bench/harness_v1_eval/unified_node.py" \
    --campaign "$CAMPAIGN"
elif [[ "$STAGE" == "score" ]]; then
  exec "$V2C_UV_BIN" run --no-project --offline --python "$PY_BIN" python -u \
    "$FROZEN_RL/research/vision2code_bench/harness_v1_eval/fast_official_scorer.py" \
    --campaign "$CAMPAIGN"
else
  echo "Unknown stage: $STAGE (expected generate or score)" >&2
  exit 2
fi
