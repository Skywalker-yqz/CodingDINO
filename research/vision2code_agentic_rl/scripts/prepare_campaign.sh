#!/usr/bin/env bash
# Prepare a sealed Vision2Code RL campaign from a YAML preset (default: 160k, v2.1 data, SC=ON).
# Usage:
#   bash research/vision2code_agentic_rl/scripts/prepare_campaign.sh \
#     --settings research/vision2code_agentic_rl/configs/rl/qwen27b_base_medium_dinov2.yaml \
#     --campaign /path/to/new_campaign [--model /path/to/sft_hf] [--freeze-source]
set -euo pipefail
v2c_project="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
exec bash "$v2c_project/scripts/agent_python.sh" -m vision2code_agentic_rl.training.rl_config "$@"
