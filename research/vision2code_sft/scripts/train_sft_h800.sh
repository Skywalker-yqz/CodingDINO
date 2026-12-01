#!/usr/bin/env bash
# Distributed cluster H800 GPU full-parameter Medium-Thinking SFT entrypoint (16x8 H800).
# Exports HF safetensors including trained MTP weights on completion.
# Usage inside cluster allocation:
#   bash research/vision2code_sft/scripts/train_sft_h800.sh --campaign /path/to/prepared_sft_campaign
set -euo pipefail
sft_project="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
exec bash "$sft_project/gpu_environment.sh" -u "$sft_project/gpu_launch.py" "$@"
