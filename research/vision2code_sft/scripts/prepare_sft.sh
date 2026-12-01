#!/usr/bin/env bash
# Prepare a full-parameter (non-LoRA) Qwen3.8-27B Medium-Thinking SFT campaign.
# Usage:
#   bash research/vision2code_sft/scripts/prepare_sft.sh \
#     --manifest /path/to/think/manifest.json \
#     --output /path/to/outputs/sft_medium_160k [--seq-len 163840|262144]
set -euo pipefail
sft_project="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
exec bash "$sft_project/gpu_environment.sh" "$sft_project/fulltrace_recipe.py" "$@"
