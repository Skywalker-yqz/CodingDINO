#!/usr/bin/env bash
# Distributed cluster PPU SDK22 full-parameter Medium-Thinking SFT entrypoint (8x16 = 128 PPUs).
# Uses 8-channel collective communication and stream activation gather by default.
# Usage inside cluster PPU allocation:
#   V2C_SFT_DEPLOYMENT=/path/to/deployment_ppu_medium_stream8.json \
#     bash research/vision2code_sft/scripts/train_sft_ppu.sh [think|no_think]
set -euo pipefail
sft_project="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
mode="${1:-think}"
export V2C_SFT_DEPLOYMENT="${V2C_SFT_DEPLOYMENT:-$sft_project/configs/deployment_ppu_medium_stream8.json}"
export V2C_SFT_DEPLOYMENT="$(realpath "$V2C_SFT_DEPLOYMENT")"
exec bash "$sft_project/run.sh" "$mode"
