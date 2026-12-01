#!/usr/bin/env bash
# Unified SFT training dispatcher supporting both H800 GPU and PPU SDK22 backends.
# Usage:
#   H800: bash research/vision2code_sft/scripts/train_sft.sh --backend h800 --campaign /path/to/campaign
#   PPU:  bash research/vision2code_sft/scripts/train_sft.sh --backend ppu [think|no_think]
set -euo pipefail
sft_project="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
backend="${V2C_SFT_BACKEND:-auto}"
if [[ "${1:-}" == "--backend" ]]; then
  backend="${2:?Specify h800 or ppu}"
  shift 2
fi

if [[ "$backend" == "auto" ]]; then
  if [[ -n "${XPU_VISIBLE_DEVICES:-}" ]] || ls /dev/xpu* >/dev/null 2>&1; then
    backend="ppu"
  else
    backend="h800"
  fi
fi

case "$backend" in
  h800|gpu)
    exec bash "$sft_project/scripts/train_sft_h800.sh" "$@"
    ;;
  ppu)
    exec bash "$sft_project/scripts/train_sft_ppu.sh" "$@"
    ;;
  *)
    echo "Unsupported SFT backend: $backend (expected h800 or ppu)" >&2
    exit 2
    ;;
esac
