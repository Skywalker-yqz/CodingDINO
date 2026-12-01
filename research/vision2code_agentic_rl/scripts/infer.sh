#!/usr/bin/env bash
# Run standalone Vision2Code Harness v1 multi-turn agentic inference (single file or batch JSONL).
set -euo pipefail

script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
exec bash "$script_dir/agent_python.sh" -m vision2code_agentic_rl.inference.run_inference "$@"
