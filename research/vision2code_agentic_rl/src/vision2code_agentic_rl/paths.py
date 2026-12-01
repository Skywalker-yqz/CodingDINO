# SPDX-License-Identifier: Apache-2.0
"""Canonical filesystem roots for vision2code_agentic_rl."""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = PROJECT_ROOT.parents[1]


def dependency_root() -> Path:
    """Shared Gym, Megatron Bridge and Automodel workspaces used by all workers."""
    location = os.environ.get("V2C_RL_DEPENDENCIES") or os.environ.get("SVG_RL_DEPENDENCIES")
    return Path(location or REPO_ROOT / "3rdparty").absolute()
