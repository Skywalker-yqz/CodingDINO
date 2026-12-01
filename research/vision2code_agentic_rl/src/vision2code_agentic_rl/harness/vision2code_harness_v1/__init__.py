# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unified Vision2Code Harness v1 (append-only history, merged render contract)."""

import sys
from pathlib import Path

VERSION = "vision2code_harness_v1"


def load_backend() -> None:
    """Use this checkout's pinned backend, never an ambient editable install."""
    vendor = Path(__file__).parent / "vendor"
    loaded = sys.modules.get("vision2code")
    if loaded is not None and not Path(loaded.__file__).resolve().is_relative_to(
        vendor.resolve()
    ):
        raise RuntimeError("An unrelated vision2code package is already imported")
    if str(vendor) not in sys.path:
        sys.path.insert(0, str(vendor))


load_backend()
