"""Video provenance and deterministic timestamped-image input preparation."""

import os


def media_executable(name: str) -> str:
    """Honor the host decoder selected by the launcher, or use normal PATH lookup."""
    return os.environ.get("V2C_" + name.upper()) or name
