"""Explicit machine paths; resolve relative paths against the benchmark repository."""

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load(path):
    raw = json.loads(Path(path).read_text())
    return {
        k: (Path(v) if Path(v).is_absolute() else (ROOT / v).resolve())
        for k, v in raw.items()
    }


def environment(c):
    e = dict(os.environ)
    e.update(
        V2C_REPOS=str(c["repos"]),
        V2C_MODELS=str(c["models"]),
        V2C_DINOV2_LARGE=str(c["dinov2_large"]),
        V2C_DINOV3_LARGE=str(c["dinov3_large"]),
        V2C_FFMPEG=str(c["ffmpeg"]),
        V2C_FFPROBE=str(c["ffmpeg"].with_name("ffprobe")),
        SVG_OPENHANDS_RUNTIME=str(c["agent_runtime"]),
        HF_HUB_OFFLINE="1",
        OMP_NUM_THREADS="4",
        TORCH_HOME=str(c["runtime_root"] / "torch_cache"),
        XDG_CACHE_HOME=str(c["runtime_root"] / "clip_cache"),
        EASYOCR_MODULE_PATH=str(c["runtime_root"] / "easyocr"),
        PLAYWRIGHT_BROWSERS_PATH=str(c["runtime_root"] / "ms-playwright"),
        FONTCONFIG_FILE=str(c["cairo"] / "fonts.conf"),
        FONTCONFIG_PATH=str(c["cairo"]),
        LD_LIBRARY_PATH=":".join(
            map(
                str,
                [
                    c["cuda_compat"],
                    c["torch_libraries"],
                    c["runtime_root"] / "browser_libs",
                    c["cairo"] / "lib",
                ],
            )
        ),
        PATH=e["PATH"] + os.pathsep + str(c["ffmpeg"].parent),
    )
    return e
