"""Opt-in source isolation after Python's dependency .pth files have run."""
import os
import sys
import importlib.util
import site
from pathlib import Path

root = os.environ.get("BLENDER_SC_INTEGRATION_ROOT")
if root:
    root = Path(root).resolve()
    if sys.prefix == "/usr/local":
        # Ray imports its initializer before it imports the worker extension,
        # so NeMo-only dependencies must already be available at this stage.
        protected = ("torch", "vllm", "triton", "transformers", "flash_attn", "transformer_engine")
        before = {name: importlib.util.find_spec(name).origin for name in protected}
        manifest = (Path(os.environ["BLENDER_LEARNER_PYTHON"]).parent.parent /
                    "lib/python3.12/site-packages/learner_python_deps.pth")
        for line in manifest.read_text().splitlines():
            if line.strip():
                if not Path(line).is_dir():
                    os._exit(78)
                site.addsitedir(line)
        after = {name: importlib.util.find_spec(name).origin for name in protected}
        if before != after:
            sys.stderr.write("SC dependency bootstrap changed a numerical package\n")
            os._exit(78)
    preferred = [str(root / "app/src"), str(root / "nemo_rl"), str(root / "app/vendor/sc_transferqueue")]
    if not all(Path(p).is_dir() for p in preferred):
        raise RuntimeError("SingleController source root is incomplete")
    sys.path[:] = preferred + [p for p in sys.path if p not in preferred]
    # The isolated source bootstrap replaces the ordinary application startup.
    # Retain its per-process Jiterator cache binding before any CUDA operation;
    # XDG_CACHE_HOME alone would make all learner ranks write one kernel file.
    from img2blender.rl.runtime_startup import configure as configure_process_caches
    configure_process_caches()
