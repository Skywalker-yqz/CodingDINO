"""Check the pinned SC data-plane imports before any model allocation."""
from pathlib import Path
import hashlib
import json
import os


def check():
    root = Path(os.environ["BLENDER_SC_INTEGRATION_ROOT"]) / "app/vendor/sc_transferqueue"
    manifest = json.loads((root / "source.json").read_text())
    if manifest["commit"] != "c51614308b68c8d7a87c9b3ef62d59e14c69bde2":
        raise RuntimeError("TransferQueue must match the NeMo immutable pin")
    for name, sha in manifest["files"].items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != sha:
            raise RuntimeError("TransferQueue source changed: " + name)
    import transfer_queue as tq
    from nemo_rl.data_plane.adapters.transfer_queue import TQDataPlaneClient
    if not Path(tq.__file__).resolve().is_relative_to(root.resolve()):
        raise RuntimeError("Wrong TransferQueue source imported")
    for name in ("save_checkpoint", "load_checkpoint", "kv_batch_put", "kv_batch_get", "init"):
        if not callable(getattr(tq, name, None)):
            raise RuntimeError("Missing TransferQueue API: " + name)
    return dict(passed=True, scope="data-plane imports and source/API checks",
                source=str(root), commit=manifest["commit"], version=tq.__version__,
                adapter=TQDataPlaneClient.__module__)


if __name__ == "__main__":
    print(json.dumps(check()), flush=True)
