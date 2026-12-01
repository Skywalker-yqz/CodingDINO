"""Complete state fingerprints captured at native checkpoint boundaries."""

import hashlib
import io
import json
from contextlib import contextmanager
from pathlib import Path

from img2blender.storage import write_json


def fingerprint(value, *, chunk_bytes=16 * 1024 * 1024):
    """Hash every value, transferring tensor bytes in bounded CPU chunks."""
    import numpy
    import torch

    if chunk_bytes < 1:
        raise ValueError("chunk_bytes must be positive")
    digest = hashlib.sha256()
    count, total_bytes, dtypes = 0, 0, {}

    def header(*fields):
        digest.update(json.dumps(fields, separators=(",", ":"), allow_nan=False).encode() + b"\n")

    def tensor_chunks(tensor):
        if tensor.numel() * tensor.element_size() <= max(chunk_bytes, tensor.element_size()):
            yield tensor.cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
        elif tensor.is_contiguous():
            flat = tensor.view(-1)
            elements = max(1, chunk_bytes // tensor.element_size())
            for start in range(0, flat.numel(), elements):
                yield from tensor_chunks(flat[start : start + elements])
        else:
            for index in range(tensor.shape[0]):
                yield from tensor_chunks(tensor[index])

    def visit(item):
        nonlocal count, total_bytes
        if torch.is_tensor(item):
            tensor = item.detach()
            size = tensor.numel() * tensor.element_size()
            dtype = str(tensor.dtype)
            header("tensor", list(tensor.shape), dtype, size)
            for chunk in tensor_chunks(tensor):
                digest.update(chunk)
            count += 1
            total_bytes += size
            dtypes[dtype] = dtypes.get(dtype, 0) + 1
        elif isinstance(item, numpy.ndarray):
            if item.dtype.hasobject:
                raise TypeError("Object arrays are not checkpoint state")
            header("array", list(item.shape), item.dtype.str, item.nbytes)
            digest.update(item.tobytes(order="C"))
        elif isinstance(item, dict):
            header("dict", len(item))
            for key in sorted(item, key=lambda key: (type(key).__name__, str(key))):
                visit(key)
                visit(item[key])
        elif isinstance(item, (tuple, list)):
            header(type(item).__name__, len(item))
            for child in item:
                visit(child)
        elif isinstance(item, (bytes, bytearray, io.BytesIO)):
            data = item.getbuffer() if isinstance(item, io.BytesIO) else item
            header("bytes", len(data))
            digest.update(data)
        elif isinstance(item, (torch.dtype, torch.device)):
            header(type(item).__name__, str(item))
        elif item is None or type(item) in (str, int, float, bool):
            header(type(item).__name__, item)
        else:
            raise TypeError("Unsupported checkpoint state: " + type(item).__name__)

    visit(value)
    return {
        "sha256": digest.hexdigest(),
        "tensor_count": count,
        "tensor_bytes": total_bytes,
        "dtypes": dtypes,
        "coverage": "full",
    }


def optimizer_state(optimizer):
    """Include local master parameters and moments omitted by distributed state_dict()."""
    parts = getattr(optimizer, "chained_optimizers", [optimizer])
    result = []
    for part in parts:
        groups = []
        for group in part.param_groups:
            groups.append(
                {
                    "settings": {key: value for key, value in group.items() if key != "params"},
                    "parameters": [
                        {"parameter": parameter, "state": part.state.get(parameter, {})}
                        for parameter in group["params"]
                    ],
                }
            )
        scaler = getattr(part, "grad_scaler", None)
        result.append({"groups": groups, "grad_scaler": scaler.state_dict() if scaler else None})
    return result


def worker_receipt(worker):
    import torch
    from megatron.core import tensor_parallel

    rng = controller_rng_state()
    rng["cuda"] = torch.cuda.get_rng_state()
    rng["tracker"] = {
        key: tensor_parallel.convert_cuda_rng_state(value, to_graphable=False)
        for key, value in tensor_parallel.get_cuda_rng_tracker().get_states().items()
    }
    return {
        "rank": torch.distributed.get_rank(),
        "weights": fingerprint(worker.model.state_dict()),
        "optimizer": fingerprint(optimizer_state(worker.optimizer)),
        "scheduler": fingerprint(worker.scheduler.state_dict()),
        "scheduler_num_steps": worker.scheduler.num_steps,
        "worker_rng": fingerprint(rng)["sha256"],
        "native_load_rng": worker.mcore_state.cfg.checkpoint.load_rng,
    }


def controller_rng_state():
    import random

    import numpy
    import torch

    return {
        "python": random.getstate(),
        "numpy": numpy.random.get_state(),
        "torch": torch.get_rng_state(),
    }


def restore_controller_rng(state):
    import random

    import numpy
    import torch

    random.setstate(state["python"])
    numpy.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if fingerprint(controller_rng_state()) != fingerprint(state):
        raise RuntimeError("Controller RNG restore mismatch")


@contextmanager
def preserve_worker_rng():
    """Keep reference-model initialization from advancing restored training RNG."""
    import torch
    from megatron.core import tensor_parallel

    tracker = tensor_parallel.get_cuda_rng_tracker()
    controller = controller_rng_state()
    cuda = torch.cuda.get_rng_state_all()
    states = {}
    for name, state in tracker.get_states().items():
        if torch.is_tensor(state):
            states[name] = state.clone()
        elif isinstance(state, torch.Generator):
            states[name] = state.clone_state()
        else:
            raise TypeError("Unsupported native RNG tracker state: " + type(state).__name__)

    def signature(controller_state, cuda_states, tracker_states):
        return fingerprint(
            {
                "controller": controller_state,
                "cuda": cuda_states,
                "tracker": {
                    name: tensor_parallel.convert_cuda_rng_state(state, to_graphable=False)
                    for name, state in tracker_states.items()
                },
            }
        )

    expected = signature(controller, cuda, states)
    try:
        yield
    finally:
        restore_controller_rng(controller)
        torch.cuda.set_rng_state_all(cuda)
        tracker.set_states(states)
        actual = signature(
            controller_rng_state(), torch.cuda.get_rng_state_all(), tracker.get_states()
        )
        if actual != expected:
            raise RuntimeError("Reference initialization changed preserved worker RNG")


def preserve_incomplete_checkpoints(checkpoint_root, attempt_root):
    """Move interrupted native saves aside while the caller holds the run lock.

    Native init_tmp_checkpoint deletes a pre-existing tmp_step_N. Preserve that
    evidence before native setup; completed step_N directories remain eligible
    for the unchanged native restore path. Renames stay on the same filesystem.
    """
    checkpoint_root, attempt_root = Path(checkpoint_root).resolve(), Path(attempt_root).resolve()
    pending = sorted(path for path in checkpoint_root.glob("tmp_step_*") if path.is_dir())
    if not pending:
        return []
    destination = attempt_root / "abandoned_checkpoints"
    destination.mkdir(parents=True, exist_ok=False)
    manifest_path = attempt_root / "abandoned_checkpoints.json"
    rows = [
        {
            "source": str(path),
            "destination": str(destination / path.name),
            "reason": "interrupted native save",
            "status": "planned",
        }
        for path in pending
    ]
    manifest = {"schema_version": 1, "directories": rows}
    write_json(manifest_path, manifest)
    for row in rows:
        Path(row["source"]).rename(row["destination"])
        row["status"] = "preserved"
        write_json(manifest_path, manifest)
    return rows


class CheckpointAudit:
    """Capture each save before the native manager publishes its directory.

    Enter before the checkpointer in a shared ``with`` statement so the native
    manager flushes background saves before this observer is removed. State is
    captured synchronously at begin_finalization, while the learner still holds
    the just-saved weights. The background callback only hashes completed files;
    it never reads the learner or controller RNG after training has continued.
    """

    def __init__(self, checkpointer, learner_receipts, *, expected_ranks=32):
        self.checkpointer = checkpointer
        self.learner_receipts = learner_receipts
        self.expected_ranks = expected_ranks
        self.original = None

    def __enter__(self):
        if self.original is not None:
            raise RuntimeError("Checkpoint audit is already active")
        self.original = self.checkpointer.begin_finalization
        self.checkpointer.begin_finalization = self._begin_finalization
        return self

    def __exit__(self, kind, error, traceback):
        self.checkpointer.begin_finalization = self.original
        self.original = None

    def _begin_finalization(self, checkpoint_path, wait_fn=None):
        import torch

        from .qualification import checkpoint_files

        path = Path(checkpoint_path)
        names = ("learner_receipt.json", "controller_rng.pt", "checkpoint_files.json")
        if not path.is_dir() or any((path / name).exists() for name in names):
            raise RuntimeError("Checkpoint audit requires a fresh native temporary directory")
        rows = self.learner_receipts()
        if (
            len(rows) != self.expected_ranks
            or any(type(row.get("rank")) is not int for row in rows)
            or {row["rank"] for row in rows} != set(range(self.expected_ranks))
        ):
            raise RuntimeError("Checkpoint audit requires every configured learner rank")
        rng = controller_rng_state()
        write_json(path / "learner_receipt.json", sorted(rows, key=lambda row: row["rank"]))
        torch.save(rng, path / "controller_rng.pt")

        def completed_files():
            if wait_fn is not None:
                wait_fn()
            # The native manager runs this before its atomic tmp_step_N rename.
            # A failed writer or inventory leaves the unpublished directory intact.
            write_json(path / "checkpoint_files.json", checkpoint_files(path))

        return self.original(checkpoint_path, wait_fn=completed_files)
