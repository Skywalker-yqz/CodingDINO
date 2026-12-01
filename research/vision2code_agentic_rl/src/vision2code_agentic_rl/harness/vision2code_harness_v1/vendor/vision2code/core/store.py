from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any

from .types import Artifact, Blob, Strict


def canonical(value: Any) -> bytes:
    if isinstance(value, Strict):
        value = value.model_dump(mode="json")
    def model(obj):
        if isinstance(obj, Strict):return obj.model_dump(mode="json")
        raise TypeError(type(obj).__name__)
    return json.dumps(value, default=model, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def digest(value: Any) -> str:
    return hashlib.sha256(canonical(value)).hexdigest()


def atomic(path: Path, data: bytes):
    """Replace atomically, retrying a lost temporary name on a shared filesystem.

    A committed destination with identical bytes is already success. Never
    discard a previous destination or leave partially written data in its place.
    """
    import time
    path.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(4):
        fd, name = tempfile.mkstemp(prefix=".pending-", dir=path.parent)
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(data)
                f.flush()
                os.fsync(f.fileno())
            os.replace(name, path)
            return
        except FileNotFoundError:
            try:
                if path.read_bytes() == data:return
            except FileNotFoundError:pass
            if attempt == 3:raise
            time.sleep(0.05 * 2**attempt)
        finally:
            try:os.unlink(name)
            except FileNotFoundError:pass


class Store:
    """Content-addressed immutable objects. No stored path can point outside this root."""

    def __init__(self, root: Path):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def path(self, blob: Blob) -> Path:
        return self.root / "objects" / blob.sha256[:2] / blob.sha256

    def put(self, data: bytes, media_type="application/octet-stream") -> Blob:
        blob = Blob(sha256=hashlib.sha256(data).hexdigest(), size=len(data), media_type=media_type)
        path = self.path(blob)
        if path.exists():
            self.read(blob)
        else:
            atomic(path, data)
        return blob

    def read(self, blob: Blob) -> bytes:
        p = self.path(blob)
        if p.is_symlink() or not p.resolve().is_relative_to(self.root):
            raise ValueError("Object path escapes store")
        data = p.read_bytes()
        if len(data) != blob.size or hashlib.sha256(data).hexdigest() != blob.sha256:
            raise ValueError("Stored object identity differs")
        return data

    def put_json(self, value: Any) -> Blob:
        return self.put(canonical(value), "application/json")

    def json(self, blob: Blob, cls=None):
        value = json.loads(self.read(blob))
        return cls.model_validate(value) if cls else value

    def artifact(self, task_type, entrypoint, files, assets=None, dialect="native", dependencies=None):
        source = {p: self.put(v.encode() if isinstance(v, str) else v) for p, v in files.items()}
        a = Artifact(task_type=task_type, entrypoint=entrypoint, files=source, assets=assets or {},
                     dialect=dialect, dependencies=dependencies or {})
        return self.put_json(a)

    def verify_artifact(self, ref: Blob, task_type=None) -> Artifact:
        a = self.json(ref, Artifact)
        if task_type is not None and a.task_type != task_type:
            raise ValueError("Task type differs from artifact")
        for b in [*a.files.values(), *a.assets.values()]:
            self.read(b)
        return a

    def cache_get(self, namespace: str, key: str):
        path = self.root / "cache" / namespace / (key + ".json")
        if not path.exists():
            return None
        ref = Blob.model_validate_json(path.read_bytes())
        self.read(ref)
        return ref

    def cache_put(self, namespace: str, key: str, value):
        ref = value if isinstance(value, Blob) else self.put_json(value)
        atomic(self.root / "cache" / namespace / (key + ".json"), canonical(ref))
        return ref
