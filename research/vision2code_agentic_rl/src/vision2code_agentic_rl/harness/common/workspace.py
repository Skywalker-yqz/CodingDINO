# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Episode-owned files; no shared cwd or shared tool state."""

import hashlib
import os
import tempfile
import uuid
from dataclasses import dataclass
from pathlib import Path

from PIL import Image


def atomic_write(path: Path, data: bytes) -> None:
    """Commit a complete file with an atomic rename on its own filesystem."""
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=".svg-write-", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(data)
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


@dataclass(frozen=True)
class EpisodeWorkspace:
    root: Path
    target_path: Path

    @classmethod
    def create(
        cls,
        base: Path,
        *,
        run_id: str,
        sample_id: str,
        rollout_id: str,
        target: Image.Image,
    ) -> "EpisodeWorkspace":
        # Hash untrusted identifiers instead of treating them as path components.
        components = [
            hashlib.sha256(value.encode()).hexdigest()[:24]
            for value in (run_id, sample_id, rollout_id)
        ]
        root = base.joinpath(*components, uuid.uuid4().hex)
        root.mkdir(parents=True, exist_ok=False)
        target_path = root / "target.png"
        target.convert("RGB").save(target_path)
        target_path.chmod(0o444)
        return cls(root=root.resolve(), target_path=target_path.resolve())

    def resolve(self, file_path: str, *, writable: bool) -> Path:
        """Resolve relative/absolute paths and reject traversal and symlink escapes."""
        path = Path(file_path)
        if any(len(part.encode()) > 255 for part in path.parts):
            raise ValueError("A file path component exceeds the filesystem name limit")
        full_path = path if path.is_absolute() else self.root / path
        if len(str(full_path).encode()) > 4095:
            raise ValueError("File path exceeds the filesystem path limit")
        path = full_path.resolve()
        if not path.is_relative_to(self.root) or path == self.root:
            raise ValueError("File path must stay inside this episode's workspace")
        if writable and path == self.target_path:
            raise ValueError("The target image is read-only")
        if writable and path.suffix.lower() != ".svg":
            raise ValueError("write/edit may only change SVG files")
        return path
