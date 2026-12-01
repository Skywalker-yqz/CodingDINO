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

"""Resolve task-owned media without following mutable source-directory aliases."""

import re
from pathlib import Path


def media_object_path(root: Path, source: Path, sha256: str) -> Path:
    """Keep the original media suffix while binding the filename to its digest."""
    if re.fullmatch(r"[0-9a-f]{64}", sha256) is None:
        raise ValueError("Pinned input media requires a lowercase SHA256 digest")
    root = root.resolve()
    path = root / "objects" / sha256[:2] / (sha256 + source.suffix.lower())
    if path.is_symlink() or not path.resolve().is_relative_to(root):
        raise ValueError("Pinned input media path escapes its snapshot")
    return path
