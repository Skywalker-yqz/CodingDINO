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
"""Verify exported MTP tensors are present and updated from pretraining."""

import argparse
import hashlib
import json
from pathlib import Path

from export_audit import tensor_inventory


def tensor_sha256(tensor):
    remaining = tensor["data_offsets"][1] - tensor["data_offsets"][0]
    digest = hashlib.sha256()
    with tensor["path"].open("rb") as stream:
        stream.seek(tensor["start"])
        while remaining:
            chunk = stream.read(min(8 * 1024**2, remaining))
            if not chunk:
                raise ValueError("Inference tensor ended before its declared size")
            digest.update(chunk)
            remaining -= len(chunk)
    return digest.hexdigest()


def audit(original, exported, *, expect_updated=True):
    before, after = tensor_inventory(original), tensor_inventory(exported)
    if set(before) != set(after):
        raise ValueError("Export must retain every original model tensor")
    mtp = sorted(name for name in before if name.startswith("mtp."))
    if not mtp:
        raise ValueError("Original model has no native MTP tensors")
    checks, casts = [], []
    for name in mtp:
        left, right = before[name], after[name]
        if left["shape"] != right["shape"]:
            raise ValueError("Export changed MTP shape: " + name)
        if left["dtype"] != right["dtype"]:
            casts.append(name)
            continue  # A format conversion does not prove an optimizer update.
        first, second = tensor_sha256(left), tensor_sha256(right)
        checks.append(
            dict(
                name=name,
                original_sha256=first,
                trained_sha256=second,
                changed=first != second,
                dtype=left["dtype"],
            )
        )
    changed = [row["name"] for row in checks if row["changed"]]
    if expect_updated and not changed:
        raise ValueError("No trained MTP weight change found in the export")
    if not expect_updated and (changed or casts):
        raise ValueError("Disabled MTP must remain byte-identical to pretraining")
    return dict(
        passed=True,
        original=str(original),
        exported=str(exported),
        native_mtp_tensors=len(mtp),
        changed_mtp_tensors=changed,
        expected_updated=expect_updated,
        checks=checks,
        dtype_changes_excluded_from_update_evidence=casts,
        scope="Full SHA256 of each same-dtype MTP tensor; no sampled windows",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--exported", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.original, args.exported)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "checks"}))


if __name__ == "__main__":
    main()
