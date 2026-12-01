"""A copied or merely recast pretrained head is not a trained MTP export."""

import json
import struct
import tempfile
import unittest
from pathlib import Path

from audit_trained_mtp import audit


def checkpoint(root, values, dtype="F32"):
    root.mkdir()
    tensors = {"model.weight": ("F32", [1.0, 2.0]), "mtp.fc.weight": (dtype, values)}
    header, payload = {}, bytearray()
    for name, (kind, numbers) in tensors.items():
        start = len(payload)
        payload.extend(
            struct.pack("<" + ("f" if kind == "F32" else "e") * len(numbers), *numbers)
        )
        header[name] = dict(
            dtype=kind, shape=[len(numbers)], data_offsets=[start, len(payload)]
        )
    encoded = json.dumps(header).encode()
    encoded += b" " * (-len(encoded) % 8)
    (root / "model.safetensors").write_bytes(
        struct.pack("<Q", len(encoded)) + encoded + payload
    )


class TrainedMTPAuditTest(unittest.TestCase):
    def test_actual_mtp_update_is_required(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            checkpoint(root / "original", [1.0, 2.0])
            checkpoint(root / "copied", [1.0, 2.0])
            checkpoint(root / "trained", [1.0, 3.0])
            with self.assertRaisesRegex(ValueError, "No trained MTP"):
                audit(root / "original", root / "copied")
            result = audit(root / "original", root / "trained")
            self.assertEqual(result["changed_mtp_tensors"], ["mtp.fc.weight"])

    def test_dtype_cast_alone_is_not_an_update(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            checkpoint(root / "original", [1.0, 2.0])
            checkpoint(root / "cast", [1.0, 2.0], "F16")
            with self.assertRaisesRegex(ValueError, "No trained MTP"):
                audit(root / "original", root / "cast")

    def test_disabled_mtp_must_remain_exact(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            checkpoint(root / "original", [1.0, 2.0])
            checkpoint(root / "copied", [1.0, 2.0])
            checkpoint(root / "changed", [1.0, 3.0])
            result = audit(root / "original", root / "copied", expect_updated=False)
            self.assertTrue(result["passed"])
            self.assertEqual(result["changed_mtp_tensors"], [])
            with self.assertRaisesRegex(ValueError, "byte-identical"):
                audit(root / "original", root / "changed", expect_updated=False)


if __name__ == "__main__":
    unittest.main()
