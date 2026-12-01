"""Pixel transport preserves values and row ordering across shards and caches."""

import hashlib
import json
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import torch
from local_vision import NodeVisionCache, reference_datum

from nemo_rl.data.multimodal_utils import PackedTensor


class LocalVisionTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.pixels = [
            torch.arange(12, dtype=torch.float32).reshape(3, 4),
            torch.ones(2, 4),
        ]
        self.saved = []
        rows = {}
        for index, pixels in enumerate(self.pixels):
            item = dict(
                input_ids=torch.arange(8),
                token_loss_mask=torch.tensor([0, 0, 1, 1, 0, 1, 0, 1]),
                image_grid_thw=torch.tensor([[1, 2, 2]]),
                source_task="svg",
                pixel_values_sha256=hashlib.sha256(
                    pixels.numpy().tobytes()
                ).hexdigest(),
                fixture_index=index,
                mm_token_type_ids=torch.zeros(1, 8, dtype=torch.int64),
            )
            path = self.root / f"{index}.pt"
            torch.save(item, path)
            rows[str(index)] = dict(
                file=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest()
            )
            self.saved.append(item)
        self.manifest = self.root / "manifest.json"
        self.manifest.write_text(
            json.dumps(dict(rows=rows, order=["0", "1"] * 96, batch_size=64))
        )
        self.sha = hashlib.sha256(self.manifest.read_bytes()).hexdigest()

    def cache(self) -> NodeVisionCache:
        return NodeVisionCache(self.manifest, self.root / "cache", self.sha)

    def fake_datum(self, saved, processor, index):
        return dict(
            message_log=[
                dict(pixel_values=PackedTensor(self.pixels[saved["fixture_index"]], 0))
            ]
        )

    def test_shard_reordering_and_duplicate_rows_are_exact(self) -> None:
        entries = [
            reference_datum(s, i, 1.0)["message_log"][0]
            for i, s in enumerate(self.saved)
        ]
        for entry, saved in zip(entries, self.saved):
            self.assertTrue(
                torch.equal(entry["token_loss_mask"], saved["token_loss_mask"])
            )
            self.assertTrue(torch.equal(entry["token_ids"], saved["input_ids"]))
            self.assertEqual(entry["mm_token_type_ids"].shape, (8,))
            self.assertTrue(
                torch.equal(
                    entry["mm_token_type_ids"], saved["mm_token_type_ids"].reshape(-1)
                )
            )
        packed = PackedTensor.concat([e["pixel_values"] for e in entries]).slice(
            [1, 0, 1]
        )
        batch = dict(pixel_values=packed)
        with (
            patch("codec.processor", return_value=object()),
            patch("codec.datum", side_effect=self.fake_datum),
        ):
            self.cache().materialize(batch)
        self.assertTrue(
            torch.equal(
                batch["pixel_values"].as_tensor(),
                torch.cat([self.pixels[1], self.pixels[0], self.pixels[1]]),
            )
        )

    def test_competing_readers_share_one_producer(self) -> None:
        caches = [self.cache(), self.cache()]
        with (
            patch("codec.processor", return_value=object()),
            patch("codec.datum", side_effect=self.fake_datum) as build,
        ):
            with ThreadPoolExecutor(2) as pool:
                pixels = list(pool.map(lambda cache: cache._pixels(0), caches))
        self.assertEqual(build.call_count, 1)
        self.assertTrue(all(torch.equal(p, self.pixels[0]) for p in pixels))

    def test_pruning_keeps_only_two_batch_directories(self) -> None:
        cache = self.cache()
        with (
            patch("codec.processor", return_value=object()),
            patch("codec.datum", side_effect=self.fake_datum),
        ):
            for index in [0, 64, 128]:
                cache.materialize(
                    dict(pixel_values=PackedTensor(torch.tensor([[index]]), 0))
                )
        self.assertEqual(
            sorted(p.name for p in cache.cache.glob("batch_*")),
            ["batch_000001", "batch_000002"],
        )

    def test_changed_source_and_invalid_refs_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "manifest"):
            NodeVisionCache(self.manifest, self.root / "invalid", "wrong")
        cache = self.cache()
        with self.assertRaisesRegex(ValueError, "references"):
            cache.materialize(dict(pixel_values=PackedTensor(torch.ones(1, 1), 0)))
        (self.root / "0.pt").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "record changed"):
            cache._pixels(0)


if __name__ == "__main__":
    unittest.main()
