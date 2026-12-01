import gc
import unittest
import torch
from sequence_metadata import SequenceMetadata


class MetadataTests(unittest.TestCase):
    def test_reuse_and_mutation(self):
        c = SequenceMetadata()
        t = torch.tensor([0, 16, 32], dtype=torch.int32)
        self.assertIs(c.resolve(t, None, 32, 'test', 2), t)
        self.assertIs(c.resolve(t, None, 32, 'test', 2), t)
        self.assertEqual((c.downloads, c.hits), (1, 1))
        t[-1] = 34
        self.assertEqual(c.bounds(t), (0, 16, 34))
        self.assertEqual(c.downloads, 2)
        with self.assertRaises(ValueError): c.resolve(t, None, 32, 'test', 2)

    def test_alignment_and_invalid(self):
        c = SequenceMetadata()
        with self.assertRaises(ValueError): c.resolve(None, torch.tensor([0, 3]), 3, 'test', 2)
        with self.assertRaises(ValueError): c.bounds(torch.tensor([0., 1.]))
        with self.assertRaises(ValueError): c.bounds(torch.tensor([0, 3, 2]))

    def test_bounded_weak_references(self):
        c = SequenceMetadata(2)
        ts = [torch.tensor([0, i]) for i in range(1, 4)]
        for t in ts: c.bounds(t)
        self.assertEqual(len(c.rows), 2)
        ref = c.rows[id(ts[-1])][0]
        del t
        ts.clear()
        gc.collect()
        self.assertIsNone(ref())


if __name__ == '__main__': unittest.main()
