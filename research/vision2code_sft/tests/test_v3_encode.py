"""Stable source coverage and final zero-loss padding for arbitrary cohorts."""
import unittest
from v3_encode import shuffled_order


class V3BatchOrderTests(unittest.TestCase):
    def test_shuffle_covers_all_real_rows_before_padding(self):
        rows = {str(i): {'sequence_tokens': i * 10} for i in range(130)}
        order, padding = shuffled_order(rows, 64, 42)
        self.assertEqual(len(order), 192)
        self.assertEqual(padding, 62)
        self.assertEqual(len(set(order[:130])), 130)
        self.assertEqual(set(order[:130]), set(rows))
        self.assertEqual(set(order[130:]), {'0'})
        self.assertEqual((order, padding), shuffled_order(rows, 64, 42))

    def test_whole_batches_do_not_create_fake_padding(self):
        rows = {str(i): {'sequence_tokens': i} for i in range(128)}
        order, padding = shuffled_order(rows, 64, 42)
        self.assertEqual(padding, 0)
        self.assertEqual(len(order), 128)
        self.assertEqual(set(order), set(rows))


if __name__ == '__main__':
    unittest.main()
