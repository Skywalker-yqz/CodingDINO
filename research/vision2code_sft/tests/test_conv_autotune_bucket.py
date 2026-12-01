import unittest
from conv_autotune_bucket import BucketedKernel, validate_unused_nb


class Tests(unittest.TestCase):
    def test_refuses_kernel_using_key(self):
        source = ('def causal_conv1d_fwd_kernel(NB):\n return 1\n'
                  'def causal_conv1d_bwd_kernel(NB):\n return 2\n')
        validate_unused_nb(source)
        with self.assertRaises(ValueError):
            validate_unused_nb(source.replace('return 1', 'return NB'))

    def test_preserves_launch_inputs(self):
        calls = []
        class Fake:
            def __getitem__(self, grid):
                return lambda *a, **k: calls.append((grid, a, k))
        wrapper = BucketedKernel(Fake(), 'test')
        grid, tensor = object(), object()
        for nb in (31, 32, 33, 64, 65):
            wrapper[grid](tensor, NB=nb, T=31237, stride_x_t=6144)
        self.assertEqual([c[2]['NB'] for c in calls], [32, 32, 64, 64, 128])
        self.assertTrue(all(c[0] is grid and c[1][0] is tensor
                            and c[2]['T'] == 31237
                            and c[2]['stride_x_t'] == 6144 for c in calls))
        with self.assertRaises(ValueError):
            wrapper[grid](tensor, NB=0)


if __name__ == '__main__':
    unittest.main()
