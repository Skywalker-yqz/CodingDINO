import unittest
from types import SimpleNamespace
from unittest.mock import patch
import torch
import efficient_nll
from nemo_rl.distributed import model_utils


class EfficientNLLTests(unittest.TestCase):
    def test_native_backward_exact(self):
        native = model_utils.ChunkedDistributedLogprob.backward
        generator = torch.Generator().manual_seed(619)
        def single_rank_softmax(logits, group=None):
            return torch.log_softmax(logits, -1)
        for dtype in (torch.float32, torch.bfloat16):
            for chunk in (1, 512, 4096):
                z = torch.randn((2, 1027, 128), dtype=dtype, generator=generator)
                target = torch.randint(0, 512, (2, 1027), generator=generator)
                mask = (target < 128) | (target >= 256)
                mapped = (target-128).masked_fill(mask, 0)
                grad = torch.randn((2, 1027), generator=generator)
                grad[:, ::3] = 0
                ctx = SimpleNamespace(saved_tensors=(z, mask, mapped), chunk_size=chunk, tp_group=None)
                with patch.object(model_utils, '_compute_distributed_log_softmax', single_rank_softmax):
                    expected = native(ctx, grad)[0]
                    actual = efficient_nll.backward(ctx, grad)[0]
                self.assertTrue(torch.equal(expected, actual), (dtype, chunk))
                self.assertEqual(actual.dtype, dtype)


if __name__ == '__main__': unittest.main()
