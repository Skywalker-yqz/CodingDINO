from types import SimpleNamespace
import unittest
from sync_schedule import bucket_layout, defer_gradient_sync


class Shape:
    def __init__(self, n): self.n = n
    def numel(self): return self.n


class Model:
    def __init__(self):
        cfg = SimpleNamespace(use_distributed_optimizer=True, overlap_grad_reduce=True, overlap_param_gather=True)
        model_cfg = SimpleNamespace(grad_sync_func=object(), no_sync_func=object(), param_sync_func=object())
        self.parts = [SimpleNamespace(ddp_config=cfg, config=model_cfg, buffers=[SimpleNamespace(
            grad_data=Shape(120), buckets=[SimpleNamespace(grad_data=Shape(40)) for _ in range(3)])]) for _ in range(2)]
    def modules(self): return iter(self.parts)
    def named_modules(self): return iter((str(i), x) for i, x in enumerate(self.parts))


class SyncScheduleTests(unittest.TestCase):
    def test_optimizer_geometry_and_gather_preserved(self):
        model = Model(); before = bucket_layout(model)
        gather = model.parts[0].config.param_sync_func
        proof = defer_gradient_sync(model)
        self.assertEqual(bucket_layout(model), before)
        self.assertTrue(proof['constructor_bucket_geometry_preserved'])
        self.assertEqual(proof['native_ddp_configurations'], 1)
        self.assertFalse(model.parts[0].ddp_config.overlap_grad_reduce)
        self.assertTrue(model.parts[0].ddp_config.overlap_param_gather)
        self.assertIsNone(model.parts[0].config.grad_sync_func)
        self.assertIsNone(model.parts[0].config.no_sync_func)
        self.assertIs(model.parts[0].config.param_sync_func, gather)

    def test_missing_ddp_rejected(self):
        model = Model(); model.parts = []
        with self.assertRaises(ValueError): defer_gradient_sync(model)


if __name__ == '__main__': unittest.main()
