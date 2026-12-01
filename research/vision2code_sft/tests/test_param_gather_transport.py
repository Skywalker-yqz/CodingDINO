import os,tempfile,unittest
from pathlib import Path
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from param_gather_transport import bounded_gather,serialized_context


def worker(rank,path):
    dist.init_process_group('gloo',init_method='file://'+path,rank=rank,world_size=3)
    os.environ['V2C_PARAM_GATHER_MAX_OUTPUT_BYTES']='120'
    for dtype in (torch.float32,torch.bfloat16):
        for count in (1,97,240):
            out=torch.zeros((3,count),dtype=dtype)
            local=out[rank];local.copy_(torch.arange(count,dtype=dtype)+rank)
            bounded_gather(out.view(-1),local)
            for r in range(3):torch.testing.assert_close(out[r],torch.arange(count,dtype=dtype)+r,rtol=0,atol=0)
    dist.destroy_process_group()


class GatherTests(unittest.TestCase):
    def test_real_rank_order_alias_tail_dtype(self):
        with tempfile.TemporaryDirectory()as d:mp.spawn(worker,args=(str(Path(d)/'rendezvous'),),nprocs=3,join=True)
    def test_no_async_admission(self):
        with self.assertRaises(ValueError):
            with serialized_context(async_ops=True):pass
        with self.assertRaises(ValueError):bounded_gather(torch.zeros(2),torch.zeros(1),async_op=True)
    def test_upstream_adapter(self):
        from param_gather_transport import install
        a=install();b=install();self.assertEqual(a,b);self.assertEqual(a['arithmetic'],'rank-ordered byte-exact copies; no reduction')

if __name__=='__main__':unittest.main()
