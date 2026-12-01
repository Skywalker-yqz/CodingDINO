"""Opt-in rendezvous/device validation before NeMo's unchanged communicator init."""
import os; import json; import socket; import time
from pathlib import Path

def install():
    import torch
    from datetime import timedelta
    from nemo_rl.distributed.stateless_process_group import StatelessProcessGroup
    if getattr(StatelessProcessGroup,'_blender_init_audited',False):return
    api=os.environ.get('BLENDER_REFIT_INIT_API','scalable')
    if api not in ('scalable','classic'):raise ValueError('Unknown refit API: '+api)
    if api=='classic':
        from img2blender.rl.sdk22.shared.ppu_refit_communicator import install as install_classic
        install_classic()
    original=StatelessProcessGroup.init_nccl_communicator
    def audited(self,device,*,peer='nemo'):
        out=Path(os.environ['BLENDER_REFIT_AUDIT_DIR']);out.mkdir(parents=True,exist_ok=True)
        with torch.cuda.device(device):
            current=torch.cuda.current_device();props=torch.cuda.get_device_properties(current)
            free,total=torch.cuda.mem_get_info()
            libs=sorted({line.split()[-1] for line in Path('/proc/self/maps').read_text().splitlines()
                         if any(s in line.lower() for s in ('libnccl','libpccl','libaccl'))})
            record={'init_api':api,'rank':self.rank,'world_size':self.world_size,'host':socket.gethostname(),
                'pid':os.getpid(),'device_argument':str(device),'current_device':current,
                'visible_devices':os.environ.get('CUDA_VISIBLE_DEVICES'),'uuid':str(getattr(props,'uuid','')),
                'free':free,'total':total,'allocated':torch.cuda.memory_allocated(),
                'reserved':torch.cuda.memory_reserved(),'communication_libraries':libs,'peer':peer,
                'stream':int(torch.cuda.current_stream().cuda_stream),
                'stream_capturing':torch.cuda.is_current_stream_capturing(),
                'communication_environment':{k:v for k,v in os.environ.items() if k.startswith(('NCCL_','PCCL_','ACCL_'))}}
            path=out/f'rank{self.rank}_{os.getpid()}.json';path.write_text(json.dumps(record,indent=2))
            store=self.tcp_store
            if store.add(f'blender_rank_count/{self.rank}',1)!=1:
                raise RuntimeError(f'Duplicate refit rank {self.rank}; refusing communicator initialization')
            store.set(f'blender_rank_info/{self.rank}',json.dumps(record))
            keys=[f'blender_rank_info/{r}' for r in range(self.world_size)]
            store.wait(keys,timedelta(seconds=90))
            records=[json.loads(store.get(key)) for key in keys]
            devices=[(r['host'],r['uuid']) for r in records]
            if any(not r['uuid'] for r in records):raise RuntimeError('Cannot verify physical GPU identity')
            if len(set(devices))!=self.world_size:
                raise RuntimeError('Duplicate physical GPU in refit communicator: '+json.dumps(records))
            if self.rank==0:(out/'rendezvous.json').write_text(json.dumps(records,indent=2))
            if os.environ.get('BLENDER_REFIT_REQUIRE_UNIFORM_ENV')=='1':
                keys=('NCCL_LAUNCH_MODE','NCCL_COLLNET_ENABLE','NCCL_NVLS_ENABLE','NCCL_P2P_NET_DISABLE','NCCL_MIN_NCHANNELS','NCCL_MAX_NCHANNELS','NCCL_PROTO','NCCL_ALGO','NCCL_NTHREADS','NCCL_SOCKET_NTHREADS')
                profiles={tuple(r['communication_environment'].get(k) for k in keys) for r in records}
                if len(profiles)!=1:raise RuntimeError('Refit ranks have divergent NCCL initialization profiles')
            begin=time.monotonic()
            try:
                result=original(self,device,peer=peer)
                record.update(init_passed=True,init_seconds=time.monotonic()-begin)
                return result
            except BaseException as e:
                record.update(init_passed=False,error=repr(e),init_seconds=time.monotonic()-begin)
                raise
            finally:path.write_text(json.dumps(record,indent=2))
    StatelessProcessGroup.init_nccl_communicator=audited
    StatelessProcessGroup._blender_init_audited=True
