"""Fail closed on overlapping physical GPU use before starting a private Ray cluster."""
import fcntl,json,os
from pathlib import Path
import pynvml

def acquire(expected,output):
    pynvml.nvmlInit();visible=os.environ.get('CUDA_VISIBLE_DEVICES','')
    ids=visible.split(',') if visible else list(map(str,range(pynvml.nvmlDeviceGetCount())))
    if len(ids)!=expected:raise RuntimeError(f'GPU allocation count {len(ids)} != requested {expected}')
    held=[];audit=[]
    try:
        for value in ids:
            handle=pynvml.nvmlDeviceGetHandleByIndex(int(value)) if value.isdigit() else pynvml.nvmlDeviceGetHandleByUUID(value)
            uuid=pynvml.nvmlDeviceGetUUID(handle)
            if isinstance(uuid,bytes):uuid=uuid.decode()
            lock=open('/tmp/blender-native-exclusive-'+uuid+'.lock','a+')
            held.append(lock);fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
            processes=pynvml.nvmlDeviceGetComputeRunningProcesses(handle)
            occupants=[{'pid':p.pid,'bytes':p.usedGpuMemory} for p in processes if p.pid!=os.getpid() and p.usedGpuMemory is not None and p.usedGpuMemory>256*1024*1024]
            audit.append({'uuid':uuid,'visible_id':value,'model_processes':occupants})
            if occupants:raise RuntimeError(f'GPU {uuid} already has model processes: {occupants}')
        Path(output).write_text(json.dumps({'passed':True,'gpus':audit,'pid':os.getpid()},indent=2))
        return held
    except Exception as exc:
        Path(output).write_text(json.dumps({'passed':False,'gpus':audit,'error':str(exc)},indent=2))
        for lock in held:lock.close()
        raise
