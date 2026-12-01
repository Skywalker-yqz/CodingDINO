"""Keep concurrent compiler writers isolated on shared storage, independent of driver env.

Ray propagates the driver's environment to remote actors. Derive the host and
process at the actual actor, rather than trusting a head-host cache pathname.
No compiler option, arithmetic kernel, or Graph mode is changed here.
"""
import json
import os
import re
import socket
from pathlib import Path


def configure(role):
    if not re.fullmatch('[a-zA-Z0-9_-]+',role):raise ValueError('Invalid cache role')
    base=Path(os.environ['BLENDER_COMPILER_CACHE_ROOT']).absolute()
    run=Path(os.environ['BLENDER_CLOSURE_RUN_DIR']).absolute()
    if not base.is_relative_to(run) or not base.is_relative_to(Path('/shared_storage')):
        raise ValueError('Compiler artifacts must remain in the run shared storage directory')
    root=base/socket.gethostname()/role/str(os.getpid())
    bindings={key:str(root/name) for key,name in (
        ('TRITON_CACHE_DIR','triton'),('TORCHINDUCTOR_CACHE_DIR','inductor'),
        ('VLLM_CACHE_ROOT','vllm'))}
    for key,value in bindings.items():
        Path(value).mkdir(parents=True,exist_ok=True);os.environ[key]=value
    receipt=dict(host=socket.gethostname(),pid=os.getpid(),role=role,bindings=bindings)
    target=root/'binding.json';target.write_text(json.dumps(receipt,indent=2))
    return receipt
