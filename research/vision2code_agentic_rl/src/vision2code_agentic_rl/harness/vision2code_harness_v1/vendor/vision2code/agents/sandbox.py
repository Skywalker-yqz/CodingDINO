"""Persistent native-agent jail. Uses the existing network-denying policy unchanged."""
import json
import asyncio
from contextlib import asynccontextmanager
import os
import resource
import shutil
import subprocess
import signal
import sys
from pathlib import Path

from ..runtime import jail_runtime


def prepare(base, files, assets, state_dir=None):
    root, lease = jail_runtime.make_jail(Path(base))
    try:
        uid = lease.uid
        (root/'etc').mkdir(exist_ok=True)
        passwd=root/'etc/passwd'
        if passwd.exists():passwd.unlink()
        passwd.write_text(f'agent:x:{uid}:{uid}:Agent:/agent_state:/bin/bash\n')
        passwd.chmod(0o444)
        for name in ['work', 'inputs', 'agent_state']:
            p=root/name;p.mkdir();p.chmod(0o700);os.chown(p,uid,uid)
        (root/'inputs').chmod(0o755);os.chown(root/'inputs',0,0)
        for name,data in files.items():
            p=root/'work'/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(data);os.chown(p,uid,uid)
        for name,data in assets.items():
            p=root/'inputs'/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(data);p.chmod(0o444)
        if state_dir and Path(state_dir).exists():
            if any(p.is_symlink() for p in Path(state_dir).rglob('*')):raise ValueError('Native state symlinks require explicit reconciliation')
            shutil.copytree(state_dir,root/'agent_state',dirs_exist_ok=True,symlinks=True)
            for p in (root/'agent_state').rglob('*'):
                if p.is_symlink():raise ValueError('Agent state symlinks are not accepted')
                os.chown(p,uid,uid)
        for p in (root/'work').rglob('*'):
            if p.is_dir():os.chown(p,uid,uid)
        return root,lease
    except BaseException:
        lease.release()
        raise


@asynccontextmanager
async def prepared(base, files, assets, state_dir=None):
    async def finish(task):
        # Repeated cancellation cannot abandon a to_thread identity allocation
        # or its cleanup, since cancelling its await does not stop the thread.
        cancelled=False
        while not task.done():
            try:await asyncio.shield(task)
            except asyncio.CancelledError:cancelled=True
        return task.result(),cancelled
    pending=asyncio.create_task(asyncio.to_thread(prepare,base,files,assets,state_dir))
    try:
        root,lease=await asyncio.shield(pending)
    except asyncio.CancelledError:
        (root,lease),_=await finish(pending)
        await finish(asyncio.create_task(asyncio.to_thread(lease.release)))
        raise
    try:
        yield root,lease
    finally:
        _,cancelled=await finish(asyncio.create_task(asyncio.to_thread(lease.release)))
        if cancelled:raise asyncio.CancelledError


def child(root,uid,fd,command,config):
    import ctypes
    lib,ctx=jail_runtime.filter_syscalls()
    libc=ctypes.CDLL(None,use_errno=True)
    os.chdir(root);os.chroot('.');os.chdir('/work')
    os.setgroups([]);os.setgid(uid);os.setuid(uid)
    if libc.prctl(38,1,0,0,0):raise RuntimeError('no_new_privs failed')
    resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    resource.setrlimit(resource.RLIMIT_NOFILE,(1024,1024))
    resource.setrlimit(resource.RLIMIT_NPROC,(256,256))
    resource.setrlimit(resource.RLIMIT_FSIZE,(128*1024*1024,128*1024*1024))
    for other in range(3,1024):
        if other!=fd:
            try:os.close(other)
            except OSError:pass
    os.set_inheritable(fd,True)
    if lib.seccomp_load(ctx):raise RuntimeError('seccomp_load failed')
    lib.seccomp_release(ctx)
    env=dict(PATH='/opt/node/bin:/usr/bin',HOME='/agent_state',TMPDIR='/tmp',LANG='C.UTF-8',
             PYTHONPATH='/opt/workers:/opt/mini_swe/src:/extra-packages:/python-packages',
             VISION2CODE_RPC_FD=str(fd),VISION2CODE_INIT='/agent_state/init.json',
             LITELLM_LOCAL_MODEL_COST_MAP='True',PYTHONDONTWRITEBYTECODE='1',
             OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    for key in config.get('environment',{}):
        if any(part in key.upper() for part in ('KEY','TOKEN','SECRET','PASSWORD','AUTH')) or key.startswith('VISION2CODE_'):raise ValueError('Credential or transport environment override is forbidden')
    env.update(config.get('environment',{}))
    os.execve(command[0],command,env)


if __name__=='__main__':
    root,uid,fd,config_path=sys.argv[1:]
    config=json.loads(Path(config_path).read_text())
    child(root,int(uid),int(fd),config['command'],config)


def kill_uid(uid):
    # Private kernel UID also covers descendants that created a new process group.
    for p in Path('/proc').glob('[0-9]*/status'):
        try:
            fields=dict(line.split(':',1) for line in p.read_text().splitlines() if ':' in line)
            if int(fields['Uid'].split()[0])==uid:os.kill(int(p.parent.name),signal.SIGKILL)
        except (OSError,KeyError,ValueError):pass


def uid_rss(uid):
    total=0
    for p in Path('/proc').glob('[0-9]*/status'):
        try:
            fields=dict(line.split(':',1) for line in p.read_text().splitlines() if ':' in line)
            if int(fields['Uid'].split()[0])==uid:total+=int(fields.get('VmRSS','0').split()[0])*1024
        except (OSError,KeyError,ValueError):pass
    return total
