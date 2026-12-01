"""Private reusable chroots and one host-process census per executor process.

Only immutable root-owned runtime files are reused. The writable /tmp is replaced
between leases after all processes of the unique UID are confirmed dead. No host
mounts, credentials, network, or other samples are introduced into a chroot.
"""
import hashlib
import atexit
import json
import os
from pathlib import Path
import secrets
import shutil
import signal
import stat
import tempfile
import threading
import time


class ProcessCensus:
    def __init__(self, proc=Path('/proc'), interval=.15):
        self.proc=Path(proc);self.interval=interval;self.condition=threading.Condition()
        self.rows={};self.generation=0;self.scans=0;self.error=None
        self.thread=threading.Thread(target=self._loop,daemon=True,name='v2c-process-census');self.thread.start()

    def _scan(self):
        rows={}
        for entry in os.scandir(self.proc):
            if not entry.name.isdigit():continue
            try:
                fields={line.split(':',1)[0]:line.split(':',1)[1] for line in (Path(entry.path)/'status').read_text().splitlines() if ':' in line}
                uid=int(fields['Uid'].split()[0]);rss=int(fields.get('VmRSS','0').split()[0])*1024
                # Zombies cannot fork or retain a writable namespace.
                if fields.get('State','').strip().startswith('Z'):continue
                rows.setdefault(uid,[]).append((int(entry.name),rss))
            except (FileNotFoundError,ProcessLookupError):continue
            except PermissionError:
                # Root is required; an incomplete census cannot certify cleanup.
                raise RuntimeError('Process census permission denied')
        return rows

    def _loop(self):
        while True:
            try:rows=self._scan();error=None
            except Exception as exc:rows={};error=exc
            with self.condition:
                self.rows=rows;self.error=error;self.generation+=1;self.scans+=1;self.condition.notify_all()
            time.sleep(self.interval)

    def snapshot(self, after=-1, timeout=15):
        end=time.monotonic()+timeout
        with self.condition:
            while self.generation<=max(0,after):
                remaining=end-time.monotonic()
                if remaining<=0:raise RuntimeError('Process census stalled')
                self.condition.wait(remaining)
            if self.error:raise RuntimeError('Process census unavailable') from self.error
            return self.generation,self.rows

    def terminate_uid(self, uid, timeout=10):
        end=time.monotonic()+timeout;generation=-1;empty=0
        while time.monotonic()<end:
            generation,rows=self.snapshot(after=generation,timeout=max(.1,end-time.monotonic()))
            pids=rows.get(uid,[])
            if not pids:
                empty+=1
                if empty>=2:return
                continue
            empty=0
            for pid,_ in pids:
                try:
                    # Revalidate ownership to avoid signalling a reused host PID.
                    fields=dict(line.split(':',1)for line in (self.proc/str(pid)/'status').read_text().splitlines()if ':'in line)
                    if int(fields['Uid'].split()[0])==uid:os.kill(pid,signal.SIGKILL)
                except (FileNotFoundError,ProcessLookupError):pass
        raise RuntimeError('Jail descendants did not terminate; workspace quarantined')


_lock=threading.Lock();_census=None;_pools={}
def census():
    global _census
    with _lock:
        if _census is None:_census=ProcessCensus()
        return _census


def _owned_directory(path):
    path.mkdir(mode=0o700,parents=True,exist_ok=True)
    s=path.lstat()
    if not stat.S_ISDIR(s.st_mode) or s.st_uid!=0 or s.st_mode&0o077:
        raise RuntimeError('Unsafe jail pool/reservation directory')


class JailPool:
    def __init__(self,base,worker_source,helpers,probe,limit=8):
        self.base=Path(base);self.worker=Path(worker_source);self.helpers=helpers;self.probe=probe
        self.limit=limit;self.condition=threading.Condition();self.idle=[];self.total=0
        self.parent=self.base/'jobs'/('pooled-v2-'+str(os.getpid())+'-'+secrets.token_hex(5))
        _owned_directory(self.parent)
        self.builds=0;self.reuses=0
        self.leases={}
        atexit.register(self.close)

    def _build(self):
        root=Path(tempfile.mkdtemp(dir=self.parent,prefix='slot-'))
        lease=None
        try:
            def link(src,dst):
                s=os.lstat(src)
                if s.st_uid!=0:raise RuntimeError('Runtime must be root-owned')
                if stat.S_ISREG(s.st_mode) and s.st_mode&0o022:raise RuntimeError('Writable runtime file outside private tmp')
                if stat.S_ISCHR(s.st_mode):
                    relative=Path(src).relative_to(self.base/'rootfs').as_posix()
                    permitted={'dev/null':(1,3),'dev/zero':(1,5),'dev/random':(1,8),'dev/urandom':(1,9)}
                    if permitted.get(relative)!=(os.major(s.st_rdev),os.minor(s.st_rdev)):raise RuntimeError('Unexpected runtime device')
                elif not stat.S_ISREG(s.st_mode):raise RuntimeError('Unsupported runtime file type')
                os.link(src,dst);return dst
            def ignore(directory,names):
                if Path(directory)==self.base/'rootfs':return {'tmp','worker.py','probe.py','metrics.py','figure_launcher.py','text_grid.py'}&set(names)
                return set()
            shutil.copytree(self.base/'rootfs',root,dirs_exist_ok=True,copy_function=link,symlinks=True,ignore=ignore)
            from .jail_runtime import chromium_self_exe
            chromium_self_exe(root)
            for d,dirs,files in os.walk(root,followlinks=False):
                s=Path(d).lstat()
                if s.st_uid!=0 or s.st_mode&0o022:raise RuntimeError('Writable runtime directory outside private tmp')
            # Host-only lease manager; isolated workers omit host Python packages.
            from nemo_rl_runtime.uid_gid_pool import acquire_identity
            lease=acquire_identity(root,purpose='vision2code_pooled_browser')
            uid=lease.uid
            root.chmod(0o755);(root/'tmp').mkdir(mode=0o700);os.chown(root/'tmp',uid,uid)
            for name,source in {'worker.py':self.worker,**self.helpers}.items():
                shutil.copyfile(source,root/name);(root/name).chmod(0o444)
            (root/'probe.py').write_text(self.probe);(root/'probe.py').chmod(0o444)
            self.builds+=1
            self.leases[root]=lease
            return root,uid
        except BaseException:
            if lease is not None:lease.release()
            else:shutil.rmtree(root,ignore_errors=True)
            raise

    def acquire(self,timeout=180):
        end=time.monotonic()+timeout
        with self.condition:
            while not self.idle and self.total>=self.limit:
                remain=end-time.monotonic()
                if remain<=0:raise TimeoutError('Jail pool admission timeout')
                self.condition.wait(remain)
            if self.idle:
                self.reuses+=1;return self.idle.pop()
            self.total+=1
        try:return self._build()
        except BaseException:
            with self.condition:self.total-=1;self.condition.notify()
            raise

    def release(self,root,uid):
        try:
            census().terminate_uid(uid)
            # Writable contents are never retained or shared across samples.
            if (root/'tmp').is_symlink():raise RuntimeError('Private tmp replaced by symlink')
            shutil.rmtree(root/'tmp');(root/'tmp').mkdir(mode=0o700);os.chown(root/'tmp',uid,uid)
            for name in ['stdin','stdout','stderr']:(root/name).unlink(missing_ok=True)
            with self.condition:self.idle.append((root,uid));self.condition.notify()
        except BaseException:
            # Do not release the UID or recycle a workspace whose cleanup is uncertain.
            self.leases[root].quarantine('Pooled jail cleanup could not be verified')
            (root.parent/(root.name+'.quarantined')).write_text('Cleanup could not be verified\n')
            with self.condition:self.total-=1;self.condition.notify()
            raise

    def close(self):
        # Keep each slot's lease through idle reuse; release only after verified
        # shutdown. The common pool also handles process-exit cleanup.
        for lease in list(self.leases.values()):
            if not lease.released:lease.release()


def pool(base,worker,helpers,probe,limit=8):
    base=Path(base).resolve()
    key=(str(base),str(Path(worker).resolve()),hashlib.sha256(Path(worker).read_bytes()).hexdigest(),
         tuple((name,hashlib.sha256(Path(p).read_bytes()).hexdigest())for name,p in sorted(helpers.items())),
         hashlib.sha256(probe.encode()).hexdigest(),limit)
    with _lock:
        if key not in _pools:_pools[key]=JailPool(base,worker,helpers,probe,limit)
        return _pools[key]
