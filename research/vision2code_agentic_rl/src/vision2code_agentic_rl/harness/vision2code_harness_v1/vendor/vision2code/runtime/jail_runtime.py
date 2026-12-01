#!/usr/bin/env python3
"""Non-Docker offline browser: private chroot, unique UID, seccomp, no host mounts.

Requires CAP_SYS_CHROOT only during trusted setup. Never a host-browser fallback.
Rootfs contains a copied runtime, not source data, credentials, or host /proc.
"""
import ctypes
import ctypes.util
import errno
import json
import os
from pathlib import Path
import resource
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import time

VERSION='chroot-seccomp-pooled-2026-11-09.2'
BASE=Path(os.environ.get('VISION2CODE_BROWSER_BASE', '/tmp/vision2code-runtime-v2'))


def environment(cfg):
    base=Path(cfg.get('base',BASE))
    manifest=base/'manifest.json'
    if os.getuid()!=0:return dict(status='unavailable',reason='chroot_setup_requires_root')
    if not manifest.exists():return dict(status='unavailable',reason='chroot_runtime_not_installed')
    if not ctypes.util.find_library('seccomp'):return dict(status='unavailable',reason='libseccomp_missing')
    proof=execute({},dict(cfg,base=str(base),timeout_sec=20),True)
    good=all(proof.get(k)==errno.EPERM for k in ('ipv4','ipv6','unix','datagram_pair','regain_root'))
    good=good and all(proof.get(k) is False for k in ('host_root_visible','host_dataset_visible','host_proc_visible'))
    good=good and proof.get('no_new_privs')==1 and proof.get('private_ipc')=='ok' and proof.get('runtime_write')==errno.EACCES
    if not good:return dict(status='unavailable',reason='jail_isolation_probe_failed',proof=proof)
    import hashlib
    # Host-only lease manager; isolated workers omit host Python packages.
    from nemo_rl_runtime.uid_gid_pool import get_identity_pool
    identity_pool=get_identity_pool().identity()
    return dict(status='ready',runtime='chroot_seccomp',version=VERSION,manifest=json.loads(manifest.read_text()),
                policy_hash=hashlib.sha256(Path(__file__).read_bytes()+Path(__file__).with_name('jail_pool.py').read_bytes()+json.dumps(identity_pool,sort_keys=True).encode()).hexdigest(),isolation_probe='passed',identity_pool=identity_pool,
                memory_limit_scope='RSS polling, not a hard cgroup bound')


def filter_syscalls():
    class Arg(ctypes.Structure):
        _fields_=[('arg',ctypes.c_uint),('op',ctypes.c_int),('a',ctypes.c_uint64),('b',ctypes.c_uint64)]
    lib=ctypes.CDLL('libseccomp.so.2',use_errno=True)
    lib.seccomp_init.argtypes=[ctypes.c_uint32];lib.seccomp_init.restype=ctypes.c_void_p
    lib.seccomp_syscall_resolve_name.argtypes=[ctypes.c_char_p];lib.seccomp_syscall_resolve_name.restype=ctypes.c_int
    lib.seccomp_rule_add_array.argtypes=[ctypes.c_void_p,ctypes.c_uint32,ctypes.c_int,ctypes.c_uint,ctypes.POINTER(Arg)]
    lib.seccomp_load.argtypes=[ctypes.c_void_p];lib.seccomp_release.argtypes=[ctypes.c_void_p]
    ctx=lib.seccomp_init(0x7fff0000)
    if not ctx:raise RuntimeError('seccomp_init_failed')
    def deny(name,comparisons=(),error=errno.EPERM):
        nr=lib.seccomp_syscall_resolve_name(name.encode())
        if nr<0:return
        args=(Arg*len(comparisons))(*[Arg(*x) for x in comparisons])
        if lib.seccomp_rule_add_array(ctx,0x00050000|error,nr,len(args),args)!=0:raise RuntimeError('seccomp_rule_failed:'+name)
    # No new sockets of ANY family, connect/bind/listen, including abstract UNIX sockets.
    # Chromium IPC may use only inherited anonymous STREAM/SEQPACKET socket pairs.
    for name in ('socket','connect','bind','listen','accept','accept4','socketcall',
                 'ptrace','process_vm_readv','process_vm_writev','pidfd_open','pidfd_getfd',
                 'mount','umount2','pivot_root','chroot','setns','unshare','open_by_handle_at','name_to_handle_at',
                 'fsopen','fsconfig','fsmount','fspick','open_tree','move_mount','mount_setattr',
                 'bpf','perf_event_open','io_uring_setup','io_uring_enter','io_uring_register',
                 'keyctl','add_key','request_key','reboot','kexec_load','kexec_file_load','swapon','swapoff',
                 'init_module','finit_module','delete_module','mknod','mknodat','syslog',
                 'setuid','setgid','setreuid','setregid','setresuid','setresgid','setfsuid','setfsgid','setgroups',
                 'acct','quotactl','iopl','ioperm','userfaultfd'):
        deny(name)
    deny('socketpair',[(0,1,1,0)]) # family != AF_UNIX
    deny('socketpair',[(1,7,0xf,2)]) # SOCK_DGRAM could address an external abstract socket
    deny('ioctl',[(1,4,0x5412,0)]) # TIOCSTI terminal injection
    deny('clone3',error=errno.ENOSYS) # libc falls back to clone; deny all namespace flags there
    for flag in (0x00020000,0x02000000,0x04000000,0x08000000,0x10000000,0x20000000,0x40000000):
        deny('clone',[(0,7,flag,flag)])
    return lib,ctx


def cpu_budget(cfg):
    value=cfg.get('cpu_seconds',45)
    if type(value) is not int or value<=0:raise ValueError('Invalid jail CPU limit')
    return value


def child(root,uid,mode,cpu_seconds=45):
    cpu_seconds=cpu_budget({'cpu_seconds':cpu_seconds})
    # Load filter before chroot, then install it after dropping privileges.
    lib,ctx=filter_syscalls()
    libc=ctypes.CDLL(None,use_errno=True)
    os.chdir(root);os.chroot('.');os.chdir('/')
    os.setgroups([]);os.setgid(uid);os.setuid(uid)
    if libc.prctl(38,1,0,0,0)!=0:raise RuntimeError('no_new_privs_failed')
    resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    resource.setrlimit(resource.RLIMIT_NOFILE,(1024,1024))
    resource.setrlimit(resource.RLIMIT_NPROC,(128,128))
    resource.setrlimit(resource.RLIMIT_CPU,(cpu_seconds,cpu_seconds))
    resource.setrlimit(resource.RLIMIT_FSIZE,(128*1024*1024,128*1024*1024))
    os.closerange(3,65536)
    if lib.seccomp_load(ctx)!=0:raise RuntimeError('seccomp_load_failed')
    lib.seccomp_release(ctx)
    env=dict(PATH='/usr/bin',HOME='/tmp',TMPDIR='/tmp',LANG='C.UTF-8',PYTHONPATH='/python-packages',
              PLAYWRIGHT_BROWSERS_PATH='/browsers',DLM_ISOLATED_WORKER='1',DLM_JAIL='1',PYTHONDONTWRITEBYTECODE='1')
    env['PYTHONPATH']='/extra-packages:/python-packages'
    os.execve('/usr/bin/python3.12',['python3.12','/probe.py' if mode=='probe' else '/worker.py'],env)


# The isolated child checks the host dataset mount selected by the operator.
# Use a known host file if the deployment has no separate dataset mount.
_probe_path = str(Path(os.environ.get('V2C_HOST_DATASET_ROOT') or __file__).absolute())
PROBE='''import os,socket,json,ctypes
out={'uid':os.getuid(),'env_keys':sorted(os.environ)}
for name,family in [('ipv4',socket.AF_INET),('ipv6',socket.AF_INET6),('unix',socket.AF_UNIX)]:
 try:s=socket.socket(family,socket.SOCK_STREAM);s.close();out[name]='UNEXPECTED_ALLOWED'
 except OSError as e:out[name]=e.errno
try:s,t=socket.socketpair(socket.AF_UNIX,socket.SOCK_DGRAM);out['datagram_pair']='UNEXPECTED_ALLOWED'
except OSError as e:out['datagram_pair']=e.errno
s,t=socket.socketpair();s.send(b'ok');out['private_ipc']=t.recv(2).decode();s.close();t.close()
out['host_root_visible']=os.path.exists('/root')
out['host_dataset_visible']=os.path.exists(''' + repr(_probe_path) + ''')
out['host_proc_visible']=os.path.exists('/proc/1')
try:os.setuid(0);out['regain_root']='UNEXPECTED_ALLOWED'
except OSError as e:out['regain_root']=e.errno
try:open('/worker.py','a').write('x');out['runtime_write']='UNEXPECTED_ALLOWED'
except OSError as e:out['runtime_write']=e.errno
out['no_new_privs']=ctypes.CDLL(None).prctl(39,0,0,0,0)
print(json.dumps(out))
'''


def chromium_self_exe(root):
    """Expose only the pinned browser executable, without mounting host procfs.

    Chromium resolves /proc/self/exe before its logging system is initialized;
    an empty private proc directory otherwise causes an immediate SIGTRAP.
    """
    root=Path(root)
    candidates=list((root/'browsers').glob('chromium_headless_shell-*/chrome-headless-shell-linux64/chrome-headless-shell'))
    if not candidates:return
    if len(candidates)!=1:raise RuntimeError('Ambiguous pinned Chromium executable')
    executable=candidates[0];s=executable.stat()
    if s.st_uid!=0 or s.st_mode&0o022:raise RuntimeError('Unsafe Chromium executable')
    private=root/'proc/self';private.mkdir(parents=True,exist_ok=True)
    target='/'+executable.relative_to(root).as_posix();link=private/'exe'
    if link.is_symlink():
        if os.readlink(link)!=target:raise RuntimeError('Unexpected private browser self-exe')
    elif link.exists():raise RuntimeError('Unexpected private browser proc entry')
    else:link.symlink_to(target)


def make_jail(base,worker_source=None):
    parent=base/'jobs';parent.mkdir(mode=0o700,exist_ok=True)
    root=Path(tempfile.mkdtemp(dir=parent,prefix='page-'))
    lease=None
    try:
        # Runtime files are root-owned, read-only hardlinks. Each job has private writable tmp.
        def link(src,dst):os.link(src,dst);return dst
        shutil.copytree(base/'rootfs',root,dirs_exist_ok=True,copy_function=link,symlinks=True)
        chromium_self_exe(root)
        # Host-only lease manager; isolated workers omit host Python packages.
        from nemo_rl_runtime.uid_gid_pool import acquire_identity
        lease=acquire_identity(root,purpose='vision2code_legacy_jail')
        uid=lease.uid
        (root/'tmp').chmod(0o700);os.chown(root/'tmp',uid,uid)
        root.chmod(0o755)
        shutil.copyfile(worker_source or Path(__file__).with_name('render_worker.py'),root/'worker.py');(root/'worker.py').chmod(0o444)
        for helper in ('figure_launcher.py','text_grid.py'):
            source=Path(__file__).with_name(helper)
            if source.exists():shutil.copyfile(source,root/helper);(root/helper).chmod(0o444)
        shutil.copyfile(Path(__file__).parents[1]/'_vendor/browser_metrics.py',root/'metrics.py');(root/'metrics.py').chmod(0o444)
        (root/'probe.py').write_text(PROBE);(root/'probe.py').chmod(0o444)
        return root,lease
    except BaseException:
        if lease is not None:lease.release()
        else:shutil.rmtree(root,ignore_errors=True)
        raise


def execute_render(payload,cfg):
    """Retry one Chromium startup crash in a fresh, equally isolated jail."""
    first=execute(payload,cfg)
    if first.get('status')=='validation_unknown' and first.get('reason')=='TargetClosedError' and not first.get('viewports'):
        second=execute(payload,cfg)
        second['startup_retry_history']=[{k:first[k] for k in ('status','reason','diagnostic') if k in first}]
        return second
    return first


def _legacy_execute(payload,cfg,probe=False):
    cpu_seconds=cpu_budget(cfg)
    base=Path(cfg.get('base',BASE))
    root,lease=make_jail(base,cfg.get('trusted_worker_source'));uid=lease.uid
    cmd=[sys.executable,str(Path(__file__).resolve()),'--child',str(root),str(uid),'probe' if probe else 'render',str(cpu_seconds)]
    # A separate process (not preexec_fn in a threaded parent) performs trusted setup.
    out=root/'stdout';err=root/'stderr';inp=root/'stdin'
    inp.write_text(json.dumps(payload));inp.chmod(0o600)
    timed_out=False; memory_exceeded=False
    try:
        with inp.open('r') as fin,out.open('w') as fout,err.open('w') as ferr:
            p=subprocess.Popen(cmd,stdin=fin,stdout=fout,stderr=ferr,start_new_session=True,close_fds=True,
                               env={'PATH':'/usr/bin:/bin','LANG':'C.UTF-8'})
            deadline=time.monotonic()+cfg.get('timeout_sec',45)
            while p.poll() is None:
                if time.monotonic()>deadline:timed_out=True;break
                rss=0
                for status in Path('/proc').glob('[0-9]*/status'):
                    try:
                        fields=dict(line.split(':',1) for line in status.read_text().splitlines() if ':' in line)
                        if int(fields['Uid'].split()[0])==uid:rss+=int(fields.get('VmRSS','0').split()[0])*1024
                    except (OSError,ValueError,KeyError):pass
                if rss>cfg.get('jail_memory_bytes',1073741824):memory_exceeded=True;break
                time.sleep(.15)
            if timed_out or memory_exceeded:
                try:os.killpg(p.pid,signal.SIGKILL)
                except ProcessLookupError:pass
            p.wait(timeout=10)
        if timed_out or memory_exceeded:return dict(status='validation_unknown',reason='jail_memory_limit' if memory_exceeded else 'jail_timeout')
        if p.returncode:
            return dict(status='validation_unknown',reason='jail_process_failed',diagnostic=err.read_text()[-6000:])
        try:
            result=json.loads(out.read_text())
            if result.get('status')=='validation_unknown':result['diagnostic']=(result.get('diagnostic','')+'\n'+err.read_text())[-10000:]
            return result
        except ValueError:return dict(status='validation_unknown',reason='jail_protocol_error',diagnostic=err.read_text()[-6000:])
    finally:
        lease.release()


def execute(payload,cfg,probe=False):
    cpu_seconds=cpu_budget(cfg)
    if not cfg.get('reuse_jails',True):return _legacy_execute(payload,cfg,probe)
    from .jail_pool import pool,census
    base=Path(cfg.get('base',BASE));started=time.monotonic()
    helpers={'metrics.py':Path(__file__).parents[1]/'_vendor/browser_metrics.py'}
    for name in ('figure_launcher.py','text_grid.py'):
        source=Path(__file__).with_name(name)
        if source.exists():helpers[name]=source
    runtime_pool=pool(base,cfg.get('trusted_worker_source') or Path(__file__).with_name('render_worker.py'),helpers,PROBE,cfg.get('jail_pool_size',8))
    root,uid=runtime_pool.acquire(timeout=cfg.get('pool_wait_seconds',180));ready=time.monotonic()
    out=root/'stdout';err=root/'stderr';inp=root/'stdin';p=None;result=None
    try:
        inp.write_text(json.dumps(payload));inp.chmod(0o600)
        cmd=[sys.executable,str(Path(__file__).resolve()),'--child',str(root),str(uid),'probe' if probe else 'render',str(cpu_seconds)]
        with inp.open('r') as fin,out.open('w') as fout,err.open('w') as ferr:
            p=subprocess.Popen(cmd,stdin=fin,stdout=fout,stderr=ferr,start_new_session=True,close_fds=True,env={'PATH':'/usr/bin:/bin','LANG':'C.UTF-8'})
            deadline=time.monotonic()+cfg.get('timeout_sec',45);reason=None
            while p.poll() is None:
                if time.monotonic()>deadline:reason='jail_timeout';break
                _,rows=census().snapshot()
                if sum(rss for _,rss in rows.get(uid,[]))>cfg.get('jail_memory_bytes',1073741824):reason='jail_memory_limit';break
                time.sleep(.15)
            if reason:
                try:os.killpg(p.pid,signal.SIGKILL)
                except ProcessLookupError:pass
            p.wait(timeout=10)
        if reason:result=dict(status='validation_unknown',reason=reason)
        elif p.returncode:result=dict(status='validation_unknown',reason='jail_process_failed',diagnostic=err.read_text()[-6000:])
        else:
            try:
                result=json.loads(out.read_text())
                if result.get('status')=='validation_unknown':result['diagnostic']=(result.get('diagnostic','')+'\n'+err.read_text())[-10000:]
            except ValueError:result=dict(status='validation_unknown',reason='jail_protocol_error',diagnostic=err.read_text()[-6000:])
    finally:
        if p is not None and p.poll() is None:
            try:os.killpg(p.pid,signal.SIGKILL)
            except ProcessLookupError:pass
            p.wait(timeout=10)
        before_cleanup=time.monotonic();runtime_pool.release(root,uid)
    result['_runtime_metrics']={'setup_seconds':ready-started,'execute_seconds':before_cleanup-ready,
        'cleanup_seconds':time.monotonic()-before_cleanup,'pool_builds':runtime_pool.builds,'pool_reuses':runtime_pool.reuses,
        'process_census_scans':census().scans,'cpu_seconds_limit':cpu_seconds}
    return result


if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='--child':child(sys.argv[2],int(sys.argv[3]),sys.argv[4],int(sys.argv[5]) if len(sys.argv)>5 else 45)
    elif len(sys.argv)>1 and sys.argv[1]=='--probe':print(json.dumps(execute({},dict(timeout_sec=20),True)))
    else:print(json.dumps(execute(json.load(sys.stdin),dict(timeout_sec=45))))
