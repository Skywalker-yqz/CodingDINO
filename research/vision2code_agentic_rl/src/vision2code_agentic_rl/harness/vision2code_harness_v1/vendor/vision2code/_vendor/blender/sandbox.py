"""Linux chroot + per-job UID + seccomp + rlimits. Never silently falls back."""

import ctypes
import os
import resource

DENY = [
    "socket",
    "connect",
    "bind",
    "listen",
    "accept",
    "accept4",
    "ptrace",
    "mount",
    "umount2",
    "unshare",
    "setns",
    "bpf",
    "keyctl",
    "process_vm_readv",
    "process_vm_writev",
]


def seccomp(no_exec=False):
    lib = ctypes.CDLL("libseccomp.so.2", use_errno=True)
    lib.seccomp_init.argtypes = [ctypes.c_uint32]
    lib.seccomp_init.restype = ctypes.c_void_p
    lib.seccomp_rule_add.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_uint]
    lib.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]
    lib.seccomp_syscall_resolve_name.restype = ctypes.c_int
    lib.seccomp_load.argtypes = [ctypes.c_void_p]
    lib.seccomp_release.argtypes = [ctypes.c_void_p]
    ctx = lib.seccomp_init(0x7FFF0000)
    if not ctx:
        raise RuntimeError("seccomp_init failed")
    for name in DENY + (["execve", "execveat", "fork", "vfork"] if no_exec else []):
        nr = lib.seccomp_syscall_resolve_name(name.encode())
        if nr >= 0 and lib.seccomp_rule_add(ctx, 0x50000 | 13, nr, 0) != 0:
            raise RuntimeError("seccomp rule failed")
    if lib.seccomp_load(ctx) != 0:
        raise RuntimeError("seccomp_load failed")
    lib.seccomp_release(ctx)


def child_setup(jail, job, uid, cpu_seconds, memory_mb):
    def setup():
        os.chroot(jail)
        os.chdir("/jobs/" + job)
        os.setgroups([])
        os.setgid(uid)
        os.setuid(uid)
        libc = ctypes.CDLL(None)
        assert libc.prctl(38, 1, 0, 0, 0) == 0
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds + 2))
        resource.setrlimit(resource.RLIMIT_AS, (memory_mb * 1024**2, memory_mb * 1024**2))
        resource.setrlimit(resource.RLIMIT_FSIZE, (128 * 1024**2, 128 * 1024**2))
        resource.setrlimit(resource.RLIMIT_NOFILE, (128, 128))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        seccomp()

    return setup
