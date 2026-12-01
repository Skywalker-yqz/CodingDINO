"""Executed only inside the existing private chroot/UID/seccomp jail."""
import base64
import json
import os
from pathlib import Path
import subprocess
import resource
import sys


def main():
    payload = json.load(sys.stdin); root = Path('/tmp/work'); root.mkdir()
    for name, data in payload['files'].items():
        path = root/name
        if path.is_absolute() and not path.is_relative_to(root) or '..' in Path(name).parts:
            raise ValueError('Invalid workspace path')
        path.parent.mkdir(parents=True, exist_ok=True); path.write_bytes(base64.b64decode(data))
        if name in payload['readonly']: path.chmod(0o444)
    timed_out=False
    with open('/tmp/command.out','wb') as out:
      try:
        run = subprocess.run(['/usr/bin/sh','-c',payload['command']],cwd=root,stdout=out,stderr=subprocess.STDOUT,
                             timeout=10,preexec_fn=lambda: resource.setrlimit(resource.RLIMIT_FSIZE,(16777216,16777216)),env={'PATH':'/usr/bin','HOME':'/tmp/work','LANG':'C.UTF-8','PYTHONPATH':'/extra-packages:/python-packages','OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1'})
      except subprocess.TimeoutExpired:
        timed_out=True
    output_path=Path('/tmp/command.out');complete=output_path.stat().st_size<16777216
    output=output_path.open('rb').read(16777216).decode(errors='replace')
    if timed_out or not complete:
        print(json.dumps({'status':'ok','exit_code':124 if timed_out else 125,'output':output,'output_complete':complete,'diagnostic':'shell_timeout' if timed_out else 'shell_output_limit_exceeded','sources':{},'analysis':{}}));return
    sources = {}; analysis = {}; total = 0
    for path in root.rglob('*'):
        if path.is_symlink(): raise ValueError('Symlinks are not accepted')
        if not path.is_file(): continue
        if '.cache' in path.relative_to(root).parts: continue
        name = str(path.relative_to(root))
        total += path.stat().st_size
        if total > payload.get('max_workspace_bytes',134217728): raise ValueError('Workspace total byte limit')
        if name not in payload['readonly'] and path.stat().st_size > payload.get('max_output_file_bytes',16777216): raise ValueError('Output file exceeds byte limit')
        if name in payload['readonly']:
            if path.read_bytes() != base64.b64decode(payload['files'][name]): raise ValueError('Input was modified')
        elif path.suffix.lower() in payload.get('source_extensions',['.svg']): sources[name] = path.read_text()
        else: analysis[name] = base64.b64encode(path.read_bytes()).decode()
    for name in payload['readonly']:
        if not (root/name).is_file() or (root/name).read_bytes()!=base64.b64decode(payload['files'][name]):raise ValueError('Read-only input missing or changed')
    if len(sources)+len(analysis) > 128: raise ValueError('Workspace file count limit')
    print(json.dumps({'status':'ok','exit_code':run.returncode,'output':output,'output_complete':complete,
                      'sources':sources,'analysis':analysis}))


if __name__ == '__main__': main()
