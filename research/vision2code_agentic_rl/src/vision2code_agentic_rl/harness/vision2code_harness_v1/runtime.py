"""Materialize device-bearing private runtime roots on the allocated node."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import stat


def prepare(config_path: Path, local: Path, receipt_path: Path):
    if not local.resolve().is_relative_to(Path('/tmp')):
        raise ValueError('Device-bearing runtime staging requires node-local /tmp')
    config=json.loads(config_path.read_text())
    sources={config['shell_base']}
    for profile in config['runtime_profiles'].values():
        sources.update(str(profile[k]) for k in ('base','render_base') if k in profile)
    mapping={}
    for source in sorted(sources):
        origin=Path(source)
        fingerprint=hashlib.sha256((origin/'manifest.json').read_bytes()).hexdigest()
        # Derived analysis roots may preserve the parent manifest verbatim.
        # Their disabled renderers must never alias the rendering root.
        identity=hashlib.sha256((str(origin.resolve())+fingerprint).encode()+
            ((origin/'render_policy.json').read_bytes() if (origin/'render_policy.json').exists() else b'')).hexdigest()
        destination=local/identity[:16]
        ready=destination/'READY.json'
        if ready.exists():
            if json.loads(ready.read_text())['source_manifest_sha256']!=fingerprint:
                raise ValueError('Local runtime identity mismatch')
        else:
            if destination.exists():raise ValueError('Incomplete runtime; use a new staging directory')
            destination.mkdir(parents=True)
            # Only the immutable runtime root and its manifests; never copy old jobs.
            shutil.copytree(origin/'rootfs',destination/'rootfs',symlinks=True,
                ignore=lambda directory,names: {'dev'}&set(names) if Path(directory)==origin/'rootfs' else set())
            dev=destination/'rootfs/dev';dev.mkdir()
            for name,minor in [('null',3),('zero',5),('random',8),('urandom',9)]:
                os.mknod(dev/name,stat.S_IFCHR|0o666,os.makedev(1,minor));(dev/name).chmod(0o666)
            for filename in ('manifest.json','render_policy.json'):
                if (origin/filename).exists():shutil.copyfile(origin/filename,destination/filename)
            ready.write_text(json.dumps({'source':source,'source_manifest_sha256':fingerprint}))
        mapping[source]=str(destination)
    config['shell_base']=mapping[config['shell_base']]
    for profile in config['runtime_profiles'].values():
        for key in ('base','render_base'):
            if key in profile:profile[key]=mapping[profile[key]]
    local.mkdir(parents=True,exist_ok=True)
    output=local/'harness.json';output.write_text(json.dumps(config,indent=2)+'\n')
    receipt_path.parent.mkdir(parents=True,exist_ok=True)
    receipt_path.write_text(json.dumps({'local_config':str(output),'mapping':mapping},indent=2)+'\n')
    return output


def main():
    p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True);p.add_argument('--local',type=Path,required=True);p.add_argument('--receipt',type=Path,required=True)
    a=p.parse_args();print(prepare(a.config,a.local,a.receipt),flush=True)


if __name__=='__main__':main()
