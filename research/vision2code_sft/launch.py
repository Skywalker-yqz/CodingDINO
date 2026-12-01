# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Own eight distributed nodes for an SFT or bounded efficiency experiment.

Each task has its own registration, TCP/Ray ports, compiler caches and failure
receipts. Cleanup terminates only processes started by this launcher.
"""
import argparse
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
import traceback


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.'+str(os.getpid())+'.tmp')
    tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(path)


def wait(check,description,output,timeout):
    deadline=time.monotonic()+timeout
    while not check():
        failures=list((output/'nodes').glob('*.failure.json'))
        if failures:raise RuntimeError('Allocated peer failed: '+str(failures))
        if time.monotonic()>=deadline:raise TimeoutError(description)
        time.sleep(1)


def terminated(*_):
    raise KeyboardInterrupt('Distributed job termination')


def main():
    signal.signal(signal.SIGTERM,terminated)
    from img2blender.rl.runtime_environment import clean_environment
    from img2blender.rl.sdk22.shared.native_gpu_isolation import acquire
    p=argparse.ArgumentParser();p.add_argument('--entry',choices=['sft','comm','learner'],required=True)
    a=p.parse_args()
    root=Path(__file__).resolve().parent;out=Path(os.environ['BLENDER_RUN_ROOT'])
    out.mkdir(parents=True,exist_ok=True);host=socket.gethostname();process=None
    locks=acquire(16,out/(host+'.gpu_isolation.json'))
    assert len(locks)==16
    with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as connection:
        connection.connect((os.environ['MASTER_ADDR'],8710));ip=connection.getsockname()[0]
    write(out/'nodes'/(host+'.json'),dict(host=host,ip=ip))
    env,_=clean_environment(os.environ)
    env.pop('RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES',None)
    os.environ.clear();os.environ.update(env)
    try:
        def registrations():
            return sorted(f for f in (out/'nodes').glob('*.json') if not f.name.endswith('.failure.json'))
        wait(lambda:len(registrations())==8,'eight-node registration',out,300)
        nodes=[json.loads(f.read_text()) for f in registrations()]
        if len({r['host'] for r in nodes})!=8:raise RuntimeError('Expected eight distinct nodes')
        rank=[r['host'] for r in nodes].index(host);head=rank==0
        if head:
            sockets=[];ports={}
            for name in ('comm','ray'):
                sock=socket.socket();sock.bind(('0.0.0.0',0));ports[name]=sock.getsockname()[1];sockets.append(sock)
            write(out/'endpoint.json',dict(ip=ip,ports=ports,nodes=nodes))
            for sock in sockets:sock.close()
        wait(lambda:(out/'endpoint.json').exists(),'task endpoint',out,60)
        endpoint=json.loads((out/'endpoint.json').read_text())
        command=[sys.executable,'-m','torch.distributed.run','--nnodes=8','--nproc-per-node=16',
            '--node-rank='+str(rank),'--master-addr='+endpoint['ip'],
            '--master-port='+str(endpoint['ports']['comm']),str(root/'communication.py'),
            '--output',str(out/'communication'),'--mode',a.entry]
        with (out/(host+'.communication.log')).open('w') as log:
            subprocess.run(command,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        if a.entry=='comm':
            if head:
                result=json.loads((out/'communication/result.json').read_text())
                write(out/'done.json',dict(passed=result['passed'],scope='128GPU communication only'))
            return
        # Finite full-data preparation precedes any model load or update.
        from prepare import ROOT, publish
        mode=os.environ['V2C_SFT_MODE']
        # The prior attempt completed fresh native encoding of every row.
        # Verify and reuse it; do not republish or modify the source dataset.
        publish()
        write(out/(host+'.preparation_reuse.json'),dict(data_root=str(ROOT),
            ready_sha256=__import__('hashlib').sha256((ROOT/'data/READY.json').read_bytes()).hexdigest()))
        def prepared():
            if (ROOT/'data/ADMISSION_FAILED.json').exists():
                raise RuntimeError('Full-data admission failed; no truncation or hidden filtering')
            publish()
            return (ROOT/'data/READY.json').exists()
        wait(prepared,'paired full-data preparation',out,21600)
        if head:
            with (out/'data_preflight.log').open('w')as prep_log:
                subprocess.run([sys.executable,'-B',str(root/'sft_train.py'),'--preflight-only'],
                    env=env,stdout=prep_log,stderr=subprocess.STDOUT,check=True)
        env.pop('CUDA_VISIBLE_DEVICES',None)
        address=endpoint['ip']+':'+str(endpoint['ports']['ray'])
        command=[sys.executable,'-m','ray.scripts.scripts','start','--block','--num-gpus=16',
            '--num-cpus=48','--disable-usage-stats','--object-store-memory=17179869184',
            '--node-ip-address='+ip,'--temp-dir=/tmp/v2csft128-'+os.environ['JOB_ID']]
        if head:command+=['--head','--port='+str(endpoint['ports']['ray']),'--include-dashboard=false']
        else:
            wait(lambda:(out/'ray_ready.json').exists(),'private Ray head',out,180)
            command+=['--address='+address]
        with (out/(host+'.ray.log')).open('w') as log:
            process=subprocess.Popen(command,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            if head:
                def listening():
                    if process.poll() is not None:raise RuntimeError('Owned Ray head exited')
                    try:
                        with socket.create_connection((ip,endpoint['ports']['ray']),timeout=1):return True
                    except OSError:return False
                wait(listening,'private Ray listening',out,180)
                write(out/'ray_ready.json',dict(address=address))
                import ray
                ray.init(address=address)
                wait(lambda:len([n for n in ray.nodes() if n['Alive']])==8,'eight Ray nodes',out,180)
                ray.shutdown()
                driver_name='sft_train.py' if a.entry=='sft' else os.environ.get('CAMPAIGN_LEARNER_ENTRY','checkpoint_probe.py')
                if driver_name not in ('sft_train.py','checkpoint_probe.py'):
                    raise ValueError('Unknown campaign driver')
                driver=root/driver_name
                with (out/'driver.log').open('w') as driver_log:
                    subprocess.run([sys.executable,'-u',str(driver),'--ray-address',address],
                        env=env,stdout=driver_log,stderr=subprocess.STDOUT,check=True)
                write(out/'done.json',dict(passed=True,scope=a.entry,completed_at=time.time()))
            else:
                # A real training task has no overall wall-clock timeout.
                while not (out/'done.json').exists():
                    if process.poll() is not None:raise RuntimeError('Owned Ray worker exited')
                    if list((out/'nodes').glob('*.failure.json')):raise RuntimeError('Peer task failed')
                    time.sleep(3)
    except BaseException:
        write(out/'nodes'/(host+'.failure.json'),dict(host=host,error=traceback.format_exc()))
        raise
    finally:
        if process is not None and process.poll() is None:
            os.killpg(process.pid,signal.SIGTERM)
            try:process.wait(timeout=20)
            except subprocess.TimeoutExpired:os.killpg(process.pid,signal.SIGKILL);process.wait()
        # ray start launches session leaders that can outlive its CLI process
        # group. Reap only this allocation's exact runtime-root descendants.
        from owned_processes import cleanup,wait_for_device_release
        write(out/(host+'.cleanup.json'),dict(processes=cleanup(out)))
        wait_for_device_release(out/(host+'.gpu_isolation.json'),out/(host+'.device_release.json'))


if __name__=='__main__':
    try:main()
    except BaseException:
        # Include early acquire/registration failures, which used to escape
        # before peer failure receipts existed and wasted a300-second wait.
        out=Path(os.environ['BLENDER_RUN_ROOT'])
        write(out/'nodes'/(socket.gethostname()+'.failure.json'),dict(error=traceback.format_exc()))
        raise
