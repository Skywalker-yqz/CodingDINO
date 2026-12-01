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

"""Cleanup exact BLENDER_RUN_ROOT ownership, never other Ray clusters/jobs."""
import os
from pathlib import Path
import json
import time


def cleanup(directory):
    import psutil
    wanted=str(Path(directory));current=psutil.Process();excluded={current.pid}
    excluded.update(p.pid for p in current.parents())
    victims=[]
    for process in psutil.process_iter():
        if process.pid in excluded:continue
        try:
            if process.environ().get('BLENDER_RUN_ROOT')==wanted:victims.append(process)
        except(psutil.NoSuchProcess,psutil.AccessDenied):pass
    receipts=[]
    for process in victims:
        try:
            receipts.append(dict(pid=process.pid,name=process.name(),root=wanted))
            process.terminate()
        except psutil.NoSuchProcess:pass
    _,alive=psutil.wait_procs(victims,timeout=5)
    for process in alive:
        try:process.kill()
        except psutil.NoSuchProcess:pass
    psutil.wait_procs(alive,timeout=5)
    return receipts


def wait_for_device_release(isolation_path,output,timeout=180):
    """Do not return an allocation while its CUDA contexts still hold memory.

This only waits on UUIDs held by the caller's exclusive GPU locks. It never
terminates an unidentified process and is not an overall experiment timeout.
"""
    import pynvml
    isolation=json.loads(Path(isolation_path).read_text())
    if isolation.get('passed') is not True:raise ValueError('Cannot release an unowned GPU allocation')
    pynvml.nvmlInit();started=time.monotonic()
    while True:
        pending=[]
        for row in isolation['gpus']:
            handle=pynvml.nvmlDeviceGetHandleByUUID(row['uuid'])
            for process in pynvml.nvmlDeviceGetComputeRunningProcesses(handle):
                if process.pid!=os.getpid() and process.usedGpuMemory is not None and process.usedGpuMemory>256*1024*1024:
                    pending.append(dict(uuid=row['uuid'],pid=process.pid,bytes=process.usedGpuMemory))
        result=dict(released=not pending,pending=pending,seconds=time.monotonic()-started)
        Path(output).write_text(json.dumps(result,indent=2)+'\n')
        if not pending:return result
        if result['seconds']>=timeout:raise RuntimeError('Owned allocation still has CUDA model contexts after teardown')
        time.sleep(.5)
