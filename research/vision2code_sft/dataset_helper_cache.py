# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Build Megatron's dataset extension on shared storage instead of the source filesystem."""
import fcntl
import hashlib
import importlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import sysconfig

_INSTALLED = None


def install():
    """Expose a content/ABI-addressed extension directory to every learner rank."""
    global _INSTALLED
    if _INSTALLED is not None:
        return _INSTALLED
    import megatron.core.datasets as package
    from megatron.core.datasets import utils
    source = Path(package.__file__).parent
    inputs = {name: hashlib.sha256((source/name).read_bytes()).hexdigest()
              for name in ('helpers.cpp', 'Makefile')}
    identity = dict(inputs=inputs, soabi=sysconfig.get_config_var('SOABI'), python=sys.executable)
    key=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
    root=Path(os.environ['V2C_DATASET_HELPER_CACHE'])/key
    root.mkdir(parents=True,exist_ok=True)
    package.__path__.insert(0,str(root))
    original=utils.compile_helpers
    def compile_helpers():
        with (root/'compile.lock').open('a')as handle:
            fcntl.flock(handle,fcntl.LOCK_EX)
            suffix=sysconfig.get_config_var('EXT_SUFFIX');target=root/('helpers_cpp'+suffix)
            receipt=root/'COMPLETE.json'
            if target.exists() and receipt.exists():
                proof=json.loads(receipt.read_text())
                if hashlib.sha256(target.read_bytes()).hexdigest()!=proof['sha256']:
                    raise RuntimeError('Frozen dataset helper cache changed')
                return
            for name in inputs:shutil.copyfile(source/name,root/name)
            with (root/'build.log').open('w')as log:
                subprocess.run(['make','-C',str(root)],stdout=log,stderr=subprocess.STDOUT,check=True)
            if not target.is_file():raise FileNotFoundError(target)
            receipt.write_text(json.dumps(dict(identity=identity,sha256=hashlib.sha256(target.read_bytes()).hexdigest()),indent=2))
        importlib.invalidate_caches()
    aliases=[]
    for name,module in list(sys.modules.items()):
        if name.startswith('megatron.') and module is not None and getattr(module,'compile_helpers',None)is original:
            module.compile_helpers=compile_helpers;aliases.append(name)
    utils.compile_helpers=compile_helpers
    _INSTALLED=dict(policy='dataset_helper_shared_storage_cache_v1',cache=str(root),identity=identity,aliases=aliases)
    return _INSTALLED
