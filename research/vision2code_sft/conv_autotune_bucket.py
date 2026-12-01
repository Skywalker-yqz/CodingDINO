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

"""Bound an unused FLA convolution tuning key; never round sequence tensors.

The pinned FLA kernels accept NB solely as an autotune/JIT specialization key.
New lengths otherwise trigger 16 candidate compilations independently on each
rank. B, T, strides, grids, boundaries, inputs and outputs are untouched.
"""
import ast
from collections import Counter
import hashlib
from pathlib import Path

WRAPPERS = []


def validate_unused_nb(source):
    tree = ast.parse(source)
    names = {'causal_conv1d_fwd_kernel', 'causal_conv1d_bwd_kernel'}
    seen = set()
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            seen.add(node.name)
            if 'NB' not in [a.arg for a in node.args.args]:
                raise ValueError('Missing expected FLA tuning argument')
            for statement in node.body:
                if any(isinstance(n, ast.Name) and n.id == 'NB'
                       for n in ast.walk(statement)):
                    raise ValueError('NB participates in kernel computation; refuse bucketing')
    if seen != names:
        raise ValueError('Unknown FLA convolution source layout')


class BucketedKernel:
    def __init__(self, kernel, name):
        self.kernel, self.name = kernel, name
        self.original_keys, self.bucket_keys = Counter(), Counter()

    def __getattr__(self, name):
        return getattr(self.kernel, name)

    def __getitem__(self, grid):
        launch = self.kernel[grid]

        def call(*args, **kwargs):
            original = kwargs['NB']
            if type(original) is not int or original < 1:
                raise ValueError('Expected a positive integer tuning key')
            bucket = 1 << (original - 1).bit_length()
            self.original_keys[original] += 1
            self.bucket_keys[bucket] += 1
            kwargs['NB'] = bucket
            return launch(*args, **kwargs)
        return call


def install():
    from fla.modules.conv.triton import kernels, ops
    source = Path(kernels.__file__).read_text()
    validate_unused_nb(source)
    for name in ('causal_conv1d_fwd_kernel', 'causal_conv1d_bwd_kernel'):
        old = getattr(ops, name)
        if isinstance(old, BucketedKernel):
            continue
        wrapped = BucketedKernel(old, name)
        setattr(ops, name, wrapped)
        WRAPPERS.append(wrapped)
    return dict(kernel_source_sha256=hashlib.sha256(source.encode()).hexdigest(),
                tuning_key='NB rounded upward to power of two; unused in kernel body',
                tensors_grids_lengths_strides_unchanged=True)


def statistics():
    return {w.name: dict(original_keys=dict(w.original_keys),
                         bucket_keys=dict(w.bucket_keys)) for w in WRAPPERS}
