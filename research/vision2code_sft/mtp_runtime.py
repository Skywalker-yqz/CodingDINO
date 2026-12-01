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

"""Per-worker MTP model, conversion-cache and gradient evidence."""

import json
import math
import os
from pathlib import Path


def before_model_setup(depth=3):
    import nemo_rl.models.megatron.setup as setup

    root = os.environ["V2C_MTP_CONVERSION_ROOT"]
    Path(root).mkdir(parents=True, exist_ok=True)
    # Upstream's default initial-checkpoint path depends on model name, not
    # the MTP geometry. An isolated cache prevents loading the MTP=0 edition.
    setup.get_megatron_checkpoint_dir = lambda: root
    if depth == 0:
        return dict(depth=0, disabled=True, isolated_initial_checkpoint_root=root)
    if depth != 3:
        raise ValueError("Supported SFT MTP depths are zero or three")
    from mtp_support import install

    contract = install()
    from mtp_vlm import install as install_vlm

    return dict(contract, isolated_initial_checkpoint_root=root, vlm=install_vlm())


def validate_model(worker):
    from megatron.core.transformer.multi_token_prediction import (
        MultiTokenPredictionBlock,
    )

    config = worker._get_model_config()
    assert worker.delegate_mtp_loss_mask_to_model is True
    assert config.gradient_accumulation_fusion is False
    assert config.mtp_num_layers == 3
    assert config.mtp_use_repeated_layer is True
    assert config.mtp_loss_scaling_factor == 0.1
    assert config.mtp_detach_heads is False
    blocks = [
        (n, m)
        for n, m in worker.model.named_modules()
        if isinstance(m, MultiTokenPredictionBlock)
    ]
    assert all(len(m.layers) == 1 for _, m in blocks)
    parameters = [
        (n, p)
        for n, p in worker.model.named_parameters()
        if ".mtp." in n or n.startswith("mtp.")
    ]
    lora = worker.cfg["megatron_cfg"].get("peft", {}).get("enabled", False)
    trainable = [(n, p) for n, p in parameters if p.requires_grad]
    if lora:
        assert bool(trainable) == bool(parameters)
        assert all(".adapter." in n for n, _ in trainable)
        assert all(p.requires_grad == (".adapter." in n) for n, p in parameters)
    else:
        assert all(p.requires_grad for _, p in parameters)
    assert bool(parameters) == bool(blocks)
    model_root = Path(worker.cfg["model_name"])
    index = json.loads((model_root / "model.safetensors.index.json").read_text())
    pretrained_keys = [n for n in index["weight_map"] if n.startswith("mtp.")]
    assert len(pretrained_keys) >= 15
    result = dict(
        passed=True,
        rank=worker.rank,
        owns_mtp=bool(parameters),
        physical_layers=sum(len(m.layers) for _, m in blocks),
        prediction_depths=3,
        pretrained_mtp_keys=pretrained_keys,
        parameters=[dict(name=n, shape=list(p.shape)) for n, p in parameters],
        trainable_mtp_parameters=sum(p.numel() for _, p in trainable),
        adaptation="lora" if lora else "full_parameter",
        contract=worker._mtp_runtime_contract,
    )
    root = Path(os.environ["BLENDER_RUN_ROOT"]) / "mtp_validation"
    root.mkdir(exist_ok=True)
    (root / f"rank_{worker.rank}.json").write_text(json.dumps(result, indent=2))
    return result


def collect_after_step(worker):
    import torch

    calls = getattr(worker, "_mtp_audit_calls", 0) + 1
    worker._mtp_audit_calls = calls
    if calls > 2:
        return
    stats = []
    total = 0.0
    for name, parameter in worker.model.named_parameters():
        if ".mtp." not in name and not name.startswith("mtp."):
            continue
        if not parameter.requires_grad:
            continue
        gradient = getattr(parameter, "main_grad", None)
        if gradient is None:
            gradient = parameter.grad
        if gradient is None:
            raise ValueError("MTP parameter has no gradient: " + name)
        flat = gradient.detach().reshape(-1)
        squared = torch.zeros((), device=flat.device, dtype=torch.float32)
        finite = torch.ones((), device=flat.device, dtype=torch.bool)
        for offset in range(0, flat.numel(), 1024 * 1024):
            part = flat[offset : offset + 1024 * 1024].float()
            squared += part.square().sum()
            finite &= torch.isfinite(part).all()
        value = float(squared)
        if not bool(finite) or not math.isfinite(value):
            raise ValueError("Nonfinite MTP gradient: " + name)
        stats.append(dict(name=name, squared_norm=value, finite=True))
        total += value
    local_counts = worker._mtp_local_counts.tolist()
    if stats and sum(local_counts[1:]) > 0 and total <= 0:
        raise ValueError("MTP enabled but all its gradients are zero")
    batch_size = worker.cfg["train_global_batch_size"]
    if worker.scheduler.num_steps % batch_size:
        raise ValueError("Native optimizer cursor is not on a global-batch boundary")
    global_step = worker.scheduler.num_steps // batch_size
    root = Path(os.environ["BLENDER_RUN_ROOT"]) / "mtp_gradients"
    root.mkdir(exist_ok=True)
    (root / f"rank_{worker.rank}_step_{global_step}.json").write_text(
        json.dumps(
            dict(
                passed=True,
                global_step=global_step,
                local_audit_call=calls,
                rank=worker.rank,
                owns_mtp=bool(stats),
                squared_norm=total,
                gradients=stats,
                local_batch_target_counts=local_counts,
                global_batch_target_counts=worker._mtp_global_counts.tolist(),
                scope="Post-update local gradient buffers; zero-target DP shards may have zero local gradients",
            ),
            indent=2,
        )
    )


def prepare_step(worker, data):
    import torch
    import torch.distributed as dist
    from megatron.core import parallel_state as ps

    ids = data["input_ids"]
    mask = data["token_mask"]
    sample = data["sample_mask"].reshape(-1, 1).to(mask.device)
    counts = [(mask[:, 1:] * sample).sum()]
    for depth in range(1, 4):
        length = mask.shape[1] - depth - 1
        target = mask[:, depth + 1 :]
        valid = torch.ones_like(target, dtype=torch.bool)
        for j in range(1, depth + 1):
            conditioning = ids[:, j : j + length]
            valid &= (conditioning != 248056) & (conditioning != 248057)
        counts.append((target * valid * sample).sum())
    values = (
        torch.stack(counts)
        .float()
        .to(torch.device("cuda", torch.cuda.current_device()))
    )
    worker._mtp_local_counts = values.clone()
    dist.all_reduce(values, group=ps.get_data_parallel_group())
    worker._mtp_global_counts = values
    seen = set()
    configs = [worker._get_model_config()]
    configs += [getattr(module, "config", None) for module in worker.model.modules()]
    worker._mtp_normalization_configs = []
    for cfg in configs:
        if cfg is None or id(cfg) in seen or not getattr(cfg, "mtp_num_layers", 0):
            continue
        seen.add(id(cfg))
        cfg._v2c_global_mtp_counts = values
        worker._mtp_normalization_configs.append(cfg)


def clear_step(worker):
    for cfg in getattr(worker, "_mtp_normalization_configs", []):
        if hasattr(cfg, "_v2c_global_mtp_counts"):
            delattr(cfg, "_v2c_global_mtp_counts")
    worker._mtp_normalization_configs = []
