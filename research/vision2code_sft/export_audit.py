# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Export and verify HuggingFace SFT inference checkpoints without training state."""

import json
import math
import os
import struct
import uuid
from pathlib import Path
from typing import Any


def _atomic_write_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        tmp.write_bytes(payload)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def tensor_inventory(root: Path) -> dict:
    """Read bounded safetensors headers and validate shard membership/offsets."""
    root = Path(root)
    index = root / "model.safetensors.index.json"
    mapping = json.loads(index.read_text())["weight_map"] if index.exists() else None
    shards = sorted(set(mapping.values())) if mapping else ["model.safetensors"]
    inventory = {}
    for shard in shards:
        path = root / shard
        if not path.resolve().is_relative_to(root.resolve()):
            raise ValueError("Export shard is outside its model directory")
        with path.open("rb") as stream:
            header_size = struct.unpack("<Q", stream.read(8))[0]
            if not 0 < header_size <= 32 * 1024**2:
                raise ValueError("Invalid safetensors header size")
            header = json.loads(stream.read(header_size))
        data_start = header_size + 8
        file_size = path.stat().st_size
        for name, tensor in header.items():
            if name == "__metadata__":
                continue
            if name in inventory or (mapping and mapping.get(name) != shard):
                raise ValueError("Duplicate tensor or inconsistent shard index")
            start, end = tensor["data_offsets"]
            if not 0 <= start <= end <= file_size - data_start:
                raise ValueError("Tensor offsets exceed its inference shard")
            inventory[name] = {**tensor, "path": path, "start": data_start + start}
    if mapping and set(inventory) != set(mapping):
        raise ValueError("The inference index and actual tensors differ")
    return inventory


def probe_bytes(tensor: dict) -> bytes:
    """Read three fixed, small windows across a tensor's flattened storage."""
    count = math.prod(tensor["shape"])
    size = tensor["data_offsets"][1] - tensor["data_offsets"][0]
    if not count or size % count:
        raise ValueError("Tensor has invalid or empty element storage")
    element_size = size // count
    width = min(32, count)
    positions = sorted({0, (count - width) // 2, count - width})
    with tensor["path"].open("rb") as stream:
        chunks = []
        for position in positions:
            stream.seek(tensor["start"] + position * element_size)
            chunks.append(stream.read(width * element_size))
    return b"".join(chunks)


def preserve_frozen_mtp_weights(
    original: Path, exported: Path, *, mtp_num_layers: int
) -> dict:
    """Retain original auxiliary MTP weights when the learner disabled that head."""
    from safetensors import safe_open
    from safetensors.torch import save_file

    source = tensor_inventory(original)
    result = tensor_inventory(exported)
    missing = sorted(set(source) - set(result))
    if set(result) - set(source) or any(not key.startswith("mtp.") for key in missing):
        raise ValueError("Export omitted or added active model tensors")
    if not missing:
        return {"frozen_original_mtp_tensors": [], "copied_bytes": 0}
    if mtp_num_layers != 0:
        raise ValueError("A trained MTP head cannot be replaced by original weights")
    filename = "model-frozen-mtp.safetensors"
    destination = exported / filename
    if destination.exists():
        raise FileExistsError(destination)
    tensors = {}
    for path in sorted({source[key]["path"] for key in missing}):
        with safe_open(str(path), framework="pt", device="cpu") as handle:
            for key in missing:
                if source[key]["path"] == path:
                    tensors[key] = handle.get_tensor(key)
    copied_bytes = sum(
        tensor.numel() * tensor.element_size() for tensor in tensors.values()
    )
    temporary = exported / f".{filename}.{uuid.uuid4().hex}.tmp"
    try:
        save_file(tensors, str(temporary), metadata={"format": "pt"})
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
    index_path = exported / "model.safetensors.index.json"
    index = json.loads(index_path.read_text())
    index["weight_map"].update({key: filename for key in missing})
    index["metadata"]["total_size"] += copied_bytes
    _atomic_write_bytes(index_path, (json.dumps(index, indent=2) + "\n").encode())
    return {"frozen_original_mtp_tensors": missing, "copied_bytes": copied_bytes}


def preserve_original_tokenizer(original: Path, exported: Path) -> dict:
    """Preserve native assets only after comparing complete tokenizer semantics."""
    from transformers import AutoTokenizer

    source = AutoTokenizer.from_pretrained(original, local_files_only=True)
    result = AutoTokenizer.from_pretrained(exported, local_files_only=True)
    source_backend = json.loads(source.backend_tokenizer.to_str())
    result_backend = json.loads(result.backend_tokenizer.to_str())
    if source_backend != result_backend or source.get_vocab() != result.get_vocab():
        raise ValueError("Export changed effective native tokenizer behavior")
    copied = []
    for filename in (
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "vocab.json",
        "merges.txt",
        "chat_template.jinja",
    ):
        path = original / filename
        if path.is_file():
            _atomic_write_bytes(exported / filename, path.read_bytes())
            copied.append(filename)
    return {
        "effective_tokenizer_equal": True,
        "original_assets_preserved": copied,
        "loader_class": type(source).__name__,
        "native_vocabulary_size": len(source),
    }


def preserve_original_model_config(original: Path, exported: Path) -> dict:
    """Keep the original inference config after checking serializer equivalence."""
    from transformers import AutoConfig

    source = AutoConfig.from_pretrained(original, local_files_only=True).to_dict()
    result = AutoConfig.from_pretrained(exported, local_files_only=True).to_dict()
    for config in (source, result):
        config.pop("_name_or_path", None)
        config.pop("transformers_version", None)
    if source != result:
        raise ValueError("Export changed the effective original model configuration")
    source_path = original / "config.json"
    result_path = exported / "config.json"
    before = json.loads(result_path.read_text())
    after = json.loads(source_path.read_text())
    _atomic_write_bytes(result_path, source_path.read_bytes())
    return {
        "effective_configuration_equal": True,
        "original_config_preserved": True,
        "serialized_config_before": before,
        "original_config": after,
    }


def audit_export(original: Path, exported: Path) -> dict:
    """Check native vocabulary/full model structure and observable weight changes."""
    before_config = json.loads((original / "config.json").read_text())
    after_config = json.loads((exported / "config.json").read_text())
    fields = {
        "": (
            "model_type",
            "architectures",
            "image_token_id",
            "vision_start_token_id",
            "vision_end_token_id",
            "tie_word_embeddings",
        ),
        "text_config": (
            "model_type",
            "vocab_size",
            "hidden_size",
            "num_hidden_layers",
            "num_attention_heads",
            "num_key_value_heads",
            "layer_types",
            "rope_parameters",
        ),
        "vision_config": (
            "model_type",
            "hidden_size",
            "depth",
            "patch_size",
            "spatial_merge_size",
        ),
    }
    for section, keys in fields.items():
        before = before_config.get(section, {}) if section else before_config
        after = after_config.get(section, {}) if section else after_config
        for key in keys:
            if before.get(key) != after.get(key):
                raise ValueError(f"Export changed model configuration: {section}.{key}")
    source = tensor_inventory(original)
    result = tensor_inventory(exported)
    if set(source) != set(result):
        raise ValueError("Export omitted or added model tensors")
    same_dtype = 0
    changed = []
    dtype_changes = []
    for name in sorted(source):
        before, after = source[name], result[name]
        if before["shape"] != after["shape"]:
            raise ValueError(f"Export changed tensor shape: {name}")
        if before["dtype"] != after["dtype"]:
            dtype_changes.append(name)
            continue
        same_dtype += 1
        if probe_bytes(before) != probe_bytes(after):
            changed.append(name)
    source_tokenizer = json.loads((original / "tokenizer.json").read_text())
    result_tokenizer = json.loads((exported / "tokenizer.json").read_text())
    for key in ("model", "added_tokens"):
        if source_tokenizer[key] != result_tokenizer[key]:
            raise ValueError("Export changed native tokenizer vocabulary or merges")
    for path in exported.rglob("*"):
        if path.is_file() and (
            path.suffix in {".pt", ".pth", ".bin", ".distcp"}
            or any(
                word in path.name.lower()
                for word in ("optimizer", "scheduler", "dataloader", "rng_state")
            )
        ):
            raise ValueError("Training state found in inference export")
    if not changed:
        raise ValueError("No policy change observed in the exported tensor probes")
    return {
        "status": "complete",
        "tensor_count": len(result),
        "same_dtype_tensors_probed": same_dtype,
        "changed_tensor_probe_count": len(changed),
        "changed_tensor_probes": changed,
        "dtype_changes_excluded_from_update_evidence": dtype_changes,
        "native_tokenizer_preserved": True,
        "training_state_absent": True,
        "inference_reload_validated": False,
        "probe_scope": "up_to_three_32_element_windows_per_same_dtype_tensor",
    }


def export_model(
    policy: Any,
    processor: Any,
    original: Path,
    destination: Path,
    *,
    mtp_num_layers: int,
) -> dict:
    """Use the native collective HF export, never the checkpoint/state writer."""
    weights = destination / "weights"
    policy.prepare_for_training()
    policy.save_inference_weights(str(weights))
    processor.save_pretrained(str(weights))
    preservation = {
        "mtp": preserve_frozen_mtp_weights(
            original, weights, mtp_num_layers=mtp_num_layers
        ),
        "config": preserve_original_model_config(original, weights),
        "tokenizer": preserve_original_tokenizer(original, weights),
    }
    audit = audit_export(original, weights)
    _atomic_write_bytes(
        destination / "inference_export_audit.json",
        (json.dumps(audit, indent=2) + "\n").encode(),
    )
    _atomic_write_bytes(
        destination / "inference_asset_preservation.json",
        (json.dumps(preservation, indent=2) + "\n").encode(),
    )
    return audit
