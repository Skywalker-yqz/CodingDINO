"""Task-owned, bounded metadata audit of native Megatron-to-vLLM refits.

No tensor payloads or training state are persisted. The observer records SHA256
of raw bytes before transport and at receipt, and checks the actual live bulk
parameter and cached reference after native loading/finalization.
"""

import json
import os
import socket
from pathlib import Path
from typing import Any

import torch

from nemo_rl.utils.packed_tensor import get_target_packed_tensor_size
from vision2code_agentic_rl.config import ExperimentConfig
from vision2code_agentic_rl.harness.common.workspace import atomic_write
from vision2code_agentic_rl.training.refit_signature import prepare_staging, signature

_G_VERSION = 0


class RefitAudit:
    """One real refit, identified by process-local monotonic version."""

    def __init__(
        self, role: str, worker: Any, *, transport: str = "nccl_reshard"
    ) -> None:
        global _G_VERSION
        _G_VERSION += 1
        root = Path(os.environ["SVG_REFIT_AUDIT_DIR"])
        allowed = Path(
            os.environ.get(
                "SVG_TASK_STORAGE_ROOT", str(ExperimentConfig().task_storage_root)
            )
        )
        if not root.resolve().is_relative_to(allowed.resolve()):
            raise ValueError("Refit audits must remain under the task storage budget")
        self.worker = worker
        self.role = role
        self.transport = transport
        self.version = _G_VERSION + int(os.environ["SVG_REFIT_AUDIT_VERSION_OFFSET"])
        self.root = root
        self.records: list[dict[str, Any]] = []
        self.source_gdn_norms: dict[str, torch.Tensor] = {}
        if role == "source" and getattr(worker, "logprob_alignment", None) == "bf16_v1":
            self.source_gdn_norms = {
                task.mapping.hf_param: task.param_weight
                for task in worker.refit_conversion_tasks
                if isinstance(task.mapping.hf_param, str)
                and task.mapping.hf_param.endswith(".linear_attn.norm.weight")
                and task.param_weight is not None
            }
        if torch.cuda.is_available():
            prepare_staging(torch.device("cuda", torch.cuda.current_device()))
        self.initial_names = {}
        if role == "receiver":
            self.initial_names = {
                id(p): name for name, p in worker.model_runner.model.named_parameters()
            }
        self.initial_ptrs = {}
        if role == "receiver":
            self.initial_ptrs = {
                name: p.data_ptr()
                for name, p in worker.model_runner.model.named_parameters()
            }
        self.path = (
            root
            / f"version_{self.version:04d}"
            / f"{role}_{socket.gethostname()}_{os.getpid()}.json"
        )
        if transport in {"collective", "ipc"}:
            self.inventory = (
                worker._svg_collective_inventory
                if role == "source"
                else worker.state_dict_info
            )
        else:
            self.inventory = worker.nccl_reshard_refit_info

    def bulk(
        self,
        name: str,
        tensor: torch.Tensor,
        info: dict,
        spec: Any = None,
        context: Any = None,
    ) -> None:
        record = {
            "stage": "bulk",
            "name": name,
            **signature(tensor),
            "global_shape": list(info["global_shape"]),
            "src_placements": [str(p) for p in info["src_placements"]],
            "dst_placements": [str(p) for p in info["dst_placements"]],
        }
        if self.role == "source":
            from megatron.core import parallel_state as ps

            record.update(
                tp_rank=ps.get_tensor_model_parallel_rank(),
                pp_rank=ps.get_pipeline_model_parallel_rank(),
                dp_rank=ps.get_data_parallel_rank(),
            )
        else:
            from vllm.distributed import (
                get_tensor_model_parallel_rank,
                get_tensor_model_parallel_world_size,
            )

            record["tp_rank"] = get_tensor_model_parallel_rank()
            dst_shards = get_tensor_model_parallel_world_size()
            src_axes = [
                index
                for index, placement in enumerate(info["src_placements"])
                if placement.is_shard()
            ]
            if len(src_axes) != 1:
                raise ValueError(f"Unexpected dense source shard layout: {name}")
            src_shards = info["src_mesh_info"].mesh.shape[src_axes[0]]
            if src_shards % dst_shards:
                raise ValueError(
                    f"Unsupported dense TP audit: {src_shards}->{dst_shards}"
                )
            shard_axes = [p.dim for p in info["dst_placements"] if p.is_shard()]
            if len(shard_axes) != 1:
                raise ValueError(f"Unexpected dense destination shard layout: {name}")
            axis = shard_axes[0]
            record["source_sized_chunks"] = [
                signature(piece)
                for piece in torch.chunk(tensor, src_shards // dst_shards, dim=axis)
            ]
            region = context.extra.get("region") if context.extra is not None else None
            live = region if region is not None else spec.base
            record["live_parameter_matches_received"] = bool(torch.equal(live, tensor))
            record["native_name"] = self.initial_names.get(id(spec.base))
            if not record["live_parameter_matches_received"]:
                self.records.append(record)
                self.finish()
                raise RuntimeError(
                    f"Actual live FFN parameter did not receive refit: {name}"
                )
        self.records.append(record)

    def misc(self, weights: list[tuple[str, torch.Tensor]]) -> None:
        for name, tensor in weights:
            if name in self.source_gdn_norms:
                raw = self.source_gdn_norms[name].detach()
                match = raw.dtype == tensor.dtype and torch.equal(
                    tensor, raw.to(device=tensor.device)
                )
                self.records.append(
                    {
                        "stage": "source_GDN_norm",
                        "name": name,
                        "exact_raw_parameter_values": match,
                        "parameter_dtype": str(raw.dtype),
                    }
                )
                if not match:
                    self.finish()
                    raise RuntimeError(
                        f"Aligned GDN refit must export raw learner norm values: {name}"
                    )
            self.records.append({"stage": "misc", "name": name, **signature(tensor)})

    def loaded(
        self, weights: list[tuple[str, torch.Tensor]], names: set[str] | None
    ) -> None:
        model = self.worker.model_runner.model
        params = dict(model.named_parameters())
        record = {
            "stage": "native_loader",
            "input_names": [name for name, _ in weights],
            "loaded_names": None if names is None else sorted(names),
            "loaded_parameter_metadata": {
                name: {
                    "shape": list(params[name].shape),
                    "dtype": str(params[name].dtype),
                    "data_ptr": params[name].data_ptr(),
                }
                for name in (names or ())
                if name in params
            },
        }
        self.records.append(record)
        # A_log is intentionally FP32 in vLLM; compare values after the
        # documented BF16->FP32 cast and actual TP slice, not mismatched bytes.
        from vllm.distributed import (
            get_tensor_model_parallel_rank,
            get_tensor_model_parallel_world_size,
        )

        rank = get_tensor_model_parallel_rank()
        tp_size = get_tensor_model_parallel_world_size()
        for hf_name, tensor in weights:
            is_norm = hf_name.endswith(".linear_attn.norm.weight")
            if not is_norm and not hf_name.endswith((".A_log", ".dt_bias")):
                continue
            suffix = hf_name.split("language_model.")[-1]
            candidates = [name for name in params if name.endswith(suffix)]
            if len(candidates) != 1:
                raise RuntimeError(
                    f"Cannot resolve actual GDN parameter: {hf_name}: {candidates}"
                )
            live = params[candidates[0]]
            expected = (
                tensor if is_norm else torch.chunk(tensor, tp_size, dim=0)[rank]
            ).to(live.dtype)
            match = torch.equal(live, expected)
            self.records.append(
                {
                    "stage": "actual_GDN_norm" if is_norm else "actual_GDN",
                    "name": hf_name,
                    "native_name": candidates[0],
                    "exact_values_after_native_cast": match,
                    "native_dtype": str(live.dtype),
                    "native_shape": list(live.shape),
                }
            )
            if not match:
                self.finish()
                raise RuntimeError(f"GDN vector was not correctly loaded: {hf_name}")

    def finish(self) -> None:
        stale = []
        pointer_changes = []
        if self.role == "receiver":
            live = dict(self.worker.model_runner.model.named_parameters())
            if self.transport == "nccl_reshard":
                for name, spec in self.worker.hf_to_local_param_map.specs.items():
                    native_name = self.initial_names.get(id(spec.base))
                    if native_name is not None and (
                        native_name not in live or live[native_name] is not spec.base
                    ):
                        stale.append({"hf_name": name, "native_name": native_name})
            else:
                for name, param in getattr(
                    self.worker, "_nrl_named_parameters", {}
                ).items():
                    if name not in live or live[name] is not param:
                        stale.append({"native_name": name})
            pointer_changes = [
                name
                for name, param in live.items()
                if name in self.initial_ptrs
                and param.data_ptr() != self.initial_ptrs[name]
            ]
        if self.transport in {"collective", "ipc"}:
            expected = set(self.inventory)
        else:
            expected = {
                name
                for layer in self.inventory["layer_names"]
                for name in [
                    p["name"] for p in self.inventory["per_layer_params"][layer]
                ]
            }
            expected.update(self.inventory["misc_meta"])
        original = json.loads(
            (ExperimentConfig().model_path / "model.safetensors.index.json").read_text()
        )["weight_map"]
        missing = sorted(
            name
            for name in original
            if not name.startswith("mtp.") and name not in expected
        )
        result = {
            "role": self.role,
            "version": self.version,
            "transport": self.transport,
            "host": socket.gethostname(),
            "pid": os.getpid(),
            "expected_exported_names": sorted(expected),
            "missing_original_non_MTP_names": missing,
            "stale_cached_parameter_objects": stale,
            "post_load_storage_pointer_changes": pointer_changes,
            "all_live_parameter_names": sorted(live)
            if self.role == "receiver"
            else None,
            "records": self.records,
            "weights_saved": False,
            "audit_overhead_in_refit_timings": True,
            "packed_target_bytes": get_target_packed_tensor_size(),
        }
        atomic_write(self.path, (json.dumps(result, indent=2) + "\n").encode())
        print(
            f"SVG_REFIT_AUDIT {self.path} records={len(self.records)} missing={len(missing)} stale={len(stale)}",
            flush=True,
        )
        if missing or stale:
            raise RuntimeError(
                "Native refit coverage or live parameter-reference audit failed"
            )


def verify_refit_manifests(
    root: Path, version: int, *, source_workers: int, receiver_workers: int
) -> dict[str, Any]:
    """Fail before generation if any source shard, receipt or live key is missing."""
    records = [
        json.loads(path.read_text())
        for path in (root / f"version_{version:04d}").glob("*.json")
    ]
    sources = [r for r in records if r["role"] == "source"]
    receivers = [r for r in records if r["role"] == "receiver"]
    if len(sources) != source_workers or len(receivers) != receiver_workers:
        raise RuntimeError(
            f"Incomplete refit audit: source{len(sources)}/{source_workers}, receiver{len(receivers)}/{receiver_workers}"
        )
    common_target = int(os.environ["NRL_REFIT_BUFFER_SIZE_BYTES"])
    if {r.get("packed_target_bytes") for r in records} != {common_target}:
        raise RuntimeError("Native refit participants used different packet boundaries")
    source_shards: dict[tuple[str, int], set[str]] = {}
    source_misc = {}
    source_norm_checked = 0
    for worker in sources:
        if (
            worker["missing_original_non_MTP_names"]
            or worker["stale_cached_parameter_objects"]
        ):
            raise RuntimeError("Source refit parameter inventory is incomplete")
        for record in worker["records"]:
            if record["stage"] == "bulk":
                source_shards.setdefault(
                    (record["name"], record["tp_rank"]), set()
                ).add(record["sha256"])
            elif record["stage"] == "misc":
                if record["name"] in source_misc and (
                    worker["transport"] != "ipc"
                    or source_misc[record["name"]] != record["sha256"]
                ):
                    raise RuntimeError(
                        "Duplicate or inconsistent source misc weight name"
                    )
                source_misc[record["name"]] = record["sha256"]
            elif record["stage"] == "source_GDN_norm":
                if not record["exact_raw_parameter_values"]:
                    raise RuntimeError("Source exported shifted GDN norm values")
                source_norm_checked += 1
    if any(len(values) != 1 for values in source_shards.values()):
        raise RuntimeError(
            "Megatron DP replicas contain different exported parameter shards"
        )
    bulk_checked = misc_checked = live_checked = norm_checked = 0
    for worker in receivers:
        if (
            worker["missing_original_non_MTP_names"]
            or worker["stale_cached_parameter_objects"]
        ):
            raise RuntimeError(
                "Receiver refit inventory or cached references are incomplete"
            )
        received_names = set()
        covered_live = set()
        for record in worker["records"]:
            stage = record["stage"]
            if stage == "bulk":
                received_names.add(record["name"])
                if not record["live_parameter_matches_received"]:
                    raise RuntimeError(
                        "Live bulk parameter differs from received bytes"
                    )
                if record["native_name"] is not None:
                    covered_live.add(record["native_name"])
                for offset, piece in enumerate(record["source_sized_chunks"]):
                    key = (
                        record["name"],
                        record["tp_rank"] * len(record["source_sized_chunks"]) + offset,
                    )
                    if source_shards.get(key) != {piece["sha256"]}:
                        raise RuntimeError(
                            f"Megatron-to-vLLM bulk shard checksum mismatch: {key}"
                        )
                    bulk_checked += 1
            elif stage == "misc":
                received_names.add(record["name"])
                if source_misc.get(record["name"]) != record["sha256"]:
                    raise RuntimeError(
                        f"Megatron-to-vLLM misc checksum mismatch: {record['name']}"
                    )
                misc_checked += 1
            elif stage == "native_loader":
                if record["loaded_names"] is None:
                    raise RuntimeError(
                        "Native loader did not report loaded parameter keys"
                    )
                covered_live.update(record["loaded_names"])
            elif stage == "actual_GDN":
                if not record["exact_values_after_native_cast"]:
                    raise RuntimeError("Actual GDN vector mismatch after loading")
                live_checked += 1
            elif stage == "actual_GDN_norm":
                if not record["exact_values_after_native_cast"]:
                    raise RuntimeError("Actual GDN norm mismatch after loading")
                norm_checked += 1
        if received_names != set(worker["expected_exported_names"]):
            raise RuntimeError("Receiver did not observe every exported HF parameter")
        missing_live = set(worker["all_live_parameter_names"]) - covered_live
        if missing_live:
            raise RuntimeError(
                f"Actual vLLM parameter keys were not loaded: {sorted(missing_live)[:10]}"
            )
    summary = {
        "version": version,
        "source_workers": len(sources),
        "receiver_workers": len(receivers),
        "bulk_shard_checks": bulk_checked,
        "misc_parameter_checks": misc_checked,
        "actual_GDN_vector_checks": live_checked,
        "actual_GDN_norm_checks": norm_checked,
        "actual_source_GDN_norm_checks": source_norm_checked,
        "all_transport_and_loaded_key_checks_passed": True,
        "all128_common_packed_target_bytes": common_target,
        "limitation": "Transport bytes, live bulk parameters if resharding, and actual GDN vectors verified. Other native keys are covered by loaded-key reports; arbitrary loader value permutations still require semantic validation.",
    }
    atomic_write(
        root / f"version_{version:04d}_verification.json",
        (json.dumps(summary, indent=2) + "\n").encode(),
    )
    print("SVG_REFIT_VERIFIED " + json.dumps(summary), flush=True)
    return summary
