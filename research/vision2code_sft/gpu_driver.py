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
"""Native NeMo-RL full-parameter SFT of sealed complete trajectories on H800."""

import argparse
import json
import math
import os
import time
from pathlib import Path


def completion_target(manifest: dict, target_steps: int | None) -> tuple[int, int]:
    """Count complete real trajectories in the requested native batch prefix."""
    steps = manifest["steps_per_epoch"] if target_steps is None else target_steps
    if not 1 <= steps <= manifest["steps_per_epoch"]:
        raise ValueError("Requested training steps must fit the sealed epoch")
    if steps == manifest["steps_per_epoch"]:
        return steps, manifest["unique_samples"]
    end = min(steps * manifest["batch_size"], manifest["real_presentations"])
    return steps, len(set(manifest["order"][:end]))


def verify_delivered_prefix(
    delivered: list[int], *, resumed_steps: int, target_steps: int, dataset_size: int
) -> None:
    """Reject skipped, repeated or extra native trajectories at an early stop."""
    expected = range(resumed_steps * 64, min(target_steps * 64, dataset_size))
    if len(delivered) != len(expected) or set(delivered) != set(expected):
        raise ValueError(
            "The native loader did not deliver the requested prefix exactly once"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--ray-address")
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--resume-step", type=int)
    parser.add_argument(
        "--target-steps", type=int, help="Save and export at this update"
    )
    parser.add_argument("--export-only", action="store_true")
    parser.add_argument(
        "--stop-after",
        type=int,
        help="Qualification-only native checkpoint/resume boundary",
    )
    args = parser.parse_args()
    if args.target_steps is not None and args.stop_after is not None:
        parser.error("--target-steps and qualification --stop-after are exclusive")
    if args.export_only and (
        args.target_steps is None or args.resume_step != args.target_steps
    ):
        parser.error("--export-only requires --resume-step equal to --target-steps")
    if (
        not args.export_only
        and args.resume_step is not None
        and args.target_steps is not None
        and args.resume_step >= args.target_steps
    ):
        parser.error("Training resume must precede the target; use --export-only at it")
    campaign = args.campaign.resolve()
    raw = json.loads((campaign / "configs/sft.json").read_text())
    runtime = Path(raw.pop("fulltrace_runtime"))
    manifest = Path(raw.pop("fulltrace_dataset"))
    performance = raw.pop("fulltrace_performance", {})
    mtp_depth = int(raw["policy"]["megatron_cfg"].get("mtp_num_layers") or 0)
    os.environ.update(
        BLENDER_RUN_ROOT=str(campaign),
        V2C_MODEL_PATH=raw["policy"]["model_name"],
        V2C_MTP_CONVERSION_ROOT=str(
            campaign.parent / f"pretrained_mtp{mtp_depth}_cache"
        ),
        V2C_DATASET_HELPER_CACHE=str(campaign.parent / "dataset_helper_cache"),
        NEMO_RL_VENV_DIR=str(campaign / "venvs"),
        PYTHONDONTWRITEBYTECODE="1",
    )
    from codec import prepare_batch
    from fulltrace_dataset import FullTraceDataset
    from fulltrace_encode import write

    import nemo_rl.algorithms.sft as sft
    from nemo_rl.algorithms.utils import get_tokenizer
    from nemo_rl.distributed.ray_actor_environment_registry import (
        ACTOR_ENVIRONMENT_REGISTRY,
    )

    config = sft.MasterConfig.model_validate(raw)
    data = FullTraceDataset(
        manifest, defer_vision=performance.get("local_vision", False)
    )
    if performance.get("local_vision"):
        os.environ.update(
            V2C_SFT_MANIFEST=str(manifest),
            V2C_SFT_MANIFEST_SHA256=data.sha256,
        )
    m = data.manifest
    target_steps, target_trajectories = completion_target(m, args.target_steps)
    p = get_tokenizer(config.policy["tokenizer"], get_processor=True)
    sft.prepare_sft_batch = prepare_batch
    if config.sft.only_unmask_final or config.policy["train_global_batch_size"] != 64:
        raise ValueError(
            "Complete-trajectory native loss and batch size 64 are required"
        )
    if (
        config.sft.max_num_steps != m["steps_per_epoch"]
        or config.sft.max_num_epochs != 1
    ):
        raise ValueError("Run horizon must match the sealed one-epoch schedule")
    if args.preflight_only:
        batch = sft._build_sft_collate_fn(config.policy)([data[0], data[len(data) - 1]])
        prepared = prepare_batch(
            batch,
            tokenizer=p.tokenizer,
            only_unmask_final=False,
            make_sequence_length_divisible_by=64,
        )
        if not prepared["token_mask"].any() or "pixel_values" not in prepared:
            raise ValueError("Native targets or image pixels disappeared")
        write(
            campaign / "data_preflight.json",
            dict(
                passed=True,
                manifest_sha256=data.sha256,
                lengths=prepared["input_lengths"].tolist(),
                sample_mask=prepared["sample_mask"].tolist(),
            ),
        )
        return
    from dataset_helper_cache import install

    install()
    # shared storage flock does not serialize writers across these nodes. Finish the
    # shared extension before any remote learner can enter compile_helpers.
    from megatron.core.datasets import utils as dataset_utils

    dataset_utils.compile_helpers()
    ACTOR_ENVIRONMENT_REGISTRY[config.policy["worker_extension_cls_fqn"]] = os.environ.get(
        "V2C_LEARNER_PYTHON", str(runtime / "mcore_fast/bin/python")
    )
    import ray

    ray.init(
        address=args.ray_address,
        log_to_driver=True,
        runtime_env={"env_vars": dict(os.environ)},
    )
    nodes = [n for n in ray.nodes() if n["Alive"]]
    expected = config.cluster.num_nodes * config.cluster.gpus_per_node
    if (
        len(nodes) != config.cluster.num_nodes
        or sum(n["Resources"].get("GPU", 0) for n in nodes) != expected
    ):
        raise ValueError("Ray must own exactly the configured dedicated GPU allocation")
    original_timeout = sft.TimeoutChecker
    pause = campaign / "PAUSE_AND_CHECKPOINT"

    class ControlledTimeout(original_timeout):
        def would_save(self):
            return pause.exists() or super().would_save()

    sft.TimeoutChecker = ControlledTimeout
    policy = loader = None
    try:
        policy, cluster, loader, val, loss, logger, checkpointer, state, config = (
            sft.setup(config, p, data, None)
        )
        if len(loader) != m["steps_per_epoch"]:
            raise ValueError(
                "Native DataLoader horizon differs from the sealed trajectory schedule"
            )
        if args.resume_step is None:
            if state.total_steps:
                raise ValueError(
                    "Fresh SFT must initialize from original pretrained weights"
                )
        else:
            weights, optimizer = checkpointer.get_resume_paths(
                checkpointer.get_latest_checkpoint_path()
            )
            if (
                state.total_steps != args.resume_step
                or weights is None
                or optimizer is None
                or state.consumed_samples != 64 * args.resume_step
                or state.step != args.resume_step % len(loader)
                or state.epoch != 0
            ):
                raise ValueError(
                    "Recovery must restore the exact native model and optimizer checkpoint"
                )
        write(
            campaign / "ready.json",
            dict(
                gpus=expected,
                manifest_sha256=data.sha256,
                mode=m["mode"],
                trajectories=m["unique_samples"],
                global_batch_size=64,
                steps=m["steps_per_epoch"],
                resumed_step=args.resume_step,
                target_steps=target_steps,
                export_only=args.export_only,
                mtp_depth=mtp_depth,
                source_epoch=1,
                template="actual_checkpoint_native",
                targets_truncated=False,
            ),
        )
        proofs = ray.get(
            policy.worker_group.run_all_workers_single_data("validate_mtp_model")
        )
        owners = (
            expected // config.policy["megatron_cfg"]["pipeline_model_parallel_size"]
            if mtp_depth
            else 0
        )
        if sum(bool(v["owns_mtp"]) for v in proofs) != owners or not all(
            v["passed"] for v in proofs
        ):
            raise ValueError("Native repeated MTP model qualification failed")
        write(
            campaign / "mtp_models.json", dict(passed=True, owners=owners, ranks=proofs)
        )
        if not (campaign / "nll_qualification.json").exists():
            proofs = ray.get(
                policy.worker_group.run_all_workers_single_data("validate_nll")
            )
            write(campaign / "nll_qualification.json", dict(passed=True, ranks=proofs))
        from thread_prefetch import PrefetchLoader

        loader = PrefetchLoader(loader)
        started, resumed_steps, steps = (
            time.time(),
            state.total_steps,
            [state.total_steps],
        )
        original_train = policy.train

        def observed_train(*a, **kw):
            result = original_train(*a, **kw)
            steps[0] += 1

            def plain(value):
                if isinstance(value, dict):
                    return {k: plain(v) for k, v in value.items()}
                if isinstance(value, (tuple, list)):
                    return [plain(v) for v in value]
                return value.tolist() if hasattr(value, "tolist") else value

            metrics = plain(result)
            for key in ("loss", "grad_norm"):
                values = (
                    metrics[key] if isinstance(metrics[key], list) else [metrics[key]]
                )
                if not all(math.isfinite(float(v)) for v in values):
                    raise ValueError("Nonfinite native " + key)
            start = (steps[0] - 1) * 64
            expected_tokens = sum(
                m["rows"][ident]["supervised_tokens"]
                for ident in m["order"][
                    start : min(start + 64, m["real_presentations"])
                ]
            )
            progress = dict(
                time=time.time(),
                step=steps[0],
                total=m["steps_per_epoch"],
                expected_primary_loss_tokens=expected_tokens,
                elapsed=time.time() - started,
                metrics=metrics,
            )
            write(campaign / "training_progress.json", progress)
            with (campaign / "training_steps.jsonl").open("a") as stream:
                stream.write(json.dumps(progress) + "\n")
            if args.stop_after is not None and steps[0] >= args.stop_after:
                pause.touch(exist_ok=True)
            if args.target_steps is not None and steps[0] >= target_steps:
                pause.touch(exist_ok=True)
            return result

        policy.train = observed_train
        with checkpointer:
            if not args.export_only:
                sft.sft_train(
                    policy,
                    loader,
                    val,
                    p.tokenizer,
                    loss,
                    config,
                    logger,
                    checkpointer,
                    state,
                )
        if state.total_steps != target_steps:
            if pause.exists() and args.target_steps is None:
                write(
                    campaign / "paused_checkpoint.json",
                    dict(step=state.total_steps, manifest_sha256=data.sha256),
                )
                return
            raise RuntimeError("The requested SFT update count did not finish")
        if not args.export_only:
            verify_delivered_prefix(
                loader.delivered_indices,
                resumed_steps=resumed_steps,
                target_steps=target_steps,
                dataset_size=len(data),
            )
        checkpoints = sorted(
            p for p in (campaign / "checkpoints").glob("step_*") if p.is_dir()
        )
        if len(checkpoints) != 1:
            raise ValueError(
                "Checkpoint retention must leave exactly the latest model and optimizer"
            )
        weights, optimizer = checkpointer.get_resume_paths(checkpoints[0])
        if weights is None or optimizer is None:
            raise ValueError("The final native checkpoint must contain optimizer state")
        from export_audit import export_model

        destination = campaign / "sft_model"
        destination.mkdir(exist_ok=False)
        audit = export_model(
            policy,
            p,
            Path(config.policy["model_name"]),
            destination,
            mtp_num_layers=mtp_depth,
        )
        write(
            campaign / "sft_completed.json",
            dict(
                time=time.time(),
                steps=state.total_steps,
                mode=m["mode"],
                trajectories=target_trajectories,
                planned_trajectories=m["unique_samples"],
                planned_steps=m["steps_per_epoch"],
                completion_reason="full_epoch"
                if target_steps == m["steps_per_epoch"]
                else "requested_step_limit",
                export_only=args.export_only,
                manifest_sha256=data.sha256,
                weights=str(destination / "weights"),
                checkpoint=str(checkpoints[0]),
                export_audit=audit,
            ),
        )
    finally:
        if loader is not None and hasattr(loader, "close"):
            loader.close()
        if policy is not None:
            policy.shutdown()
        ray.shutdown()


if __name__ == "__main__":
    main()
