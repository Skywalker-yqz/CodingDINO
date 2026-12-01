# SPDX-License-Identifier: Apache-2.0
"""Self-contained base RL recipe and GPU reward service qualification for Vision2Code."""

import json
from pathlib import Path
import time
from urllib.request import ProxyHandler, build_opener

from PIL import Image

from nemo_rl_runtime.trajectory_retention import configure_trajectory_retention
from vision2code_agentic_rl.harness.common.workspace import atomic_write
from vision2code_agentic_rl.paths import PROJECT_ROOT
from vision2code_agentic_rl.rewards.dino import DinoServiceConfig, RemoteDinoScorer


def prepare_run_directory(root: Path) -> None:
    """Accept an empty or precreated logs directory, but never reuse an existing run."""
    if root.is_symlink():
        raise ValueError("Training run directory cannot be a symlink")
    root.mkdir(parents=True, exist_ok=True)
    entries = list(root.iterdir())
    if entries:
        logs = root / "logs"
        if (
            entries != [logs]
            or logs.is_symlink()
            or not logs.is_dir()
            or any(logs.iterdir())
        ):
            raise FileExistsError(f"Training requires a fresh run directory: {root}")


def configure_capture_storage(block: dict, run_dir: Path) -> None:
    """Point Gym token capture and lineage store to the same run-owned directory."""
    capture_dir = str(run_dir / "gym_token_capture")
    block.update(dir=capture_dir, lineage_store_kwargs={"root": capture_dir})


def configure_bf16_alignment(policy: dict, *, context_tokens: int) -> None:
    """Align Megatron learner and compiled vLLM arithmetic on Hopper H800."""
    policy["precision"] = "bfloat16"
    learner = policy["megatron_cfg"]
    learner.update(
        tensor_model_parallel_size=4,
        pipeline_model_parallel_size=1,
        context_parallel_size=4,
        mtp_num_layers=0,
        skip_getting_attention_mask_from_dataset=True,
        attention_backend="flash",
        pipeline_dtype="float32",
        vision_recompute_granularity="full",
        vision_recompute_method="uniform",
        vision_recompute_num_layers=3,
        use_fused_linear_logprobs=False,
    )
    learner["model_overrides"].update(
        fp32_residual_connection=True,
        flash_attention_version=2,
        cp_comm_type="all_gather",
        vision_dp_when_cp=True,
    )
    learner["optimizer"].update(bf16=True, fp16=False)
    learner["env_vars"].update(
        SVG_LOGPROB_ALIGNMENT="bf16_v1",
        NVTE_FLASH_ATTN="1",
        NVTE_FUSED_ATTN="0",
        NVTE_UNFUSED_ATTN="0",
        NVTE_FLASH_ATTN_V2="1",
        NVTE_FLASH_ATTN_V3="0",
        NVTE_FLASH_ATTN_V4="0",
    )
    splits = 16 if context_tokens >= 163840 else 12
    rollout = policy["generation"]
    rollout["vllm_cfg"].update(
        precision="bfloat16",
        tensor_parallel_size=4,
        gpu_memory_utilization=0.8,
        reset_encoder_cache_after_weight_update=True,
        enforce_eager=False,
        enable_prefix_caching=True,
    )
    rollout["vllm_cfg"]["env_vars"]["VLLM_FLASHINFER_ALLREDUCE_BACKEND"] = "trtllm"
    rollout["vllm_kwargs"].update(
        max_num_seqs=16,
        max_num_batched_tokens=8192,
        reasoning_parser="qwen3",
        speculative_config=dict(
            method="mtp",
            num_speculative_tokens=3,
            rejection_sample_method="standard",
        ),
        mamba_cache_mode="align",
        mm_processor_cache_gb=0,
        worker_cls="vision2code_agentic_rl.inference.precision_worker.PrecisionWorker",
        block_size=1600,
        mamba_ssm_cache_dtype="float32",
        compilation_config={"pass_config": {"fuse_allreduce_rms": False}},
        attention_config={
            "flash_attn_version": 4,
            "flash_attn_max_num_splits_for_cuda_graph": splits,
        },
        hf_overrides={"head_dtype": "bfloat16"},
        async_scheduling=True,
    )


def build_base_rl_config(
    run_dir: Path,
    config_dir: Path,
    *,
    context_tokens: int = 163840,
    num_nodes: int = 16,
    gpus_per_node: int = 8,
) -> dict:
    """Create a clean SingleController base config for Vision2Code RL."""
    config = json.loads(
        (PROJECT_ROOT / "configs/rl/base_template.json").read_text()
    )
    config.pop("svg_historical_validation_data", None)
    config.pop("svg_validation_concurrency", None)
    config["cluster"].update(num_nodes=num_nodes, gpus_per_node=gpus_per_node)
    policy = config["policy"]
    policy.pop("pretrained_checkpoint", None)
    policy.update(
        train_global_batch_size=256,
        max_total_sequence_length=context_tokens,
        make_sequence_length_divisible_by=32,
        worker_extension_cls_fqn="vision2code_agentic_rl.training.worker.LearnerWorker",
    )
    policy["sequence_packing"].update(
        enabled=True,
        max_sequences_per_bin=1,
        train_mb_tokens=context_tokens,
        logprob_mb_tokens=context_tokens,
    )
    generation = policy["generation"]
    generation["colocated"] = dict(
        enabled=True, resources=dict(num_nodes=num_nodes, gpus_per_node=gpus_per_node)
    )
    generation["max_new_tokens"] = 16384
    generation["vllm_cfg"]["max_model_len"] = context_tokens
    generation["vllm_cfg"]["http_server_serving_chat_kwargs"].update(
        reasoning_parser="qwen3",
        default_chat_template_kwargs={"enable_thinking": False, "preserve_thinking": True},
    )
    config["grpo"].update(
        num_prompts_per_step=32,
        num_generations_per_prompt=8,
        val_period=5,
        val_at_start=True,
        val_at_end=True,
    )
    config["async_rl"].update(
        min_groups_for_streaming_train=32,
        max_inflight_prompts=64,
        colocated_partial_rollout=True,
        max_buffered_rollouts=64,
        generation_router={"enabled": True, "session_affinity": True},
    )
    config["svg_logprob_anomaly_policy"].update(
        max_quarantined_rows=16, max_quarantined_fraction=0.0625
    )
    config["checkpointing"].update(
        enabled=True,
        save_optimizer=True,
        save_data_plane=True,
        load_replay_buffer=True,
        save_period=5,
        keep_top_k=0,
        ft_keep_latest_k=2,
        metric_name=None,
    )
    config["logger"]["log_dir"] = str(run_dir / "logs")
    gym = config["env"]["nemo_gym"]
    model = gym["policy_model"]["responses_api_models"]["vllm_model"]
    model["adaptive_routing"]["mode"] = "balanced_session"
    gym["shards"][0]["config_paths"][1] = str(config_dir / "gym.yaml")
    configure_trajectory_retention(config, run_dir)
    configure_bf16_alignment(policy, context_tokens=context_tokens)
    return config


def qualify_reward_services(config: dict) -> None:
    """Verify all colocated DINOv2 / DINOv3 / Depth GPU sidecar endpoints before rollout."""
    raw = config.get("v2c_dino_service") or config["svg_dino_service"]
    settings = DinoServiceConfig.model_validate(raw)
    deadline = time.monotonic() + 600
    health = []
    for rank in settings.all_service_ranks:
        while True:
            try:
                endpoint = json.loads(
                    (settings.endpoint_dir / f"rank_{rank}.json").read_text()
                )
                with build_opener(ProxyHandler({})).open(
                    endpoint["url"] + "/health", timeout=3
                ) as response:
                    status = json.load(response)
                if status["role"] != "gpu_dino" or status["resolution"] != 448:
                    raise ValueError("Unexpected learner reward service")
                if (
                    rank in settings.dino_ranks
                    and settings.rank_models is not None
                    and Path(status["encoder_model_path"]).resolve()
                    != settings.model_for_rank(rank).resolve()
                ):
                    raise ValueError(
                        "Learner scoring rank loaded the wrong DINO encoder"
                    )
                health.append({"rank": rank, **status})
                break
            except OSError:
                if time.monotonic() >= deadline:
                    raise TimeoutError(
                        f"Learner reward rank {rank} did not start"
                    ) from None
                time.sleep(1)
    scorer = RemoteDinoScorer(settings)
    image = Image.new("RGB", (448, 448), "white")
    values = scorer.similarities([(image, image), (image, image)])
    if any(abs(value - 1) > 2e-6 for value in values):
        raise ValueError(f"Learner GPU DINO identity test failed: {values}")
    depths = (
        scorer.depth_similarities([(image, image), (image, image)])
        if settings.depth
        else None
    )
    if depths is not None and any(abs(value - 1) > 2e-6 for value in depths):
        raise ValueError(f"Learner GPU depth identity test failed: {depths}")
    atomic_write(
        settings.run_dir / "reward_qualification.json",
        json.dumps(
            dict(
                status="passed",
                identity=values,
                depth_identity=depths,
                dino_ranks=settings.dino_ranks,
                depth_ranks=settings.depth_ranks,
                gpu_services=health,
            )
        ).encode(),
    )
