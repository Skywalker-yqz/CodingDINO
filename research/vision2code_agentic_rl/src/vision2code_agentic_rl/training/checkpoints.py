# SPDX-License-Identifier: Apache-2.0
"""Keep one native optimizer recovery point alongside model-only reward exports."""

from pathlib import Path


def recovery_directory(run_dir: Path) -> Path:
    """Place native states outside the separately budgeted HF export directory."""
    return run_dir.resolve().parent / "training_recovery" / run_dir.name


def validate_checkpoint_policy(checkpointing: dict) -> None:
    """Accept archived disabled runs or the explicitly latest-only native policy."""
    if not checkpointing.get("enabled"):
        if checkpointing["save_optimizer"]:
            raise ValueError("Optimizer saving requires enabled native checkpointing")
        return
    expected = {
        "save_optimizer": True,
        "save_data_plane": True,
        "load_replay_buffer": True,
        "keep_top_k": 0,
        "metric_name": None,
    }
    if checkpointing.get("save_period") not in (1, 5):
        raise ValueError("Latest optimizer recovery requires save_period=1 or 5")
    if checkpointing.get("ft_keep_latest_k") not in (1, 5):
        raise ValueError(
            "ft_keep_latest_k must retain one or five complete native checkpoints"
        )
    for field, value in expected.items():
        if field not in checkpointing or checkpointing[field] != value:
            raise ValueError(f"Latest optimizer recovery requires {field}={value!r}")
