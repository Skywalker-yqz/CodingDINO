"""An in-flight native checkpoint is not a failed retention audit."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from watch_fulltrace_checkpoints import checkpoint_ready


def test_waits_for_async_rename_then_old_checkpoint_pruning(tmp_path):
    checkpoints = tmp_path / "checkpoints"
    old = checkpoints / "step_50"
    temporary = checkpoints / "tmp_step_100"
    final = checkpoints / "step_100"
    old.mkdir(parents=True)
    temporary.mkdir()
    assert not checkpoint_ready(tmp_path, 100, 194, 101)
    temporary.rename(final)
    assert not checkpoint_ready(tmp_path, 100, 194, 101)
    old.rmdir()
    assert checkpoint_ready(tmp_path, 100, 194, 101)
    assert not checkpoint_ready(tmp_path, 100, 194, 100)


def test_final_checkpoint_waits_for_training_export_completion(tmp_path):
    (tmp_path / "checkpoints/step_194").mkdir(parents=True)
    assert not checkpoint_ready(tmp_path, 194, 194, 194)
    (tmp_path / "sft_completed.json").touch()
    assert checkpoint_ready(tmp_path, 194, 194, 194)
