# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""TIS must saturate positive overflow at its cap and retain actor gradients."""

import pytest
import torch

from nemo_rl.algorithms.loss.loss_functions import ClippedPGLossConfig, ClippedPGLossFn


@pytest.mark.parametrize("sequence_level", [False, True])
@pytest.mark.parametrize("minimum", [None, 0.5])
@pytest.mark.parametrize("positive", [False, True])
@pytest.mark.parametrize(
    "dtype", [torch.float32, torch.float64, torch.float16, torch.bfloat16]
)
def test_tis_caps_finite_extreme_ratios_without_corrupting_loss(
    sequence_level: bool, minimum: float | None, positive: bool, dtype: torch.dtype
) -> None:
    length = 32768 if sequence_level else 4
    shift = 0.005 if sequence_level else 100.0
    previous = torch.full(
        (2, length + 1), -1.0 if positive else -1.0 - shift, dtype=dtype
    )
    generated = previous - shift if positive else previous + shift
    original_previous = previous.clone()
    original_generated = generated.clone()
    current = previous[:, 1:].clone().requires_grad_(True)
    token_mask = torch.ones_like(previous)
    token_mask[:, 0] = 0
    config = ClippedPGLossConfig(
        token_level_loss=False,
        sequence_level_importance_ratios=sequence_level,
        reference_policy_kl_penalty=0.0,
        use_importance_sampling_correction=True,
        truncated_importance_sampling_type="tis",
        truncated_importance_sampling_ratio=2.0,
        truncated_importance_sampling_ratio_min=minimum,
    )
    loss, metrics = ClippedPGLossFn(config)(
        next_token_logprobs=current,
        data={
            "input_ids": torch.zeros_like(previous, dtype=torch.int64),
            "prev_logprobs": previous,
            "generation_logprobs": generated,
            "advantages": torch.ones_like(previous),
            "token_mask": token_mask,
            "sample_mask": torch.tensor([1.0, 0.0]),
        },
        global_valid_seqs=torch.tensor(1.0),
        global_valid_toks=torch.tensor(float(length)),
    )
    assert torch.isfinite(previous).all() and torch.isfinite(generated).all()
    expected = 2.0 if positive else (minimum or 0.0)
    assert loss.item() == pytest.approx(-expected)
    assert metrics["sampling_importance_ratio"] == pytest.approx(expected)
    assert metrics["is_oob_ratio"] == pytest.approx(
        float(positive or minimum is not None)
    )
    loss.backward()
    torch.testing.assert_close(
        current.grad[0], torch.full_like(current[0], -expected / length)
    )
    assert not current.grad[1].any()
    torch.testing.assert_close(previous, original_previous, rtol=0, atol=0)
    torch.testing.assert_close(generated, original_generated, rtol=0, atol=0)
