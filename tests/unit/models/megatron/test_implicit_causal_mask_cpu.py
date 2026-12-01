# SPDX-License-Identifier: Apache-2.0
"""Verify long unpacked rows use the kernel's causal mask without quadratic data."""

from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

from nemo_rl.distributed.batched_data_dict import BatchedDataDict
from nemo_rl.models.megatron import data as megatron_data


def test_64k_row_does_not_materialize_quadratic_attention_mask():
    row = BatchedDataDict({"input_ids": torch.arange(65536).unsqueeze(0)})
    original_ones = torch.ones

    def bounded_ones(shape, *args, **kwargs):
        if isinstance(shape, tuple):
            assert torch.tensor(shape).prod().item() <= 65536
        return original_ones(shape, *args, **kwargs)

    with patch.object(torch, "ones", side_effect=bounded_ones):
        result = megatron_data.process_microbatch(
            row, skip_getting_attention_mask_from_dataset=True
        )

    assert result.attention_mask is None
    assert result.position_ids.shape == (1, 65536)
    assert result.position_ids[0, -1].item() == 65535
    assert torch.equal(result.input_ids, row["input_ids"])


def test_implicit_and_explicit_causal_attention_have_same_outputs_and_gradients():
    row = BatchedDataDict({"input_ids": torch.arange(32).unsqueeze(0)})
    dense = megatron_data.process_microbatch(row)
    implicit = megatron_data.process_microbatch(
        row, skip_getting_attention_mask_from_dataset=True
    )
    assert torch.equal(dense.position_ids, implicit.position_ids)
    generator = torch.Generator().manual_seed(42)
    inputs = [
        torch.randn(1, 2, 32, 8, generator=generator, dtype=torch.float64)
        for _ in range(3)
    ]
    explicit_inputs = [value.clone().requires_grad_() for value in inputs]
    implicit_inputs = [value.clone().requires_grad_() for value in inputs]
    explicit_output = F.scaled_dot_product_attention(
        *explicit_inputs, attn_mask=~dense.attention_mask
    )
    implicit_output = F.scaled_dot_product_attention(*implicit_inputs, is_causal=True)
    torch.testing.assert_close(explicit_output, implicit_output, rtol=1e-12, atol=1e-12)
    explicit_output.square().sum().backward()
    implicit_output.square().sum().backward()
    for explicit_value, implicit_value in zip(explicit_inputs, implicit_inputs):
        torch.testing.assert_close(
            explicit_value.grad, implicit_value.grad, rtol=1e-12, atol=1e-12
        )


@pytest.mark.parametrize("skip", [True, False, None])
def test_iterator_passes_explicit_mask_capability_to_native_processing(skip):
    row = BatchedDataDict({"input_ids": torch.arange(16).unsqueeze(0)})
    config = {"sequence_packing": {"enabled": False}, "megatron_cfg": {}}
    if skip is not None:
        config["megatron_cfg"]["skip_getting_attention_mask_from_dataset"] = skip
    with patch.object(BatchedDataDict, "to", return_value=row):
        result = next(
            megatron_data.make_processed_microbatch_iterator(
                iter([row]), config, None, 1, 1, None, None
            )
        )
    assert (result.attention_mask is None) == (skip is True)
    assert torch.equal(result.position_ids, row["input_ids"])


@pytest.mark.parametrize("causal", [True, False])
def test_setup_guard_verifies_real_decoder_attention_types(causal):
    from megatron.core.models.gpt.gpt_model import GPTModel
    from megatron.core.transformer.attention import SelfAttention
    from megatron.core.transformer.enums import AttnMaskType
    from nemo_rl.models.policy.workers.megatron_policy_worker import (
        _verify_implicit_causal_attention,
    )

    attention = SelfAttention.__new__(SelfAttention)
    torch.nn.Module.__init__(attention)
    attention.attn_mask_type = AttnMaskType.causal if causal else AttnMaskType.padding
    model = GPTModel.__new__(GPTModel)
    torch.nn.Module.__init__(model)
    model.decoder = torch.nn.Sequential(attention)
    if causal:
        _verify_implicit_causal_attention([model])
    else:
        with pytest.raises(ValueError, match="AttnMaskType.causal"):
            _verify_implicit_causal_attention([model])
