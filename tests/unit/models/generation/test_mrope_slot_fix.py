# SPDX-License-Identifier: Apache-2.0
"""Exercise cache geometry independently of compressed rotary coordinates."""

from types import SimpleNamespace

import pytest
import torch

from nemo_rl.models.generation.vllm import mrope_slot_fix as fix


def cache_kernel(
    *,
    positions_1d,
    block_table_tensor,
    seq_lens,
    block_size,
    max_model_len,
    out_clamped_positions,
    out_slot_mapping,
    input_batch_size,
):
    """CPU implementation of the native kernel's public cache-address contract."""
    indices = positions_1d.tolist()
    out_slot_mapping.fill_(-1)
    for row, previous in enumerate(indices):
        next_index = previous + 1
        if next_index >= max_model_len:
            out_clamped_positions[row] = 0
            seq_lens[row] = 1
        else:
            page, offset = divmod(next_index, block_size)
            out_slot_mapping[row] = (
                int(block_table_tensor[row, page]) * block_size + offset
            )
            out_clamped_positions[row] = next_index
            seq_lens[row] += 1


class NativeFixture:
    def __init__(self, vllm_config, device, pass_hidden_states_to_model, runner=None):
        self.uses_mrope = vllm_config.uses_mrope
        self.max_positions = 8
        self.max_model_len = 128
        self.mrope_positions = torch.zeros((3, 9), dtype=torch.int64, device=device)
        self._slot_mapping_buffer = torch.full((8,), 999, dtype=torch.int64)
        self.native_calls = 0

    def _update_positions_dependent_metadata(
        self,
        positions,
        common_attn_metadata,
        batch_size,
        input_batch_size,
        block_size,
    ):
        self.native_calls += 1
        if not self.uses_mrope:
            return positions
        cache_kernel(
            positions_1d=positions[0],
            block_table_tensor=common_attn_metadata.block_table_tensor,
            seq_lens=common_attn_metadata.seq_lens,
            block_size=block_size,
            max_model_len=self.max_model_len,
            out_clamped_positions=self.mrope_positions[0, :batch_size],
            out_slot_mapping=self._slot_mapping_buffer[:input_batch_size],
            input_batch_size=input_batch_size,
        )
        self.mrope_positions[1:, :batch_size] = self.mrope_positions[0, :batch_size]
        return self.mrope_positions[:, :batch_size]


@pytest.fixture
def patched(monkeypatch):
    class Proposer(NativeFixture):
        pass

    monkeypatch.setattr(
        fix,
        "G_NATIVE_UPDATE_SHA256",
        fix._implementation_hash(Proposer._update_positions_dependent_metadata),
    )
    fix._patch_proposer(Proposer, cache_kernel)
    return Proposer


def metadata(length=110):
    return SimpleNamespace(
        seq_lens=torch.tensor([length], dtype=torch.int32),
        block_table_tensor=torch.tensor([[1, 2, 3, 4, 5, 6, 42, 43]]),
        slot_mapping=None,
        max_seq_len=length,
        _seq_lens_cpu=torch.tensor([length]),
        _num_computed_tokens_cpu=torch.tensor([length - 1]),
        seq_lens_cpu_upper_bound=torch.tensor([length]),
    )


def make(proposer, mrope=True):
    return proposer(SimpleNamespace(uses_mrope=mrope), torch.device("cpu"), True)


def test_image_span_does_not_overwrite_earlier_prompt_kv(patched):
    # 4 text + 100 image patches + 6 text = 110 cache tokens. M-RoPE
    # compresses the image to 10 coordinates, leaving final coordinate 19.
    rotary = torch.full((3, 1), 19, dtype=torch.int64)
    broken, old = make(NativeFixture), metadata()
    broken._update_positions_dependent_metadata(rotary, old, 1, 4, 16)
    assert broken._slot_mapping_buffer[0].item() == 36  # overwrites image page

    proposer, current = make(patched), metadata()
    returned = proposer._update_positions_dependent_metadata(rotary, current, 1, 4, 16)
    # Physical page42, offset14: absolute token110, regardless of RoPE19.
    assert current.slot_mapping.tolist() == [686]
    assert proposer._slot_mapping_buffer[1:4].tolist() == [-1, -1, -1]
    assert returned.tolist() == [[20], [20], [20]]
    assert current.seq_lens.tolist() == [111]
    assert current.max_seq_len == 111
    assert current._seq_lens_cpu.tolist() == [111]
    assert current._num_computed_tokens_cpu.tolist() == [110]
    assert current.seq_lens_cpu_upper_bound.tolist() == [111]


def test_cached_steps_cross_real_page_boundary_and_preserve_three_axes(patched):
    proposer, current = make(patched), metadata()
    rotary = torch.tensor([[19], [29], [39]])
    slots = []
    scratch_ptr = proposer.positions.data_ptr()
    for _ in range(3):
        rotary = proposer._update_positions_dependent_metadata(
            rotary, current, 1, 1, 16
        )
        slots.append(current.slot_mapping.item())
    assert slots == [686, 687, 688]  # page42 offsets14/15, then page43 offset0
    assert rotary.tolist() == [[22], [32], [42]]
    assert current.seq_lens.item() == 113
    assert proposer.positions.data_ptr() == scratch_ptr
    assert not rotary.is_contiguous()  # native compile stride is preserved


def test_absolute_context_limit_masks_kv_even_when_rotary_is_short(patched):
    proposer, current = make(patched), metadata(128)
    for name in (
        "_seq_lens_cpu",
        "_num_computed_tokens_cpu",
        "seq_lens_cpu_upper_bound",
    ):
        setattr(current, name, None)
    rotary = proposer._update_positions_dependent_metadata(
        torch.tensor([[19], [29], [127]]), current, 1, 4, 16
    )
    assert current.slot_mapping.tolist() == [-1]
    assert current.seq_lens.tolist() == [1]
    assert current.max_seq_len == 128
    assert rotary.tolist() == [[20], [30], [0]]


def test_plain_rope_delegates_to_original(patched):
    proposer, current = make(patched, mrope=False), metadata()
    rotary = torch.tensor([109])
    returned = proposer._update_positions_dependent_metadata(rotary, current, 1, 1, 16)
    assert returned is rotary
    assert proposer.native_calls == 1
    assert current.seq_lens.item() == 110


def test_mixed_image_text_and_exhausted_rows_share_a_padded_batch(patched):
    proposer, current = make(patched), metadata(128)
    current.seq_lens = torch.tensor([110, 28, 128], dtype=torch.int32)
    current.block_table_tensor = current.block_table_tensor.repeat(3, 1)
    rotary = torch.tensor([[19, 27, 127], [29, 27, 127], [39, 27, 127]])
    result = proposer._update_positions_dependent_metadata(rotary, current, 3, 8, 16)
    assert current.slot_mapping.tolist() == [686, 44, -1]
    assert current.seq_lens.tolist() == [111, 29, 1]
    assert proposer._slot_mapping_buffer[3:].tolist() == [-1] * 5
    assert result.tolist() == [[20, 28, 0], [30, 28, 0], [40, 28, 0]]


def test_unrecognized_native_source_fails_before_mutation():
    original_init = NativeFixture.__init__
    original_update = NativeFixture._update_positions_dependent_metadata
    with pytest.raises(RuntimeError, match="Unsupported vLLM"):
        fix._patch_proposer(NativeFixture, cache_kernel)
    assert NativeFixture.__init__ is original_init
    assert NativeFixture._update_positions_dependent_metadata is original_update


def test_guard_ignores_documentation_indentation_but_checks_code(monkeypatch):
    source = 'def update(self):\n    """First line.\n        Explanation.\n    """\n    return 1\n'
    monkeypatch.setattr(fix.inspect, "getsource", lambda _: source)
    original = fix._implementation_hash(lambda: None)
    source = source.replace("        Explanation.", "    Explanation.")
    assert fix._implementation_hash(lambda: None) == original
    source = source.replace("return 1", "return 2")
    assert fix._implementation_hash(lambda: None) != original
