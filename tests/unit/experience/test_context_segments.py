# SPDX-License-Identifier: Apache-2.0
"""Segment splitting must not change episode GRPO votes or policy gradients."""

from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch

from nemo_rl.algorithms.advantage_estimator import (
    AdvEstimatorConfig,
    GRPOAdvantageEstimator,
    GRPOFullGroupStdAdvantageEstimator,
)
from nemo_rl.algorithms.loss import ClippedPGLossConfig
from nemo_rl.algorithms.loss.clipped_pg import clipped_pg_actor_objective
from nemo_rl.algorithms.single_controller_utils.advantage_stage import (
    segmented_grpo_advantages,
)
from nemo_rl.experience.interfaces import Completion, PromptGroupRecord
from nemo_rl.experience.payload import pack_payload, record_to_train_batch


@pytest.mark.parametrize("packed", [False, True])
def test_uneven_segments_pad_only_worker_forwards_without_duplicate_reward_votes(
    packed,
):
    from nemo_rl.data_plane.interfaces import KVBatchMeta
    from nemo_rl.data_plane.preshard import shard_meta_for_dp
    from nemo_rl.data_plane.schema import FORWARD_PADDING_ROWS
    from nemo_rl.data_plane.worker_mixin import TQWorkerMixin
    from nemo_rl.distributed.batched_data_dict import BatchedDataDict

    meta = KVBatchMeta(
        partition_id="train",
        task_name="train",
        sample_ids=[str(i) for i in range(5)],
        sequence_lengths=[4] * 5,
        tags=[{"episode_id": str(i)} for i in range(5)],
    )
    packing_args = (
        dict(
            max_sequences_per_bin=1,
            sequence_length_pad_multiple=8,
            max_tokens_per_microbatch=16,
        )
        if packed
        else None
    )
    shards, inverse = shard_meta_for_dp(
        meta, dp_world=4, sequence_packing_args=packing_args
    )
    ids = [key for shard in shards for key in shard.sample_ids]
    assert len(set(ids)) == 5 and [ids[i] for i in inverse] == meta.sample_ids
    assert [len(s.sample_ids) + s.extra_info[FORWARD_PADDING_ROWS] for s in shards] == [
        2
    ] * 4

    class Worker(TQWorkerMixin):
        cfg = {
            "sequence_packing": {"enabled": packed, "max_sequences_per_bin": 1},
            "dynamic_batching": {"enabled": False},
            "train_micro_batch_size": 1,
        }
        _dp_client = object()

        def _write_back(self, meta, fields):
            assert fields["prev_logprobs"].shape == (len(meta.sample_ids), 4)
            self.written = fields

    worker = Worker()
    original = BatchedDataDict(
        {
            "input_ids": torch.tensor([[1, 2, 3, 4]]),
            "input_lengths": torch.tensor([4]),
            "token_mask": torch.tensor([[0, 0, 1, 1]]),
            "sample_mask": torch.tensor([0.75]),
        }
    )
    padded = worker._attach_or_repack_pack_metadata(original, shards[1])
    assert padded["input_ids"].shape == (2, 4)
    assert padded["sample_mask"].tolist() == [0.75, 0]
    assert padded["token_mask"][1].sum() == 0
    assert original["sample_mask"].tolist() == [0.75]
    if packed:
        assert padded.micro_batch_indices == [[[0, 1], [1, 2]]]
        assert padded.micro_batch_lengths == [[8, 8]]
        assert padded.elem_counts_per_gb == [2]
    worker._write_back_result_field(
        shards[1],
        {"logprobs": torch.ones(2, 4)},
        result_key="logprobs",
        tq_field="prev_logprobs",
    )
    assert worker.written["prev_logprobs"].shape[0] == 1


@pytest.mark.parametrize("n", [5, 6, 7, 9])
def test_uneven_singleton_packing_preserves_context_and_row_identity(n):
    from nemo_rl.data_plane.interfaces import KVBatchMeta
    from nemo_rl.data_plane.preshard import shard_meta_for_dp
    from nemo_rl.data_plane.worker_mixin import TQWorkerMixin
    from nemo_rl.distributed.batched_data_dict import BatchedDataDict

    lengths = [98304, 17, 65, 31, 129, 40, 96, 72, 48][:n]
    meta = KVBatchMeta(
        partition_id="train",
        task_name="prev_lp",
        sample_ids=[str(i) for i in range(n)],
        sequence_lengths=lengths,
        tags=[{"episode_id": str(i // 2), "segment_id": i % 2} for i in range(n)],
    )
    packing_args = dict(
        max_sequences_per_bin=1,
        sequence_length_pad_multiple=32,
        max_tokens_per_microbatch=98304,
    )
    shards, inverse = shard_meta_for_dp(
        meta, dp_world=4, sequence_packing_args=packing_args
    )
    worker = TQWorkerMixin()
    worker.cfg = {
        "sequence_packing": {"enabled": True, "max_sequences_per_bin": 1},
        "dynamic_batching": {"enabled": False},
        "train_micro_batch_size": 1,
    }
    seen = []
    for shard in shards:
        ids = [int(i) for i in shard.sample_ids]
        data = BatchedDataDict(
            {
                "input_ids": torch.tensor(ids)[:, None].expand(-1, max(lengths)),
                "input_lengths": torch.tensor(shard.sequence_lengths),
                "sample_mask": torch.ones(len(ids)),
                "token_mask": torch.ones(len(ids), max(lengths)),
            }
        )
        packed = worker._attach_or_repack_pack_metadata(data, shard)
        microbatches = list(packed.make_microbatch_iterator_for_packable_sequences())
        assert len(microbatches) == (n + 3) // 4
        assert all(batch.size == 1 for batch in microbatches)
        for i, batch in enumerate(microbatches):
            length = int(batch["input_lengths"][0])
            assert packed.micro_batch_lengths[0][i] >= length
            assert packed.micro_batch_lengths[0][i] % 32 == 0
            if i < len(ids):
                assert int(batch["input_ids"][0, length - 1]) == ids[i]
                assert length == lengths[ids[i]]
                assert batch["sample_mask"].item() == 1
            else:
                assert batch["sample_mask"].item() == 0
                assert batch["token_mask"].sum().item() == 0
        seen.extend(ids)
    assert len(set(seen)) == n
    assert [seen[i] for i in inverse] == list(range(n))
    packing_args["max_tokens_per_microbatch"] = 98303
    with pytest.raises(ValueError, match="token capacity"):
        shard_meta_for_dp(meta, dp_world=4, sequence_packing_args=packing_args)
    packing_args["max_sequences_per_bin"] = 2
    with pytest.raises(ValueError, match="single-segment"):
        shard_meta_for_dp(meta, dp_world=4, sequence_packing_args=packing_args)


def messages(segment: int, prompt: list[int], generated: list[int]) -> list[dict]:
    return [
        {
            "role": "user",
            "content": "",
            "token_ids": torch.tensor(prompt),
            "context_segment_id": str(segment),
        },
        {
            "role": "assistant",
            "content": "",
            "token_ids": torch.tensor(generated),
            "generation_logprobs": torch.full((len(generated),), -1.0),
            "context_segment_id": str(segment),
        },
    ]


def test_physical_rows_keep_actual_context_and_mask_retained_history() -> None:
    a = messages(0, [10, 11], [20, 21, 22]) + messages(1, [90, 91, 20, 21, 22], [30])
    b = messages(0, [10, 11], [40, 41])
    record = PromptGroupRecord(
        0,
        [a[0]],
        None,
        {},
        [Completion(a, None, False, 1.0), Completion(b, None, False, 0.0)],
        {},
    )
    batch = record_to_train_batch(
        record, pad_value_dict={"token_ids": 0}, include_message_violation_fields=False
    )
    assert batch["input_lengths"].tolist() == [5, 6, 4]
    assert batch["input_ids"][1].tolist() == [90, 91, 20, 21, 22, 30]
    assert batch["token_mask"][1].tolist() == [0, 0, 0, 0, 0, 1]
    torch.testing.assert_close(batch["sample_mask"], torch.tensor([0.75, 0.25, 1.0]))
    ids, _, tags = pack_payload(batch, weight_version=0, group_id="group", prompt_idx=0)
    assert ids == ["group_g0_s0", "group_g0_s1", "group_g1_s0"]
    assert [t["episode_id"] for t in tags] == ["group_g0", "group_g0", "group_g1"]


def test_gym_postprocessor_resets_only_at_declared_segment_boundary() -> None:
    from nemo_rl.environments.nemo_gym import NemoGym

    class Tokenizer:
        def batch_decode(self, batch: list[list[int]]) -> list[str]:
            return [str(tokens) for tokens in batch]

    result = {
        "responses_create_params": {"input": []},
        "trajectory_segment_ids": [0, 1, 1],
        "response": {
            "output": [
                {
                    "prompt_token_ids": [1, 2],
                    "generation_token_ids": [3],
                    "generation_log_probs": [-1.0],
                },
                {
                    "prompt_token_ids": [9, 8],
                    "generation_token_ids": [7],
                    "generation_log_probs": [-1.0],
                },
                {
                    "prompt_token_ids": [9, 8, 7, 6],
                    "generation_token_ids": [5],
                    "generation_log_probs": [-1.0],
                },
            ]
        },
    }
    postprocess = (
        NemoGym.__ray_metadata__.modified_class._postprocess_nemo_gym_to_nemo_rl_result
    )
    actual = postprocess(SimpleNamespace(cfg={}), {}, deepcopy(result), Tokenizer())[
        "message_log"
    ]
    assert [m["token_ids"].tolist() for m in actual] == [
        [1, 2],
        [3],
        [9, 8],
        [7],
        [6],
        [5],
    ]
    assert [m["context_segment_id"] for m in actual] == ["0", "0", "1", "1", "1", "1"]
    result["response"]["output"][-1]["prompt_token_ids"][0] = 100
    with pytest.raises(AssertionError, match="Non-contiguous"):
        postprocess(SimpleNamespace(cfg={}), {}, result, Tokenizer())


@pytest.mark.parametrize(
    "estimator_class", [GRPOAdvantageEstimator, GRPOFullGroupStdAdvantageEstimator]
)
def test_grpo_votes_and_gradients_are_episode_normalized(estimator_class) -> None:
    estimator = estimator_class(AdvEstimatorConfig(), ClippedPGLossConfig())
    rewards = torch.tensor([1.0, 1.0, 0.2, 0.6])
    mask = torch.tensor(
        [[1.0, 1.0, 1.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [1.0, 0.0, 0.0]]
    )
    weights = torch.tensor([0.75, 0.25, 1.0, 1.0])
    advantages, actual_weights, reward_mask = segmented_grpo_advantages(
        estimator,
        episode_ids=["a", "a", "b", "c"],
        prompt_ids=torch.zeros(4, 1, dtype=torch.long),
        rewards=rewards,
        mask=mask,
        sample_mask=weights,
    )
    expected = estimator.compute_advantage(
        torch.zeros(3, 1, dtype=torch.long), rewards[[0, 2, 3]], torch.ones(3, 1)
    )
    torch.testing.assert_close(advantages[:, 0], expected[[0, 0, 1, 2], 0])
    assert reward_mask.tolist() == [1.0, 0.0, 1.0, 1.0]
    current = torch.full_like(mask, -1.0, requires_grad=True)
    loss, _, _ = clipped_pg_actor_objective(
        current,
        prev_logprobs=current.detach(),
        advantages=advantages,
        token_mask=mask,
        mask=mask * actual_weights[:, None],
        sample_mask=actual_weights,
        importance_weights=None,
        global_valid_toks=(mask * actual_weights[:, None]).sum(),
        global_valid_seqs=actual_weights.sum(),
        ratio_clip_min=0.2,
        ratio_clip_max=0.2,
        ratio_clip_c=-1.0,
        disable_ppo_ratio=False,
        force_on_policy_ratio=False,
        sequence_level_importance_ratios=False,
        use_cispo=False,
        token_level_loss=False,
    )
    loss.backward()
    expected_gradient = (
        -expected[[0, 0, 1, 2], 0] / torch.tensor([4.0, 4.0, 2.0, 1.0]) / 3
    )
    torch.testing.assert_close(current.grad, expected_gradient[:, None] * mask)
    weights[1] = 0
    _, filtered, votes = segmented_grpo_advantages(
        estimator,
        episode_ids=["a", "a", "b", "c"],
        prompt_ids=torch.zeros(4, 1, dtype=torch.long),
        rewards=rewards,
        mask=mask,
        sample_mask=weights,
    )
    assert filtered[:2].tolist() == [0.0, 0.0]
    assert votes.tolist() == [0.0, 0.0, 1.0, 1.0]
