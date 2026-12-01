# SPDX-License-Identifier: Apache-2.0
"""Counts stay attached to their requests regardless of GPU-copy timing."""

from types import SimpleNamespace

import numpy as np
import pytest

from nemo_rl.models.generation.vllm import async_mtp_counts_fix as fix
from nemo_rl.models.generation.vllm.mrope_slot_fix import _implementation_hash


class CopyEvent:
    def __init__(self, runner, delayed):
        self.runner = runner
        self.delayed = delayed

    def synchronize(self):
        self.runner.trace.append("sync")
        if self.delayed:
            self.runner.input_batch.num_accepted_tokens_cpu[:] = [2, 4, 1]
            self.delayed = False


class NativeRunnerFixture:
    def __init__(self, *, delayed=False, asynchronous=True, mode="align"):
        self.trace = []
        self.use_async_scheduling = asynchronous
        self.cache_config = SimpleNamespace(mamba_cache_mode=mode)
        self.input_batch = SimpleNamespace(
            req_ids=["A", "B", "C"],
            num_accepted_tokens_cpu=np.array([9, 9, 9] if delayed else [2, 4, 1]),
        )
        self.num_accepted_tokens = SimpleNamespace(np=np.ones(3, dtype=np.int32))
        self.prev_positions = SimpleNamespace(np=np.array([2, 0]))
        self.num_accepted_tokens_event = CopyEvent(self, delayed)

    def _update_states(self, scheduler_output):
        self.trace.append("move_rows")
        # Previous rows A,B,C -> current C,A. InputBatch already carries counts
        # through condense/swap just like its other per-request fields.
        counts = self.input_batch.num_accepted_tokens_cpu
        counts[:2] = counts[[2, 0]]
        self.input_batch.req_ids = ["C", "A"]
        return scheduler_output

    def _prepare_inputs(self, scheduler_output, num_scheduled_tokens):
        num_reqs = 2
        prev_req_id_to_index = True
        needs_cpu_accepted_counts = self.num_accepted_tokens_event is not None and not (
            self.use_async_scheduling and self.cache_config.mamba_cache_mode != "align"
        )
        if needs_cpu_accepted_counts:
            self.num_accepted_tokens_event.synchronize()
            if self.use_async_scheduling and prev_req_id_to_index:
                prev_idx = self.prev_positions.np[:num_reqs]
                new_mask = prev_idx < 0
                self.num_accepted_tokens.np[:num_reqs] = (
                    self.input_batch.num_accepted_tokens_cpu[
                        np.where(new_mask, 0, prev_idx)
                    ]
                )
                self.num_accepted_tokens.np[:num_reqs][new_mask] = 1
                self.input_batch.num_accepted_tokens_cpu[:num_reqs] = (
                    self.num_accepted_tokens.np[:num_reqs]
                )
            else:
                self.num_accepted_tokens.np[:num_reqs] = (
                    self.input_batch.num_accepted_tokens_cpu[:num_reqs]
                )
            self.num_accepted_tokens.np[num_reqs:].fill(1)
        else:
            self.num_accepted_tokens.np.fill(1)
        self.trace.append("prepared")
        return self.num_accepted_tokens.np[:num_reqs].copy(), num_scheduled_tokens


@pytest.fixture
def patched(monkeypatch):
    class Runner(NativeRunnerFixture):
        pass

    monkeypatch.setattr(
        fix, "G_NATIVE_STATES_SHA256", _implementation_hash(Runner._update_states)
    )
    monkeypatch.setattr(
        fix, "G_NATIVE_PREPARE_SHA256", _implementation_hash(Runner._prepare_inputs)
    )
    fix._patch_runner(Runner)
    return Runner


def schedule(ids, **overrides):
    values = dict(
        num_scheduled_tokens={key: 1 for key in ids},
        finished_req_ids=set(),
        preempted_req_ids=set(),
        scheduled_new_reqs=[],
        scheduled_cached_reqs=SimpleNamespace(resumed_req_ids=set()),
    )
    values.update(overrides)
    return SimpleNamespace(**values)


def run(runner):
    marker = schedule(["C", "A"])
    assert runner._update_states(marker) is marker
    counts, returned = runner._prepare_inputs(None, marker)
    assert returned is marker  # preserve all other native results
    return counts.tolist()


def test_original_double_gather_depends_on_dma_timing():
    assert run(NativeRunnerFixture(delayed=False)) == [1, 1]  # A lost count2
    assert run(NativeRunnerFixture(delayed=True)) == [1, 2]


@pytest.mark.parametrize("delayed", [False, True])
def test_counts_follow_requests_for_both_copy_timings(patched, delayed):
    runner = patched(delayed=delayed)
    assert run(runner) == [1, 2]  # requestC accepted1, requestA accepted2
    assert runner.trace.index("sync") < runner.trace.index("move_rows")


@pytest.mark.parametrize("asynchronous,mode", [(False, "align"), (True, "all")])
def test_other_scheduling_paths_preserve_native_results(patched, asynchronous, mode):
    original = NativeRunnerFixture(asynchronous=asynchronous, mode=mode)
    new = patched(asynchronous=asynchronous, mode=mode)
    assert run(new) == run(original)
    assert new.trace == original.trace


def test_no_spec_event_leaves_default_counts_unchanged(patched):
    runner = patched()
    runner.num_accepted_tokens_event = None
    assert run(runner) == [1, 1]
    assert runner.trace == ["move_rows", "prepared"]


class SuspendableRunner(NativeRunnerFixture):
    def __init__(self, accepted=3):
        super().__init__()
        self.input_batch.req_ids = ["A", "B"]
        self.input_batch.num_accepted_tokens_cpu[:] = [accepted, 4, 1]

    def _update_states(self, scheduler_output):
        batch = self.input_batch
        current = dict(zip(batch.req_ids, batch.num_accepted_tokens_cpu))
        batch.req_ids = list(scheduler_output.num_scheduled_tokens)
        for index, request in enumerate(batch.req_ids):
            # Native InputBatch.add_request initializes a re-added row to 1,
            # although the request's GDN state banks have been retained.
            batch.num_accepted_tokens_cpu[index] = current.get(request, 1)
        return scheduler_output


def patch_suspendable(monkeypatch):
    class Runner(SuspendableRunner):
        pass

    monkeypatch.setattr(
        fix, "G_NATIVE_STATES_SHA256", _implementation_hash(Runner._update_states)
    )
    monkeypatch.setattr(
        fix, "G_NATIVE_PREPARE_SHA256", _implementation_hash(Runner._prepare_inputs)
    )
    fix._patch_runner(Runner)
    return Runner


@pytest.mark.parametrize("accepted", [2, 3, 4])
def test_temporary_unscheduling_retains_gdn_slot(monkeypatch, accepted):
    runner = patch_suspendable(monkeypatch)(accepted=accepted)
    runner._update_states(schedule(["B"]))
    runner._update_states(schedule(["B"]))
    marker = schedule(["B", "A"])
    assert runner._update_states(marker) is marker
    assert runner.input_batch.num_accepted_tokens_cpu[:2].tolist() == [4, accepted]


@pytest.mark.parametrize("reason", ["finished", "preempted", "resumed", "new"])
def test_cache_reinitialization_discards_suspended_slot(monkeypatch, reason):
    runner = patch_suspendable(monkeypatch)(accepted=4)
    runner._update_states(schedule(["B"]))
    changes = {}
    if reason == "finished":
        changes["finished_req_ids"] = {"A"}
    elif reason == "preempted":
        changes["preempted_req_ids"] = {"A"}
    elif reason == "resumed":
        changes["scheduled_cached_reqs"] = SimpleNamespace(resumed_req_ids={"A"})
    else:
        changes["scheduled_new_reqs"] = [SimpleNamespace(req_id="A")]
    runner._update_states(schedule(["B", "A"], **changes))
    assert runner.input_batch.num_accepted_tokens_cpu[:2].tolist() == [4, 1]


def test_active_requests_keep_fresh_counts(monkeypatch):
    runner = patch_suspendable(monkeypatch)()
    runner._update_states(schedule(["A", "B"]))
    runner.input_batch.num_accepted_tokens_cpu[:2] = [2, 3]
    runner._update_states(schedule(["B", "A"]))
    assert runner.input_batch.num_accepted_tokens_cpu[:2].tolist() == [3, 2]


def test_unsupported_source_rejected_before_any_method_replacement():
    original_states = NativeRunnerFixture._update_states
    original_prepare = NativeRunnerFixture._prepare_inputs
    with pytest.raises(RuntimeError, match="Unsupported vLLM"):
        fix._patch_runner(NativeRunnerFixture)
    assert NativeRunnerFixture._update_states is original_states
    assert NativeRunnerFixture._prepare_inputs is original_prepare


def test_second_guard_fails_without_partially_patching_first(monkeypatch):
    monkeypatch.setattr(
        fix,
        "G_NATIVE_STATES_SHA256",
        _implementation_hash(NativeRunnerFixture._update_states),
    )
    original_states = NativeRunnerFixture._update_states
    with pytest.raises(RuntimeError, match="_prepare_inputs AST"):
        fix._patch_runner(NativeRunnerFixture)
    assert NativeRunnerFixture._update_states is original_states


@pytest.mark.parametrize("rank_tokens", [[15, 369, 248069, -1], [15, 369, -1, -1]])
def test_tp_sampling_uses_owner_tokens_before_state_update(rank_tokens):
    owner_tokens = np.array([[15, 369, 248069, -1]])
    trace = []
    logprobs = object()

    class Group:
        world_size = 4

        def broadcast(self, tokens, src):
            assert src == 0
            trace.append("consensus")
            tokens[:] = owner_tokens

    class Runner:
        use_async_scheduling = True
        speculative_config = object()

        def _sample(self, logits, metadata):
            trace.append("sample")
            return SimpleNamespace(
                sampled_token_ids=np.array([rank_tokens]), logprobs=logprobs
            )

    fix._patch_tp_sampling(Runner, Group)
    output = Runner()._sample(None, None)
    trace.append("state_update")
    assert (output.sampled_token_ids != -1).sum() == 3
    assert output.logprobs is logprobs
    assert trace == ["sample", "consensus", "state_update"]


@pytest.mark.parametrize("asynchronous,speculative", [(False, True), (True, False)])
def test_sampling_consensus_skips_other_paths(asynchronous, speculative):
    marker = object()

    class Runner:
        use_async_scheduling = asynchronous
        speculative_config = object() if speculative else None

        def _sample(self):
            return marker

    def forbidden_group():
        raise AssertionError("No TP collective needed")

    fix._patch_tp_sampling(Runner, forbidden_group)
    assert Runner()._sample() is marker
