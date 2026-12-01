"""Observe native synchronous refits and bind raw calls to their completed epoch.

No weight transfer, token selection or arithmetic is implemented here. The
original NeMo refit and version setter must finish before an epoch is usable.
"""

import uuid
from pathlib import Path

from img2blender.errors import InfrastructureError
from img2blender.storage import digest, read_json, write_json


def _require(condition, message):
    if not condition:
        raise InfrastructureError("Refit audit: " + message)


def begin_call(epoch_path):
    """Read an available, successfully synchronized epoch before a model call."""
    try:
        epoch = read_json(Path(epoch_path))
    except (OSError, ValueError) as exc:
        raise InfrastructureError("Refit audit: no readable serving epoch") from exc
    _require(epoch.get("status") == "ready", "serving epoch is unavailable")
    _require(type(epoch.get("version")) is int and epoch["version"] >= 0, "invalid serving version")
    _require(
        bool(epoch.get("epoch_id"))
        and len(epoch.get("learner_weights", []))
        == (epoch["learner_ranks"] if epoch.get("schema_version") == 2 else 32)
        and len(epoch.get("serving_shards", []))
        == (epoch["replicas"] if epoch.get("schema_version") == 2 else 8),
        "incomplete refit acknowledgement",
    )
    return epoch


def finish_call(epoch_path, before, raw_response, output_dir):
    """Reject calls overlapping a refit; preserve the native response unchanged."""
    after = begin_call(epoch_path)
    _require(after == before, "model call crossed a weight-refit epoch")
    value = {
        "epoch": before,
        "epoch_sha256": digest(before),
        "weight_version_before": before["version"],
        "weight_version_after": after["version"],
        "raw_sha256": digest(raw_response),
    }
    path = Path(output_dir) / "weight_version.json"
    _require(not path.exists(), "native call version receipt already exists")
    write_json(path, value)
    return value


class RefitAudit:
    def __init__(
        self,
        grpo_module,
        policy,
        generation,
        training_dir,
        epoch_path,
        start_step,
        learner_receipts_callable,
        *,
        get_results=None,
        learner_ranks=32,
        replicas=8,
    ):
        _require(type(start_step) is int and start_step >= 0, "invalid restored step")
        self.grpo = grpo_module
        self.policy, self.generation = policy, generation
        self.directory, self.epoch_path = Path(training_dir), Path(epoch_path)
        self.start_step = start_step
        self.manifest_path = self.directory / "refit_versions.json"
        self.next_version = start_step
        self.receipts = learner_receipts_callable
        self.get_results = get_results
        self.learner_ranks, self.replicas = learner_ranks, replicas
        self.original = None
        self.active = None
        self.finished = set()

    def _unavailable(self, status, **extra):
        write_json(self.epoch_path, {"status": status, "version": self.next_version, **extra})
        self.active = None

    def __enter__(self):
        self._unavailable("starting")
        _require(
            not self.manifest_path.exists() and not (self.directory / "refits").exists(),
            "driver attempt already contains refit evidence; use a new attempt directory",
        )
        self.original = self.grpo.refit_policy_generation
        self.grpo.refit_policy_generation = self._refit
        return self

    def __exit__(self, kind, error, traceback):
        self.grpo.refit_policy_generation = self.original
        try:
            self._unavailable("failed" if error else "closed")
        except OSError as exc:
            if error is None:
                raise
            error.add_note("Could not invalidate refit epoch: " + str(exc))

    def _get(self, futures):
        if self.get_results is not None:
            return self.get_results(futures)
        import ray

        return ray.get(futures)

    def _refit(self, *args, **kwargs):
        policy = args[0] if args else kwargs.get("policy")
        generation = args[1] if len(args) > 1 else kwargs.get("policy_generation")
        colocated = args[2] if len(args) > 2 else kwargs.get("colocated_inference")
        _require(
            policy is self.policy and generation is self.generation and colocated is False,
            "unexpected refit target or transport",
        )
        self._unavailable("refitting")
        _require(
            not (self.directory / "refits" / f"version_{self.next_version}.json").exists(),
            "this refit version already has execution evidence",
        )
        captured = []
        original_update = generation.update_weights_from_collective

        def capture(*call_args, **call_kwargs):
            _require(not captured, "multiple transfers in one refit")
            futures = original_update(*call_args, **call_kwargs)
            captured.extend(futures)
            return futures

        generation.update_weights_from_collective = capture
        try:
            result = self.original(*args, **kwargs)
            _require(len(captured) == self.replicas, "incomplete actual serving engine futures")
            acknowledgements = self._get(captured)
            _require(
                len(acknowledgements) == self.replicas and all(v is True for v in acknowledgements),
                "serving refit did not acknowledge every engine",
            )
            future_ids = [future.hex() for future in captured]
            _require(len(set(future_ids)) == self.replicas, "duplicate serving refit future")
            rows = self.receipts()
            _require(
                len(rows) == self.learner_ranks
                and {r["rank"] for r in rows} == set(range(self.learner_ranks)),
                "learner rank identity incomplete",
            )
            _require(
                all(r["weights"].get("coverage") == "full" for r in rows),
                "refit learner identity is only sampled",
            )
            version = self.next_version
            # Native method fans out to serving leaders and ray.gets every result
            # (vllm_generation.py:662-669). None is its successful return value.
            generation.set_rollout_weight_version(version)
            epoch = {
                "schema_version": 2,
                "learner_ranks": self.learner_ranks,
                "replicas": self.replicas,
                "status": "ready",
                "version": version,
                "epoch_id": uuid.uuid4().hex,
                "learner_weights": [
                    {"rank": r["rank"], "sha256": r["weights"]["sha256"]}
                    for r in sorted(rows, key=lambda r: r["rank"])
                ],
                "serving_shards": [
                    {"shard": i, "version": version, "acknowledged": True, "refit_future_id": ident}
                    for i, ident in enumerate(future_ids)
                ],
            }
            write_json(self.directory / "refits" / f"version_{version}.json", epoch)
            write_json(self.epoch_path, epoch)
            self.active = epoch
            self.next_version += 1
            return result
        except BaseException as exc:
            try:
                self._unavailable("failed", error=str(exc))
            except OSError as write_error:
                exc.add_note("Could not invalidate refit epoch: " + str(write_error))
            raise
        finally:
            generation.update_weights_from_collective = original_update

    def finish_step(self, step, environment_root):
        """Called after the original raw-logprob guard, before any optimizer update."""
        _require(
            self.active is not None and self.active["version"] == step - 1,
            "raw-logprob batch does not match the current refit version",
        )
        _require(step not in self.finished, "duplicate completed refit batch")
        _require(begin_call(self.epoch_path) == self.active, "serving epoch changed during batch")
        calls = []
        from img2blender.storage import file_hash

        for path in sorted(
            (Path(environment_root) / "episodes").glob("*/model_calls/*/weight_version.json")
        ):
            record = read_json(path)
            if record.get("epoch_sha256") != digest(self.active):
                continue
            _require(record.get("epoch") == self.active, "call epoch digest mismatch")
            turn = read_json(path.with_name("turn.json"))
            _require(record.get("raw_sha256") == digest(turn["raw"]), "native response changed")
            calls.append({"path": str(path.resolve()), "sha256": file_hash(path)})
        _require(bool(calls), "no native model calls recorded for this refit batch")
        path = self.manifest_path
        manifest = (
            read_json(path)
            if path.exists()
            else {"schema_version": 1, "start_step": self.start_step, "steps": []}
        )
        _require(
            manifest.get("schema_version") == 1 and manifest.get("start_step") == self.start_step,
            "invalid existing refit manifest",
        )
        _require(
            [r["step"] for r in manifest["steps"]] == list(range(self.start_step + 1, step)),
            "refit manifest does not contain the preceding batches",
        )
        manifest["steps"].append(
            {
                "step": step,
                "version": self.active["version"],
                "epoch": self.active,
                "learner_weights": self.active["learner_weights"],
                "serving_shards": self.active["serving_shards"],
                "calls": calls,
            }
        )
        write_json(path, manifest)
        self.finished.add(step)
