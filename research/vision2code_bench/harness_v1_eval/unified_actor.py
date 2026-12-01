# SPDX-License-Identifier: Apache-2.0
"""Unified multi-mode Vision2Code Harness v1 node actor with LPT claiming & sticky least-loaded routing."""

from __future__ import annotations

import argparse
import asyncio
import fcntl
import hashlib
import json
import os
import shutil
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Any

import aiohttp

from vision2code.core.store import Store, atomic, canonical
from vision2code_agentic_rl.harness.common.completion_http import request_completion
from vision2code_agentic_rl.harness.vision2code_harness_v1.agent import run_episode
from vision2code_agentic_rl.harness.vision2code_harness_v1.backend import UnifiedHarness
from vision2code_agentic_rl.harness.vision2code_harness_v1.config import (
    Vision2CodeConfig,
    load_config,
)
from vision2code_agentic_rl.harness.vision2code_harness_v1.data import prepare_task
from vision2code_agentic_rl.harness.vision2code_harness_v1.runtime import prepare


class RenderBoundedHarness(UnifiedHarness):
    def __init__(
        self,
        store: Store,
        profiles: dict[str, Any],
        render_sem: threading.BoundedSemaphore,
    ) -> None:
        super().__init__(store, profiles)
        self._render_sem = render_sem

    async def execute(self, *args: Any, **kwargs: Any) -> Any:
        while not self._render_sem.acquire(blocking=False):
            await asyncio.sleep(0.05)
        try:
            return await super().execute(*args, **kwargs)
        finally:
            self._render_sem.release()

    async def render(self, *args: Any, **kwargs: Any) -> Any:
        while not self._render_sem.acquire(blocking=False):
            await asyncio.sleep(0.05)
        try:
            return await super().render(*args, **kwargs)
        finally:
            self._render_sem.release()


def _find_verified_local_root(source: str) -> str | None:
    origin = Path(source)
    fingerprint = hashlib.sha256((origin / "manifest.json").read_bytes()).hexdigest()
    identity = hashlib.sha256(
        (str(origin.resolve()) + fingerprint).encode()
        + ((origin / "render_policy.json").read_bytes() if (origin / "render_policy.json").exists() else b"")
    ).hexdigest()[:16]
    for parent in sorted(Path("/tmp").glob("v2c-*")) + sorted(Path("/tmp").glob("official-video-*")):
        candidate = parent / identity
        ready = candidate / "READY.json"
        if ready.is_file() and (candidate / "rootfs/dev/null").exists():
            try:
                if json.loads(ready.read_text()).get("source_manifest_sha256") == fingerprint:
                    return str(candidate)
            except Exception:
                continue
    return None


def stage_local_runtime(
    campaign_root: Path,
    sample_harness_path: Path,
    node_folder: Path,
    task_id: str,
) -> dict[str, str]:
    """Prepare or reuse node-local /tmp chroot sandboxes once per node."""
    raw = json.loads(sample_harness_path.read_text())
    sources = {str(raw["shell_base"])}
    for profile in raw["runtime_profiles"].values():
        sources.update(str(profile[k]) for k in ("base", "render_base") if k in profile)

    mapping: dict[str, str] = {}
    missing: set[str] = set()
    for src in sorted(sources):
        found = _find_verified_local_root(src)
        if found is not None:
            mapping[src] = found
        else:
            missing.add(src)

    if missing:
        lock_file = Path("/tmp/v2c-bench-v1-shared.lock").open("w")
        try:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
            minimal_profiles = {
                f"src_{i}": {"base": src} for i, src in enumerate(sorted(missing))
            }
            first_missing = sorted(missing)[0]
            minimal_cfg = node_folder / "runtime_missing_sources.json"
            minimal_cfg.write_text(
                json.dumps({"shell_base": first_missing, "runtime_profiles": minimal_profiles}) + "\n"
            )
            prepare(
                minimal_cfg,
                Path("/tmp/v2c-bench-v1-shared"),
                node_folder / "runtime_staged_missing.json",
            )
            staged_map = json.loads((node_folder / "runtime_staged_missing.json").read_text())["mapping"]
            mapping.update(staged_map)
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
            lock_file.close()

    (node_folder / "runtime.json").write_text(
        json.dumps({"mapping": mapping, "reused_count": len(sources) - len(missing)}, indent=2) + "\n"
    )
    return mapping


def apply_runtime_mapping(raw_cfg: dict[str, Any], mapping: dict[str, str]) -> Vision2CodeConfig:
    patched = json.loads(json.dumps(raw_cfg))
    patched["shell_base"] = mapping[patched["shell_base"]]
    for profile in patched["runtime_profiles"].values():
        for key in ("base", "render_base"):
            if key in profile and profile[key] in mapping:
                profile[key] = mapping[profile[key]]
    return Vision2CodeConfig.model_validate(patched)


async def request_with_transient_retry(
    session: aiohttp.ClientSession,
    endpoint: str,
    payload: dict[str, Any],
    headers: dict[str, str],
    *,
    server_context_budget: bool,
) -> dict[str, Any]:
    for attempt in range(4):
        try:
            return await request_completion(
                session,
                endpoint,
                payload,
                headers=headers,
                server_context_budget=server_context_budget,
            )
        except aiohttp.ClientResponseError as err:
            if err.status in {502, 503, 504} and attempt < 3:
                await asyncio.sleep(2 * (attempt + 1))
                continue
            raise


async def run_unified_actor(args: argparse.Namespace) -> None:
    from nemo_gym.global_config import (
        GlobalConfigDictParserConfig,
        set_global_config_dict,
    )

    set_global_config_dict(
        GlobalConfigDictParserConfig(
            initial_global_config_dict=GlobalConfigDictParserConfig.NO_MODEL_GLOBAL_CONFIG_DICT,
            skip_load_from_cli=True,
            skip_load_from_dotenv=True,
            offline=True,
        )
    )

    root = args.campaign.resolve()
    plan = json.loads((root / "plan.json").read_text())
    server_cfg = json.loads((root / "server_config.json").read_text())
    cohort_by_id = {r["sample_id"]: r for r in json.loads((root / "cohort.json").read_text())}
    queue_items: list[dict[str, Any]] = json.loads((root / "unified_queue_lpt.json").read_text())

    rank = int(os.environ.get("SOFY_NODE_RANK", "0"))
    task_id = os.environ.get("SOFY_TASK_ID", "0")
    node_folder = root / "bench_nodes" / str(rank)
    node_folder.mkdir(parents=True, exist_ok=True)

    first_run_dir = Path(plan["modes"][0]["run_dir"])
    mapping = stage_local_runtime(
        root, first_run_dir / "configs/bench_harness.json", node_folder, task_id
    )

    configs_by_run: dict[str, Vision2CodeConfig] = {}
    for m in plan["modes"]:
        rdir = Path(m["run_dir"])
        raw_h = json.loads((rdir / "configs/bench_harness.json").read_text())
        cfg = apply_runtime_mapping(raw_h, mapping)
        assert cfg.harness_version == "vision2code_harness_v1"
        configs_by_run[m["name"]] = cfg
        local_out = node_folder / f"harness_local_{m['name']}.json"
        local_out.write_text(cfg.model_dump_json(indent=2) + "\n")

    endpoints = list(args.endpoints)
    actor_sem = asyncio.Semaphore(int(server_cfg["actor_concurrency_per_node"]))
    render_sem = threading.BoundedSemaphore(int(server_cfg["render_concurrency_per_node"]))
    model_limit = int(server_cfg["model_concurrency_per_endpoint"])
    endpoint_sems = {ep: asyncio.Semaphore(model_limit) for ep in endpoints}
    active_episodes = {ep: 0 for ep in endpoints}

    score_queue_path = node_folder / "score_queue.jsonl"
    score_lock = asyncio.Lock()
    prompt_path = Path(server_cfg["system_prompt"])
    model_name = server_cfg["served_model_name"]
    seed = int(plan.get("seed", 20261116))

    stats = {"claimed": 0, "completed": 0, "submitted": 0, "infra_retried": 0, "errors": 0}
    cursor = 0
    cursor_lock = asyncio.Lock()

    async with aiohttp.ClientSession(
        connector=aiohttp.TCPConnector(limit=0),
        timeout=aiohttp.ClientTimeout(total=None, sock_connect=60),
        trust_env=False,
    ) as session:

        async def execute_sample(item: dict[str, Any], *, allow_reclaim: bool = False) -> None:
            run_name = item["run_name"]
            run_dir = Path(item["run_dir"])
            sid = item["sample_id"]
            row = cohort_by_id[sid]
            config = configs_by_run[run_name]

            sample_dir = run_dir / "results/samples" / sid
            receipt_path = sample_dir / "result.json"
            if receipt_path.is_file():
                existing = json.loads(receipt_path.read_text())
                if existing["score"]["status"] != "infrastructure_error" or not allow_reclaim:
                    return

            sample_dir.mkdir(parents=True, exist_ok=True)
            claim_dir = sample_dir / (
                f".retry_claim_{rank}" if allow_reclaim else ".distributed_claim"
            )
            if not allow_reclaim:
                try:
                    claim_dir.mkdir()
                except FileExistsError:
                    return
            else:
                try:
                    (sample_dir / ".recovery_claim").mkdir()
                except FileExistsError:
                    return
                # Archive failed attempt before clean retry
                old_ep = sample_dir / "episode"
                if old_ep.exists():
                    shutil.move(str(old_ep), str(sample_dir / f"episode_failed_{int(time.time())}"))
                old_store = sample_dir / "store"
                if old_store.exists():
                    shutil.move(str(old_store), str(sample_dir / f"store_failed_{int(time.time())}"))
                if receipt_path.exists():
                    shutil.move(
                        str(receipt_path),
                        str(sample_dir / f"result_failed_{int(time.time())}.json"),
                    )
                stats["infra_retried"] += 1

            stats["claimed"] += 1
            # Sticky least-loaded replica selection for 100% prefix-cache hit rate + load balance
            chosen_ep = min(endpoints, key=lambda ep: active_episodes[ep])
            active_episodes[chosen_ep] += 1
            trajectory_id = hashlib.sha256(
                f"{run_dir.resolve()}:{sid}".encode()
            ).hexdigest()
            call_idx = 0

            async def call(payload: dict[str, Any]) -> dict[str, Any]:
                nonlocal call_idx
                call_idx += 1
                headers = {
                    "X-Trajectory-ID": trajectory_id,
                    "X-Request-ID": f"{trajectory_id}:{call_idx}",
                }
                async with endpoint_sems[chosen_ep]:
                    return await request_with_transient_retry(
                        session,
                        chosen_ep,
                        payload,
                        headers,
                        server_context_budget=(config.context_budget_source == "vllm"),
                    )

            try:
                store = Store(sample_dir / "store")
                task_ref, artifact_ref = await asyncio.to_thread(
                    prepare_task, row, sample_dir, store, config
                )
                task_type = "chart" if row["output"] == "pythoncode" else row["output"]
                profile_key = ("video_" if row["modality"] == "video" else "") + task_type
                episode = await run_episode(
                    root=sample_dir / "episode",
                    harness=RenderBoundedHarness(store, config.runtime_profiles, render_sem),
                    task_ref=task_ref,
                    artifact_ref=artifact_ref,
                    profile=config.task_profiles[profile_key],
                    call=call,
                    model=model_name,
                    config=config,
                    prompt_path=prompt_path,
                    seed=seed,
                )
                value = {
                    **row,
                    "episode": episode,
                    "score": {
                        "status": "pending_scoring",
                        "dino": None,
                        "reward": None,
                        "execution_success": None,
                    },
                }
                if episode.get("submitted_ref"):
                    stats["submitted"] += 1
            except Exception as exc:
                stats["errors"] += 1
                value = {
                    **row,
                    "score": {
                        "status": "infrastructure_error",
                        "dino": None,
                        "reward": None,
                        "execution_success": False,
                    },
                    "error": str(exc),
                    "traceback": traceback.format_exc(),
                }
            finally:
                active_episodes[chosen_ep] -= 1

            atomic(receipt_path, canonical(value))
            stats["completed"] += 1
            async with score_lock:
                with score_queue_path.open("a") as sq:
                    sq.write(json.dumps({"receipt": str(receipt_path)}) + "\n")
                    sq.flush()
            print(
                json.dumps(
                    {
                        "rank": rank,
                        "run": run_name,
                        "id": sid,
                        "submitted": bool(value.get("episode", {}).get("submitted_ref")),
                        "calls": value.get("episode", {}).get("model_calls"),
                        "done_on_node": stats["completed"],
                    }
                ),
                flush=True,
            )

        async def worker_loop() -> None:
            nonlocal cursor
            while True:
                async with cursor_lock:
                    if cursor >= len(queue_items):
                        return
                    # Stagger initial cursor slightly by rank only within same priority window if needed,
                    # or scan linearly since mkdir is <0.2ms for already-claimed items.
                    item = queue_items[cursor]
                    cursor += 1
                # Fast skip before acquiring actor slot if already claimed/done
                sdir = Path(item["run_dir"]) / "results/samples" / item["sample_id"]
                if (sdir / ".distributed_claim").exists() or (sdir / "result.json").exists():
                    continue
                async with actor_sem:
                    await execute_sample(item, allow_reclaim=False)

        num_workers = int(server_cfg["actor_concurrency_per_node"])
        await asyncio.gather(*(worker_loop() for _ in range(num_workers)))

        # Second pass: recover any rare infrastructure_error across the cohort so data is 100% complete
        recovery_candidates = []
        for item in queue_items:
            rpath = Path(item["run_dir"]) / "results/samples" / item["sample_id"] / "result.json"
            if rpath.is_file():
                try:
                    data = json.loads(rpath.read_text())
                    if data.get("score", {}).get("status") == "infrastructure_error":
                        recovery_candidates.append(item)
                except Exception:
                    pass
        for item in recovery_candidates:
            async with actor_sem:
                await execute_sample(item, allow_reclaim=True)

    (node_folder / "actor_summary.json").write_text(
        json.dumps({"rank": rank, **stats}, indent=2) + "\n"
    )


def main() -> None:
    try:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--campaign", type=Path, required=True)
        parser.add_argument("--endpoints", nargs="+", required=True)
        args = parser.parse_args()
        asyncio.run(run_unified_actor(args))
    except BaseException as exc:
        print(f"[unified_actor] FATAL: {exc!r}", flush=True)
        traceback.print_exc(file=sys.stdout)
        sys.stdout.flush()
        sys.stderr.flush()
        raise


if __name__ == "__main__":
    main()
