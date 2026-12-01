"""Opt-in driver adapter, installed AFTER the qualified aligned-refit adapter."""

import functools
import json
import os
import socket
from pathlib import Path
from img2blender.rl.sdk22.scheduler.turn_router import Router, serve
from img2blender.rl.sdk22.scheduler.affinity import SchedulerConfig


def install(grpo_module, output, refit_output, initial_version, scheduler):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    cfg = SchedulerConfig.model_validate(scheduler)
    router = Router(
        limit=cfg.model_concurrency,
        per_replica=cfg.per_replica,
        episodes_per_replica=cfg.episodes_per_replica,
        mode=cfg.mode,
        affinity_config=cfg,
        event_path=output / "events.jsonl",
    )
    server = serve(router)
    import ray

    ip = ray.util.get_node_ip_address()
    endpoint = Path(os.environ["BLENDER_TURN_ROUTER_FILE"])
    endpoint.parent.mkdir(parents=True, exist_ok=True)
    endpoint.write_text(json.dumps(dict(url=f"http://{ip}:{server.server_port}", pid=os.getpid())))
    original = grpo_module.refit_policy_generation
    if not getattr(original, "_aligned_closure_adapter", False):
        raise RuntimeError("Qualified atomic refit must be installed first")
    next_version = initial_version

    @functools.wraps(original)
    def refit(policy, generation, colocated, *args, **kwargs):
        nonlocal next_version
        router.pause()
        result = original(policy, generation, colocated, *args, **kwargs)
        # Native aligned_release returns actual version, after all byte digests.
        receipt = json.loads((Path(refit_output) / f"refit_v{next_version}.json").read_text())
        if not receipt["completed"] or receipt["version"] != next_version:
            raise RuntimeError("No successful native refit receipt")
        router.publish(
            next_version, list(generation.dp_openai_server_base_urls), receipt["released"]
        )
        next_version += 1
        return result

    grpo_module.refit_policy_generation = refit
    return router, server
