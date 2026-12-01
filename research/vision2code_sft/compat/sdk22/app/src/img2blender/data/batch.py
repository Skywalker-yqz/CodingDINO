import asyncio
import traceback

from img2blender.harness.runner import run_episode
from img2blender.providers.http import ChatClient
from img2blender.storage import write_json
from img2blender.tasks.prepare import ReferenceRejected, prepare


async def generate(manager, tasks):
    config = manager.config
    if config.model is None:
        raise ValueError("generate requires model configuration")
    semaphore = asyncio.Semaphore(config.concurrency)

    async def one(task):
        async with semaphore:
            try:
                model = ChatClient(config.model)
                if config.prepare_images:
                    task = await prepare(task, model, config.output / "prepared" / task.id)
                result = await run_episode(manager, model, task, task.id)
                return {
                    "task_id": task.id,
                    "status": result["state"]["status"],
                    "episode_id": result["episode_id"],
                    "evaluation": result["state"]["evaluation"],
                }
            except ReferenceRejected as exc:
                return {
                    "task_id": task.id,
                    "status": "reference_" + exc.verdict["decision"],
                    "screening": exc.verdict,
                }
            except Exception as exc:
                error = {
                    "task_id": task.id,
                    "status": "infrastructure_pending",
                    "error": str(exc),
                    "error_type": type(exc).__module__ + "." + type(exc).__qualname__,
                    "error_kind": "infrastructure",
                }
                record = {**error, "traceback": traceback.format_exc()}
                try:
                    write_json(config.output / "failures" / (task.id + ".json"), record)
                except Exception as recording_error:
                    # Finish the other tasks even if the failure directory is
                    # unavailable. Preserve both faults in the batch summary.
                    error = {
                        **record,
                        "recording_error": str(recording_error),
                        "recording_error_type": type(recording_error).__module__
                        + "."
                        + type(recording_error).__qualname__,
                        "recording_traceback": traceback.format_exc(),
                    }
                return error

    results = await asyncio.gather(*(one(task) for task in tasks))
    write_json(
        config.output / "summary.json",
        {
            "complete": not any(r["status"] == "infrastructure_pending" for r in results),
            "results": results,
        },
    )
    return results
