"""Select the audited PPU partial-memory API without an SVG project flag.

The upstream SVG_RUNTIME_PROFILE switch also changes HTTP preprocessing. This
Blender adapter retains its qualified HTTP path and checks the actual installed
runtime before using the same PpuPartialSleep transaction.
"""
from importlib.metadata import version


def validate_runtime():
    installed = version("vllm")
    if installed != "0.27.0+v0.1.0.ppu2.2.0":
        raise RuntimeError("Unaudited Blender partial-sleep runtime: " + installed)
    return installed


async def sleep_preserving_requests(actor):
    validate_runtime()
    await actor.pause_generation_async(clear_cache=True)
    kept = len(actor.llm.output_processor.request_states)
    # Engine-level sleep drops CPU image caches. The upstream memory manager
    # invokes worker sleep only and tracks weight/KV wake-up tags explicitly.
    await actor._partial_sleep.sleep(actor.llm)
    return kept
