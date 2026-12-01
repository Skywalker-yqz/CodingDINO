"""Report every concurrent startup failure immediately instead of hiding it at join."""
import concurrent.futures
import json
import os
import re
import time
import traceback
from pathlib import Path


class RecordingInitExecutor(concurrent.futures.ThreadPoolExecutor):
    def submit(self, fn, /, *args, **kwargs):
        def tracked():
            root = Path(os.environ['BLENDER_INIT_REPORT_DIR'])
            root.mkdir(parents=True, exist_ok=True)
            phase=getattr(fn,'__qualname__',type(fn).__qualname__)
            name = re.sub('[^a-zA-Z0-9_-]', '_', phase)
            started = time.monotonic()
            try:
                result = fn(*args, **kwargs)
            except BaseException as exc:
                report = dict(passed=False, phase=phase, error_type=type(exc).__name__,
                              error=str(exc), traceback=traceback.format_exc(), seconds=time.monotonic()-started)
                destination=root/(name+'.failed.json')
                pending=destination.with_suffix('.pending')
                pending.write_text(json.dumps(report, indent=2));pending.replace(destination)
                traceback.print_exc()
                raise
            destination=root/(name+'.passed.json')
            pending=destination.with_suffix('.pending')
            pending.write_text(json.dumps(
                dict(passed=True, phase=phase, seconds=time.monotonic()-started), indent=2))
            pending.replace(destination)
            return result
        return super().submit(tracked)


def install(grpo_module, output):
    os.environ['BLENDER_INIT_REPORT_DIR'] = str(output)
    previous=grpo_module.ThreadPoolExecutor
    grpo_module.ThreadPoolExecutor = RecordingInitExecutor
    return previous
