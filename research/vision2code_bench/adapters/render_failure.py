"""Distinguish explicit candidate JS exceptions from postprocessing failures."""
import json
from pathlib import Path

def candidate_execution_failure(path, artifact_sha256):
    path = Path(path)
    if not path.exists():
        return False
    try:
        record = json.loads(path.read_text())
        worker = json.loads(record['error'])
        return (record['artifact_sha256'] == artifact_sha256
                and worker.get('status') == 'failed'
                and worker.get('reason') == 'scene_time_hook_error'
                and 'https://artifact.invalid/' in worker.get('message', '')
                and worker.get('progress', {}).get('phase') == 'seek')
    except (OSError, ValueError, KeyError, TypeError):
        return False
