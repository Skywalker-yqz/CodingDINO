"""Verify the private FA3 build inside each actual learner/rollout process."""
import hashlib
import json
import os
from pathlib import Path


def audit():
    import torch
    import flash_attn_interface
    import flash_attn_3._C as extension
    root = Path(os.environ['FA3_LIBRARY_ROOT']).resolve()
    expected = json.loads(Path(os.environ['FA3_LIBRARY_RECEIPT']).read_text())
    rows = []
    for module, record in zip((flash_attn_interface, extension), expected['modules'], strict=True):
        path = Path(module.__file__).resolve()
        assert root in path.parents, (root, path)
        digest = hashlib.file_digest(path.open('rb'), 'sha256').hexdigest()
        assert str(path) == record['path'] and digest == record['sha256'], (path, digest, record)
        rows.append(dict(path=str(path), sha256=digest))
    schema = str(torch.ops.flash_attn_3.fwd.default._schema)
    assert schema == expected['fwd_schema']
    return dict(modules=rows, fwd_schema=schema, source_mode=os.environ['FA3_SOURCE_MODE'])
