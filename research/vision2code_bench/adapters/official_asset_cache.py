"""Atomically seed checksum-pinned assets before official concurrent evaluators."""
import fcntl
import hashlib
import os
from pathlib import Path
import shutil
import tempfile
import time


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def seed(source, destination, expected):
    source, destination = Path(source), Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.with_name(destination.name + '.v2c.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if destination.is_file() and sha(destination) == expected:
            return destination
        if sha(source) != expected:
            raise ValueError(f'Pinned official asset checksum mismatch: {source}')
        with tempfile.NamedTemporaryFile(dir=destination.parent, prefix=destination.name + '.', suffix='.tmp', delete=False) as temporary:
            pending = Path(temporary.name)
        try:
            shutil.copyfile(source, pending)
            if sha(pending) != expected:
                raise ValueError(f'Local official asset copy checksum mismatch: {pending}')
            if destination.exists():
                archive = destination.with_name(destination.name + f'.invalid_before_v2c_{time.time_ns()}')
                os.link(destination, archive, follow_symlinks=False)
            pending.replace(destination)
        finally:
            pending.unlink(missing_ok=True)
    return destination
