"""Download pinned public benchmark releases with size/hash verification and receipts."""
import argparse
import concurrent.futures
import hashlib
import json
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent
DATA = (ROOT / 'data').resolve()
RECEIPTS = (ROOT / 'receipts').resolve()
SOURCES = {
    '3dcodebench': ('YipengGao/3DCode', 'vision2code/img_to_3d/3dcodebench'),
    '3dharnessbench': ('lingada/3DHarnessBench', 'vision2code/img_to_3d/3dharnessbench'),
    'animation2code': ('anim2code/dataset', 'video2code/animation2code'),
    'cc_hard': ('xcodemind/CC-HARD', 'vision2code/img_to_web/cc_hard'),
    'vfig': ('QijiaHe/VFIG-Bench', 'vision2code/img_to_svg/vfig'),
    'drawai_bench': ('caopu/DrawAI-Bench-Lite', 'vision2code/img_to_svg/drawai_bench'),
    '4d_real': ('4DCodeBench/Dataset-Real-World', 'video2code/4dcodebench/raw_real_holder'),
    '4d_synthetic': ('4DCodeBench/Dataset-Synthetic', 'video2code/4dcodebench/raw_synthetic_holder'),
    'compass': ('code2video-compass/Code2Video-Compass', 'video2code/code2video_compass_v2v'),
}
PINNED_REVISIONS = {'drawai_bench': '711808882430bb59526e89218f6621baa1dda4d0'}


def fetch(url, dest, expected=None):
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    expected = expected or {}
    size = expected.get('size')
    sha = expected.get('lfs', {}).get('sha256')
    git_sha = expected.get('blobId') if not sha else None

    def verify(path):
        if size is not None and path.stat().st_size != size:
            raise ValueError(f'size mismatch {path}')
        digest = hashlib.sha256()
        git = hashlib.sha1(f'blob {path.stat().st_size}\0'.encode())
        with path.open('rb') as stream:
            for chunk in iter(lambda: stream.read(4 * 1024**2), b''):
                digest.update(chunk)
                git.update(chunk)
        value = digest.hexdigest()
        if sha and value != sha:
            raise ValueError(f'SHA256 mismatch {path}')
        if git_sha and git.hexdigest() != git_sha:
            raise ValueError(f'Git blob mismatch {path}')
        return value

    if dest.exists():
        try:
            return dict(path=str(dest), sha256=verify(dest), bytes=dest.stat().st_size, reused=True)
        except ValueError:
            pass
    for attempt in range(6):
        try:
            partial = dest.with_name(dest.name + '.partial')
            with requests.get(url, stream=True, timeout=(25, 120)) as response:
                if response.status_code == 429:
                    # Honor the upstream window instead of hammering a rate-limited endpoint.
                    delay = min(600, max(5, int(response.headers.get('Retry-After', '60'))))
                    time.sleep(delay + 1)
                    response.raise_for_status()
                response.raise_for_status()
                with partial.open('wb') as stream:
                    for chunk in response.iter_content(1024**2):
                        stream.write(chunk)
            digest = verify(partial)
            partial.replace(dest)
            return dict(path=str(dest), sha256=digest, bytes=dest.stat().st_size, reused=False)
        except Exception:
            if attempt == 5:
                raise
            time.sleep(2 ** attempt)


def download(name, workers=12):
    repo, relative = SOURCES[name]
    lock = RECEIPTS / (repo.replace('/', '__') + '.json')
    if lock.exists():
        metadata = json.loads(lock.read_text())
    else:
        endpoint = f'https://huggingface.co/api/datasets/{repo}'
        if name in PINNED_REVISIONS:
            endpoint += '/revision/' + PINNED_REVISIONS[name]
        response = requests.get(endpoint + '?blobs=true', timeout=60)
        response.raise_for_status()
        metadata = response.json()
        lock.write_text(json.dumps(metadata, indent=2))
    revision = metadata['sha']
    if name in PINNED_REVISIONS and revision != PINNED_REVISIONS[name]:
        raise ValueError(f'Cached dataset revision differs from official pin: {name}')
    files = metadata['siblings']
    if name == 'drawai_bench':
        # Parquet contains the same image bytes; use the official nonduplicated layout.
        files = [f for f in files if f['rfilename'].startswith(('images/', 'annotations/'))
                 or f['rfilename'] in {'manifest.json', 'README.md', 'SHA256SUMS'}]
    if name == '3dharnessbench':
        files = [f for f in files if f['rfilename'].startswith('benchmark/') or f['rfilename'] == 'README.md']
    if name == '3dcodebench':
        files = [f for f in files if f['rfilename'].startswith(('3DCodeBench/', '3DCodeBench_ModelLogs/inputs/'))]
    if name == 'animation2code':
        files = [f for f in files if f['rfilename'].startswith('data/test/') or f['rfilename'] == 'README.md']
    dest = DATA / relative / 'raw'
    if name.startswith('4d_'):
        dest = DATA / 'video2code/4dcodebench/raw' / name[3:]
    receipt = RECEIPTS / (name + '_download.jsonl')
    failures = []

    def one(f):
        url = f'https://huggingface.co/datasets/{repo}/resolve/{revision}/{f["rfilename"]}'
        try:
            return {'file': f['rfilename'], 'revision': revision, 'url': url, 'status': 'ok', **fetch(url, dest / f['rfilename'], f)}
        except Exception as error:
            return {'file': f['rfilename'], 'revision': revision, 'url': url, 'status': 'error', 'error': str(error)}

    with receipt.open('w') as log, concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        for i, row in enumerate(pool.map(one, files), 1):
            log.write(json.dumps(row) + '\n')
            log.flush()
            if row['status'] != 'ok':
                failures.append(row)
            if i % 25 == 0 or row['status'] != 'ok' or i == len(files):
                print(name, i, '/', len(files), 'errors', len(failures), flush=True)
    summary = dict(name=name, repo=repo, revision=revision, files=len(files), errors=failures, root=str(dest))
    (RECEIPTS / (name + '_download_summary.json')).write_text(json.dumps(summary, indent=2))
    return not failures


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('names', nargs='+', choices=list(SOURCES))
    parser.add_argument('--workers', type=int, default=12)
    args = parser.parse_args()
    results = [download(name, args.workers) for name in args.names]
    raise SystemExit(0 if all(results) else 1)
