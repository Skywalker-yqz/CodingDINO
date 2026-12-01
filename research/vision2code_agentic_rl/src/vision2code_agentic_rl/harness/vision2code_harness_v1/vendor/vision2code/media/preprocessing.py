"""Deterministic, cached video observations, separate from frozen scoring frames.

No teacher calls, generated programs or private reference code are used here.
Artifacts and temporary decoder files belong to the caller's data directory.
"""
import argparse
import bisect
import hashlib
import io
import json
import math
from functools import lru_cache
from pathlib import Path
import subprocess

from PIL import Image, ImageDraw

from . import media_executable
from ..core.store import atomic, canonical, digest
from ..core.types import Blob, Task


DEFAULTS = {
    'enabled': True, 'reference_fps': 4.0, 'max_reference_frames': 128,
    'max_side': 512, 'max_duration_seconds': 30.0,
    'max_source_bytes': 256 * 1024**2, 'decode_timeout_seconds': 120,
    'initial_attachment': 'timeline',
}


def options(config=None):
    result = {**DEFAULTS, **(config or {})}
    if set(result) != set(DEFAULTS):
        raise ValueError('Unknown video preprocessing option')
    if type(result['enabled']) is not bool:
        raise ValueError('Video preprocessing enabled must be boolean')
    for key, low, high in [('reference_fps', .1, 30), ('max_duration_seconds', .1, 3600)]:
        value = result[key]
        if type(value) not in (int, float) or not math.isfinite(value) or not low <= value <= high:
            raise ValueError('Invalid video preprocessing ' + key)
    for key, low, high in [('max_reference_frames', 2, 256), ('max_side', 64, 2048),
                           ('max_source_bytes', 1, 1024**3), ('decode_timeout_seconds', 1, 600)]:
        if type(result[key]) is not int or not low <= result[key] <= high:
            raise ValueError('Invalid video preprocessing ' + key)
    if result['initial_attachment'] not in ('timeline', 'scoring_frames'):
        raise ValueError('initial_attachment must be timeline or scoring_frames')
    return result


def implementation_identity():
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


@lru_cache(maxsize=1)
def decoder_identity():
    from PIL import __version__ as pillow_version
    versions = {tool: subprocess.check_output([media_executable(tool), '-version'], text=True, timeout=10)
                for tool in ('ffmpeg', 'ffprobe')}
    return digest({'versions': versions, 'pillow': pillow_version})


def cached_manifest(store, ref, identity):
    manifest = store.json(ref)
    if manifest['identity'] != identity:
        raise ValueError('Video preprocessing cache identity mismatch')
    for frame in manifest['reference_frames'] + manifest['scoring_frames']:
        store.read(Blob.model_validate(frame['image_ref']))
    store.read(Blob.model_validate(manifest['timeline_ref']))
    store.read(Blob.model_validate(manifest['public_manifest_ref']))
    return manifest


def sample_indices(times, fps, limit):
    """Nearest actual PTS, unique and ordered; always preserve both endpoints."""
    if len(times) < 2 or any(not math.isfinite(t) for t in times) or times != sorted(set(times)):
        raise ValueError('Video must have distinct, increasing presentation timestamps')
    count = min(limit, max(2, math.ceil(times[-1] * fps) + 1))
    # A bounded regular grid; no duplicate frames or synthetic trailing padding.
    requested = [i / fps for i in range(count - 1)]
    if (count - 1) / fps < times[-1]:
        requested = [times[-1] * i / (count - 1) for i in range(count)]
    else:
        requested.append(times[-1])
    indices = set()
    for t in requested:
        right = min(bisect.bisect_left(times, t), len(times) - 1)
        indices.add(min({max(0, right - 1), right}, key=lambda j: (abs(times[j] - t), j)))
    return sorted(indices | {0, len(times) - 1})


def timeline(store, frames, columns=4):
    """Aspect-preserving labeled overview; individual PNGs remain authoritative."""
    cell_w, cell_h = 256, 224
    sheet = Image.new('RGB', (columns * cell_w, math.ceil(len(frames) / columns) * cell_h), 'white')
    draw = ImageDraw.Draw(sheet)
    for n, frame in enumerate(frames):
        with Image.open(io.BytesIO(store.read(Blob.model_validate(frame['image_ref'])))) as raw:
            image = raw.convert('RGB'); image.thumbnail((cell_w - 8, cell_h - 30))
        x, y = n % columns * cell_w, n // columns * cell_h
        sheet.paste(image, (x + (cell_w - image.width) // 2, y + 2))
        draw.text((x + 5, y + cell_h - 24), f"{frame['observation_id']}  {frame['time_seconds']:.6f}s", fill='black')
    sheet.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
    output = io.BytesIO(); sheet.save(output, format='PNG')
    return store.put(output.getvalue(), 'image/png')


def prepare(task, store, directory, config=None):
    """Prepare an actor-visible frame bank without changing Task/scoring identity."""
    cfg = options(config)
    if task.input_modality != 'video' or not cfg['enabled']:
        return None
    if task.task_type not in ('html', 'svg', 'threejs', 'blender', 'chart'):
        raise ValueError('Unsupported temporal task_type')
    if task.video.duration_seconds > cfg['max_duration_seconds']:
        raise ValueError('Video exceeds configured duration; explicitly prepare continuous clips first')
    if task.video.source_ref.size > cfg['max_source_bytes']:
        raise ValueError('Video exceeds configured source byte limit')
    identity = digest({'task': task, 'options': cfg, 'implementation': implementation_identity(),
                       'decoder_identity': decoder_identity()})
    directory = Path(directory); directory.mkdir(parents=True, exist_ok=True)
    receipt = directory / 'preprocessing.json'
    if receipt.exists():
        saved = json.loads(receipt.read_text())
        if saved['identity'] != identity:
            raise ValueError('Video preprocessing identity changed; use a new run directory')
        return cached_manifest(store, Blob.model_validate(saved['manifest_ref']), identity)
    shared = store.cache_get('video_preprocessing_v1', identity)
    if shared:
        manifest = cached_manifest(store, shared, identity)
        atomic(receipt, canonical({'identity': identity, 'manifest_ref': shared.model_dump()}))
        return manifest
    source = directory / 'source.mp4'
    atomic(source, store.read(task.video.source_ref))
    probe = subprocess.run(
        [media_executable('ffprobe'), '-v', 'error', '-select_streams', 'v:0', '-show_streams', '-show_frames',
         '-show_entries', 'stream=index,width,height,time_base,duration:stream_tags=rotate:stream_side_data=rotation:frame=best_effort_timestamp,best_effort_timestamp_time',
         '-of', 'json', str(source)], check=True, capture_output=True, timeout=cfg['decode_timeout_seconds'])
    info = json.loads(probe.stdout); stream = info['streams'][0]
    decoded = [f for f in info['frames'] if 'best_effort_timestamp_time' in f]
    if len(decoded) < 2:
        raise ValueError('Too few timestamped decoded video frames')
    origin = float(decoded[0]['best_effort_timestamp_time'])
    times = [float(f['best_effort_timestamp_time']) - origin for f in decoded]
    if times[-1] > cfg['max_duration_seconds'] or times[-1] > task.video.duration_seconds + .1:
        raise ValueError('Decoded video duration differs from Task')
    indices = sample_indices(times, cfg['reference_fps'], cfg['max_reference_frames'])
    rotation = next((float(s['rotation']) for s in stream.get('side_data_list', []) if 'rotation' in s),
                    float(stream.get('tags', {}).get('rotate', 0)))
    if rotation % 90:
        raise ValueError('Unsupported non-right-angle display rotation')
    width, height = stream['width'], stream['height']
    if int(rotation) % 180:
        width, height = height, width
    scale = min(1, cfg['max_side'] / max(width, height))
    width, height = max(1, round(width * scale)), max(1, round(height * scale))
    selected = '+'.join(f'eq(n\\,{i})' for i in indices)
    subprocess.run([media_executable('ffmpeg'), '-nostdin', '-v', 'error', '-threads', '2', '-i', str(source), '-an',
                    '-vf', f'select={selected},scale={width}:{height}:flags=lanczos', '-vsync', '0',
                    '-frames:v', str(len(indices)), '-y', str(directory / 'reference_%04d.png')],
                   check=True, capture_output=True, timeout=cfg['decode_timeout_seconds'])
    frames = []
    for n, index in enumerate(indices):
        blob = store.put((directory / f'reference_{n+1:04d}.png').read_bytes(), 'image/png')
        frames.append({'observation_id': f'vref_{n:04d}', 'file': f'video_frames/frame_{n:04d}.png',
                       'source_frame_index': index, 'source_pts': int(decoded[index]['best_effort_timestamp']),
                       'time_base': stream['time_base'], 'time_seconds': times[index],
                       'source_time_seconds': float(decoded[index]['best_effort_timestamp_time']),
                       'nominal_original_time_seconds': task.video.clip_start_seconds + times[index],
                       'image_ref': blob.model_dump()})
    obs = {o.id: o for o in task.observations}
    scored = [{'observation_id': im.observation_id, 'file': 'target.png' if n == 0 else f'target_{n}.png',
               'time_seconds': obs[im.observation_id].time_seconds, 'image_ref': im.blob.model_dump()}
              for n, im in enumerate(task.images) if im.role == 'target']
    sheet = timeline(store, scored)
    public = {'version': 'vision2code.video_observations.v1', 'duration_seconds': task.video.duration_seconds,
              'reference_frames': [{k: f[k] for k in ('observation_id', 'file', 'time_seconds', 'source_frame_index')} for f in frames],
              'scoring_frames': [{k: f[k] for k in ('observation_id', 'file', 'time_seconds')} for f in scored],
              'timeline_file': 'target_timeline.png',
              'sampling': 'bounded_regular_time_nearest_actual_pts_endpoints_no_padding',
              'reference_fps_requested': cfg['reference_fps'], 'actual_frame_count': len(frames),
              'scoring_frames_changed': False, 'audio_policy': 'ignored'}
    manifest = {**public, 'reference_frames': frames, 'scoring_frames': scored,
                'identity': identity, 'options': cfg, 'task_type': task.task_type,
                'source_ref': task.video.source_ref.model_dump(), 'time_origin_seconds': origin,
                'clip_start_seconds': task.video.clip_start_seconds, 'display_rotation_degrees': rotation,
                'display_rotation_applied_by': 'ffmpeg_autorotate', 'output_size': [width, height],
                'ffprobe_ref': store.put(probe.stdout, 'application/json').model_dump(),
                'timeline_ref': sheet.model_dump(),
                'public_manifest_ref': store.put(json.dumps(public, indent=2).encode(), 'application/json').model_dump(),
                'ffmpeg_version': subprocess.check_output([media_executable('ffmpeg'), '-version'], text=True).splitlines()[0],
                'implementation_sha256': implementation_identity(), 'decoder_identity': decoder_identity()}
    ref = store.put_json(manifest)
    store.cache_put('video_preprocessing_v1', identity, ref)
    atomic(receipt, canonical({'identity': identity, 'manifest_ref': ref.model_dump()}))
    return manifest


def prepare_clip(path, directory, store, start_seconds=0., duration_seconds=None, frame_count=8):
    """Explicit continuous clipping; never invent scene boundaries, loop or pad."""
    from .video import decode_video
    path, directory = Path(path), Path(directory)
    if not math.isfinite(start_seconds) or start_seconds < 0:
        raise ValueError('Invalid clip start')
    if duration_seconds is not None and (not math.isfinite(duration_seconds) or not 0 < duration_seconds <= 30):
        raise ValueError('Clip duration must be in (0,30]')
    directory.mkdir(parents=True, exist_ok=True)
    original = store.put(path.read_bytes(), 'video/mp4')
    specification = {'source_ref': original.model_dump(), 'start_seconds': start_seconds,
                     'duration_seconds': duration_seconds, 'frame_count': frame_count}
    receipt = directory / 'clip_specification.json'
    if receipt.exists() and json.loads(receipt.read_text()) != specification:
        raise ValueError('Clip inputs changed; choose another directory')
    if start_seconds == 0 and duration_seconds is None:
        source = path
    else:
        source = directory / 'clip.mp4'
        if not source.exists() or not receipt.exists():
            temporary = directory / 'clip.pending.mp4'
            command = [media_executable('ffmpeg'), '-nostdin', '-v', 'error', '-threads', '2', '-i', str(path),
                       '-ss', str(start_seconds)]
            if duration_seconds is not None: command += ['-t', str(duration_seconds)]
            command += ['-an', '-vsync', '0', '-c:v', 'libx264', '-threads', '2', '-preset', 'fast', '-crf', '18', '-y', str(temporary)]
            subprocess.run(command, check=True, capture_output=True, timeout=180)
            temporary.replace(source)
    video, images, observations, decoded = decode_video(source, directory / 'decoded', store, frame_count=frame_count)
    tolerance = max(.1, video.duration_seconds / max(1, len(decoded['frames']) * 10))
    if duration_seconds is not None and abs(video.duration_seconds - duration_seconds) > tolerance:
        raise ValueError('Source ended early; clip was not padded')
    video = video.model_copy(update={'clip_start_seconds': start_seconds})
    atomic(receipt, canonical(specification))
    atomic(directory / 'source_mapping.json', canonical({**specification, 'clip_ref': video.source_ref.model_dump(),
           'actual_duration_seconds': video.duration_seconds, 'source_time_mapping': 'nominal_source_time = requested_clip_start + actual_clip_relative_pts; not an exact original-frame correspondence',
           'no_looping_or_padding': True}))
    return video, images, observations, decoded
