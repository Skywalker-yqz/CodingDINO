"""PTS-grounded frame inputs; original videos and decoding receipts remain immutable."""
import bisect
import errno
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import time

from . import media_executable
from ..core.store import atomic, canonical
from ..core.types import ImageInput, Observation, Result, VideoInput


def run_media_command(command, launch_retries, *, text=False):
    """Retry only EFAULT before exec; never retry a decoder's nonzero exit.

    Pass a private environment snapshot instead of inheriting libc's mutable
    environment during concurrent task preparation. Persistent launch failures
    remain infrastructure errors; record transient ones in the decode receipt.
    """
    environment = dict(os.environ)
    for attempt in range(3):
        try:
            return subprocess.run(command, env=environment, check=True,
                                  capture_output=True, timeout=120, text=text)
        except OSError as exc:
            if exc.errno != errno.EFAULT or attempt == 2:
                if exc.errno == errno.EFAULT:
                    exc.add_note('Media process launch failed after 3 attempts; prior retries: '
                                 + json.dumps(launch_retries))
                raise
            launch_retries.append({'executable': command[0], 'errno': exc.errno,
                                   'failed_attempt': attempt + 1, 'stage': 'before_exec'})
            time.sleep(0.05 * (attempt + 1))


def agent_video_guidance(task, overview=False):
    observations = {o.id: o for o in task.observations}
    frames = []
    for n, im in enumerate(task.images):
        if im.role != 'target':
            continue
        frames.append({'file': 'target.png' if n == 0 else f'target_{n}.png',
                       'observation_id': im.observation_id, 't_seconds': observations[im.observation_id].time_seconds})
    common = ('This is VIDEO reconstruction, not a still image. '
              + ('The attached overview contains timestamped samples of ONE video. ' if overview else
                 'The attached images are ordered samples of ONE video. ')
              + f'Duration: {task.video.duration_seconds:.6f} seconds. Audio is ignored. '
              'Reconstruct the visible appearance AND continuous motion/timing between samples. '
              'Do not embed reference frames/video or replace motion with a static picture. '
              'The workspace entry file already exists. Replace its contents or patch it with Update File. Use Add File only for new paths. '
              'One render call returns all declared frame times from the same code version. '
              'Use view_image(compare_current=true, observation_id=...) to compare a specific time, or paths/regions to inspect multiple frames. '
              'Frame order and workspace names: ' + json.dumps(frames))
    if task.task_type == 'svg':
        return common + ('\nWrite a native animated SVG using SMIL (animate, animateTransform, animateMotion, set) '
                         'and/or CSS keyframes. The browser seeks SVG and CSS animations to the requested absolute time. '
                         'Scripts, foreignObject, embedded raster/video and external assets are unsupported. '
                         'Use the target viewport and preserve non-looping/looping behavior observable in the clip.')
    if task.task_type == 'html':
        return common + '\nWrite index.html. Implement window.__VISION2CODE_SET_TIME__=(seconds)=>{...} to set the entire page to absolute time; set window.__VISION2CODE_READY__=true after initialization. CSS/Web Animations may also be used. Do not assume wall-clock playback.'
    if task.task_type == 'blender':
        return common + '\nWrite scene.py using Blender geometry and keyframes. The saved scene is reopened at frame 1 + seconds * scene.render.fps / scene.render.fps_base. Preserve animation in the .blend, including material/object/camera keyframes. No Python frame handlers are executed during evaluation.'
    if task.task_type == 'chart':
        return common + '\nWrite figure.py. The trusted renderer reexecutes it at each requested absolute VISION2CODE_TIME (seconds), also available in os.environ. Draw one Matplotlib figure/output.png for that time. Use deterministic geometry and motion, not target pixels.'
    return common + ('\nImplement window.__VISION2CODE_SET_TIME__ = (seconds) => { ...; renderer.render(scene,camera); }; '
                     'set window.__VISION2CODE_READY__ = true only after initialization. The time function must set the entire '
                     'scene/camera from absolute time, including repeated or backward seeks; use AnimationMixer.setTime when appropriate. '
                     'The renderer calls this function at each exact frame time with a paused clock. Do not depend on wall-clock or RAF advancement. '
                     'Your page may additionally run a requestAnimationFrame preview for human viewing. Use a real WebGL scene and the supplied local three.module.js.')


def sampled_frames(times, duration, frame_count, fps, max_frames):
    """Use a per-clip FPS grid, nearest real PTS, and no repeated source frames."""
    if len(times) < 2 or times != sorted(set(times)):
        raise ValueError('Video needs distinct increasing presentation timestamps')
    if fps is None:
        requested = [times[-1] * i / (frame_count - 1) for i in range(frame_count)]
    else:
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError('Video FPS must be positive and finite')
        count = max(1, math.ceil(duration * fps - 1e-8))
        if count > max_frames:
            raise ValueError('FPS timeline exceeds video_max_frames; never silently truncate a clip')
        requested = [i / fps for i in range(count)]
    chosen = {}
    for t in requested:
        right = min(bisect.bisect_left(times, t), len(times) - 1)
        index = min({max(0, right - 1), right}, key=lambda j: (abs(times[j] - t), j))
        chosen.setdefault(index, t)
    if fps is None and len(chosen) != frame_count:
        raise ValueError('Repeated sample frame')
    # Very short clips still need two distinct observations to describe motion.
    if len(chosen) == 1:
        chosen[len(times) - 1] = times[-1]
    if len(chosen) > max_frames:
        raise ValueError('Video observation limit exceeded')
    return list(chosen.items())


def decode_video(path, directory, store, frame_count=8, max_side=512, *, fps=None, max_frames=128):
    path, directory = Path(path), Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    source = store.put(path.read_bytes(), 'video/mp4')
    decode_request = dict(frame_count=frame_count if fps is None else None,
                          fps=fps, max_side=max_side, max_frames=max_frames)
    receipt = directory / 'decode_manifest.json'
    if receipt.exists():
        manifest = json.loads(receipt.read_text())
        compatible = (manifest.get('decode_request') == decode_request if 'decode_request' in manifest else
                      fps is None and manifest['frame_count'] == frame_count and manifest['max_side'] == max_side)
        if manifest['source_ref'] != source.model_dump() or not compatible:
            raise ValueError('Video decode inputs changed; choose another directory')
    else:
        launch_retries = []
        command = [media_executable('ffprobe'), '-v', 'error', '-select_streams', 'v:0', '-show_streams', '-show_frames',
                   '-show_entries', 'stream=index,width,height,time_base,duration,avg_frame_rate:stream_tags=rotate:stream_side_data=rotation:frame=best_effort_timestamp,best_effort_timestamp_time',
                   '-of', 'json', str(path)]
        raw = run_media_command(command, launch_retries).stdout
        info = json.loads(raw); stream = info['streams'][0]
        source_frames = [f for f in info['frames'] if 'best_effort_timestamp_time' in f]
        if len(source_frames) < 2 or fps is None and len(source_frames) < frame_count:
            raise ValueError('Too few decoded frames')
        original_start = float(source_frames[0]['best_effort_timestamp_time'])
        times = [float(f['best_effort_timestamp_time']) - original_start for f in source_frames]
        if times != sorted(set(times)):
            raise ValueError('Non-monotonic/duplicate video timestamps')
        duration = float(stream.get('duration') or times[-1] + times[1] - times[0])
        if not math.isfinite(duration) or not 0 < duration <= 3600:
            raise ValueError('Invalid video duration')
        selected = sampled_frames(times, duration, frame_count, fps, max_frames)
        indices = [index for index, _ in selected]
        actual_count = len(indices)
        width, height = int(stream['width']), int(stream['height'])
        original_size = [width, height]
        rotation = next((float(s['rotation']) for s in stream.get('side_data_list', []) if 'rotation' in s),
                        float(stream.get('tags', {}).get('rotate', 0)))
        if rotation % 90:
            raise ValueError('Unsupported video display rotation')
        if int(rotation) % 180:
            width, height = height, width
        ratio = min(1, max_side / max(width, height))
        out_w, out_h = max(64, round(width * ratio / 2) * 2), max(64, round(height * ratio / 2) * 2)
        select = '+'.join(f'eq(n\\,{n})' for n in indices)
        cmd = [media_executable('ffmpeg'), '-nostdin', '-v', 'error', '-threads', '2', '-i', str(path), '-an', '-vf',
               f'select={select},scale={out_w}:{out_h}:flags=lanczos', '-vsync', '0', '-frames:v', str(actual_count),
               '-y', str(directory / 'frame_%03d.png')]
        run_media_command(cmd, launch_retries)
        frames = []
        for n, index in enumerate(indices):
            png = (directory / f'frame_{n+1:03d}.png').read_bytes()
            frames.append({'id': f'f{n:03d}', 'source_frame_index': index,
                           'source_pts': int(source_frames[index]['best_effort_timestamp']),
                           'time_base': stream['time_base'], 'time_seconds': times[index],
                           'source_time_seconds': float(source_frames[index]['best_effort_timestamp_time']),
                           'requested_time_seconds': selected[n][1],
                           'image_ref': store.put(png, 'image/png').model_dump()})
        manifest = {'version': 'vision2code.video_decode.v1', 'source_ref': source.model_dump(),
                    'duration_seconds': duration, 'time_origin_seconds': original_start,
                    'original_size': original_size, 'display_size': [width, height],
                    'display_rotation_degrees': rotation, 'output_size': [out_w, out_h],
                    'frame_count': actual_count, 'max_side': max_side, 'frames': frames,
                    'decode_request': decode_request, 'sampling_fps': fps,
                    'stream': stream, 'ffprobe_ref': store.put(raw, 'application/json').model_dump(),
                    'ffmpeg_version': run_media_command([media_executable('ffmpeg'), '-version'], launch_retries, text=True).stdout.splitlines()[0],
                    'process_launch_retries': launch_retries,
                    'audio_policy': 'ignored', 'sampling': ('fps_grid_nearest_unique_pts' if fps is not None
                                                           else 'uniform_requested_time_nearest_decoded_pts')}
        atomic(receipt, canonical(manifest))
    width, height = manifest['output_size']
    return (VideoInput(source_ref=source, decode_manifest_ref=store.put_json(manifest), duration_seconds=manifest['duration_seconds']),
            [ImageInput(blob=f['image_ref'], role='target', observation_id=f['id']) for f in manifest['frames']],
            [Observation(id=f['id'], width=width, height=height, time_seconds=f['time_seconds']) for f in manifest['frames']], manifest)


async def render_preview(harness, task, artifact_ref, execution_ref, output):
    """Render a presentation clip at absolute times, independently of scoring."""
    duration = task.video.duration_seconds
    frame_count = min(128, max(2, math.ceil(duration * 12)))
    fps = frame_count / duration
    view = task.observations[0]
    observations = [
        Observation(id=f'preview_{n:04d}', width=view.width, height=view.height,
                    background=view.background, time_seconds=n / fps, readiness=view.readiness)
        for n in range(frame_count)
    ]
    # Bound software WebGL work in each isolated browser process.
    batch_size = 8 if task.task_type == 'threejs' else frame_count
    started = time.monotonic()
    images = []
    preview = {'render_refs': [], 'fps': fps, 'scope': 'post_selection_demo_only',
               'agent_visible': False, 'scored': False, 'status': 'ok'}
    for offset in range(0, frame_count, batch_size):
        ref = await harness.render(task.task_type, artifact_ref, {
            'execution_ref': execution_ref, 'observations': observations[offset:offset + batch_size],
        })
        rendered = harness.store.json(ref, Result)
        preview['render_refs'].append(ref.model_dump())
        if rendered.status != 'ok':
            preview['status'] = rendered.status
            preview['diagnostics'] = [d.model_dump() for d in rendered.diagnostics]
            break
        images.extend(rendered.images)
    if len(preview['render_refs']) == 1:
        preview['render_ref'] = preview['render_refs'][0]
    video = None
    if preview['status'] == 'ok':
        try:
            video = encode_preview(harness.store, images, observations, output, fps)
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            preview['status'] = 'unknown'
            preview['diagnostics'] = [{'code': type(exc).__name__, 'message': str(exc)}]
    preview.update(seconds=time.monotonic() - started, frame_count=len(images))
    return preview, video


def encode_preview(store, frames, observations, output, fps=12):
    """Encode actual immutable rendered PNGs. This does not execute target code."""
    output = Path(output); output.parent.mkdir(parents=True, exist_ok=True)
    folder = output.parent / (output.stem + '_frames'); folder.mkdir(exist_ok=True)
    images = {i.observation_id: i for i in frames}
    if set(images) != {o.id for o in observations}:
        raise ValueError('Preview is missing planned frames')
    for n, o in enumerate(observations):
        (folder / f'{n:04d}.png').write_bytes(store.read(images[o.id].blob))
    subprocess.run([media_executable('ffmpeg'), '-nostdin', '-v', 'error', '-threads', '2', '-framerate', str(fps),
                    '-i', str(folder / '%04d.png'), '-an', '-c:v', 'libx264', '-preset', 'fast',
                    '-crf', '19', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', '-y', str(output)],
                   check=True, capture_output=True, timeout=120)
    return store.put(output.read_bytes(), 'video/mp4')
