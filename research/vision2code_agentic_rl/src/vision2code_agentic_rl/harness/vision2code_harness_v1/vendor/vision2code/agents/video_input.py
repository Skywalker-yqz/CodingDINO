"""Shared video input/observation adapter for OpenHands and native harnesses."""
import io
import math

from PIL import Image, ImageDraw, ImageFont

from ..core.types import Blob
from ..media import preprocessing


def configure(limits, config, task):
    if task.input_modality == 'video':
        limits['video_preprocessing'] = preprocessing.options(config.get('video_preprocessing'))
        limits['video_preprocessing_implementation'] = preprocessing.implementation_identity()
    return limits


def install(gateway):
    g = gateway
    manifest = preprocessing.prepare(g.task, g.store, g.directory / 'video_input',
                                     g.limits.get('video_preprocessing'))
    if manifest is None:
        return
    images = {f['file']: f['image_ref'] for f in manifest['reference_frames']}
    images['target_timeline.png'] = manifest['timeline_ref']
    assets = g.store.verify_artifact(g.workspace.current).assets
    if set(images) & assets.keys() or 'reference_frames.json' in assets:
        raise ValueError('Video input path conflicts with allowed_assets')
    g.state['images'].update(images)
    g.state.setdefault('input_texts', {})['reference_frames.json'] = manifest['public_manifest_ref']
    g.state.setdefault('logs', {})['reference_frames.json'] = manifest['public_manifest_ref']
    g.state['video_input_ref'] = g.store.put_json(manifest).model_dump()


def manifest(gateway):
    ref = gateway.state.get('video_input_ref')
    return gateway.store.json(Blob.model_validate(ref)) if ref else None


def initial_images(gateway, images):
    prepared = manifest(gateway)
    if prepared and prepared['options']['initial_attachment'] == 'timeline':
        return [Blob.model_validate(prepared['timeline_ref'])]
    return [im.blob for im in images]


def initial_paths(gateway, images):
    prepared = manifest(gateway)
    if prepared and prepared['options']['initial_attachment'] == 'timeline':
        return ['/inputs/target_timeline.png']
    from .bootstrap import image_paths
    wanted = {im.blob.sha256 for im in images}
    return ['/inputs/' + path for path, im in image_paths(gateway.task) if im.blob.sha256 in wanted]


def instructions(gateway):
    if gateway.task.input_modality != 'video':
        return ''
    from ..media.video import agent_video_guidance
    prepared = manifest(gateway)
    text = agent_video_guidance(gateway.task, overview=bool(prepared and prepared['options']['initial_attachment'] == 'timeline'))
    if prepared:
        text += ('\nA timestamped overview is target_timeline.png. reference_frames.json lists '
                 f"{len(prepared['reference_frames'])} denser, read-only video_frames/ PNGs with actual PTS. "
                 'Use read_file to inspect this manifest and view_image(paths/regions) to inspect details. '
                 'Only the overview is initially attached when initial_attachment=timeline. '
                 'Optional render timestamps must be actual times listed in the manifest or declared task observations. '
                 'A partial-time render is a search observation; render the full declared timeline before finish. '
                 'Reference media are inputs for observation, never allowed_assets for generated programs.')
    return text


def input_files(gateway):
    return {p: Blob.model_validate(b) for p, b in gateway.state.get('input_texts', {}).items()}


def render_observations(gateway, args):
    if 'timestamps' not in args:
        return gateway.task.observations
    task = gateway.task
    if task.input_modality != 'video':
        raise ValueError('timestamps is only supported for video inputs')
    times = args['timestamps']
    if (not isinstance(times, list) or not 1 <= len(times) <= 32 or
            any(type(t) not in (float, int) or not math.isfinite(t) for t in times) or
            times != sorted(set(times))):
        raise ValueError('Expected 1-32 distinct, increasing finite timestamps')
    prepared = manifest(gateway)
    references = prepared['reference_frames'] if prepared else []
    output = []
    for t in times:
        declared = next((o for o in task.observations if abs(o.time_seconds - t) < 1e-6), None)
        if declared is not None:
            output.append(declared)
            continue
        reference = next((f for f in references if abs(f['time_seconds'] - t) < 1e-6), None)
        if reference is None:
            raise ValueError('No exact reference timestamp; use reference_frames.json actual PTS')
        output.append(task.observations[0].model_copy(update={
            'id': reference['observation_id'], 'time_seconds': reference['time_seconds']}))
    return output


def render_feedback(gateway, result, visible_frames, observations):
    """Return compact matched pairs; full-resolution frames stay individually visible."""
    g = gateway
    if g.task.input_modality != 'video' or result['status'] != 'ok':
        return {}
    prepared = manifest(g)
    targets = {f['observation_id']: f for f in (prepared or {}).get('reference_frames', [])}
    for n, im in enumerate(g.task.images):
        if im.role == 'target':
            targets[im.observation_id] = {'file': 'target.png' if n == 0 else f'target_{n}.png',
                                         'image_ref': im.blob.model_dump()}
    frames = {im['observation_id']: frame for im, frame in zip(result['images'], visible_frames, strict=True)}
    pairs = []
    for observation in observations:
        target = targets.get(observation.id); frame = frames.get(observation.id)
        if target is not None and frame is not None:
            pairs.append({'observation_id': observation.id, 'time_seconds': observation.time_seconds,
                          'target_path': target['file'], 'render_path': frame['path'],
                          'target_ref': target['image_ref'], 'render_ref': frame['blob']})
    if not pairs:
        return {}
    chosen = [pairs[i] for i in sorted({round(i * (len(pairs) - 1) / min(7, len(pairs) - 1))
                                      for i in range(min(8, len(pairs)))})] if len(pairs) > 1 else pairs
    if g.limits.get('video_detailed_comparison'):
        # One target/render pair per row, up to 512px per image. Scoring pixels,
        # timestamps, chosen pairs and individual full-size frame paths are unchanged.
        cw = min(512, max(o.width for o in observations)) + 8
        ch = min(512, max(o.height for o in observations)) + 30
        columns = 2
    else:
        cw, ch, columns = 256, 220, 4
    sheet = Image.new('RGB', (columns * cw, math.ceil(len(chosen) * 2 / columns) * ch), 'white')
    draw = ImageDraw.Draw(sheet)
    label_font = ImageFont.load_default(size=18 if columns == 2 else 14)
    for n, pair in enumerate(chosen):
        for side, key in enumerate(('target_ref', 'render_ref')):
            panel = n * 2 + side; x, y = panel % columns * cw, panel // columns * ch
            with Image.open(io.BytesIO(g.store.read(Blob.model_validate(pair[key])))) as raw:
                image = raw.convert('RGB'); image.thumbnail((cw - 8, ch - 30))
            sheet.paste(image, (x + (cw - image.width) // 2, y + 2))
            label = 'TARGET' if side == 0 else f"YOUR RENDER r{g.state['revision']}"
            color = (25, 84, 160) if side == 0 else (170, 70, 0)
            draw.rectangle((x, y + ch - 27, x + cw - 1, y + ch - 1), fill=color)
            draw.text((x + 4, y + ch - 24), f"{label}  {pair['time_seconds']:.2f}s", fill='white', font=label_font)
    comparison = g.image_result(sheet, f"video_comparison_r{g.state['revision']}_{g.state['render_count']}.png")
    return {'matched_pairs': pairs, 'rendered_frames': visible_frames, 'visible_images': [comparison],
            'comparison_layout': 'Each adjacent pair: LEFT = target reference (blue label); RIGHT = your current render (orange label). Same scale and timestamp. Edit your right-hand output to match the left-hand target.',
            'comparison_binding': {'artifact_ref': g.workspace.current.model_dump(), 'render_ref': result['result_ref'],
                                   'revision': g.state['revision'], 'timestamps_seconds': [o.time_seconds for o in observations]},
            'scoring_complete': {o.id for o in g.task.observations} == {im['observation_id'] for im in result['images']},
            'comparison_is_overview': True}
