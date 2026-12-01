# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Actor-facing facts and diagnostics, with full render details available on demand."""

import copy
import json


FEEDBACK_PROTOCOL = (
    "Tool feedback is summarized. details_file is an immutable JSON log readable with read_file "
    "(offset/limit lines or start_char/max_chars); it contains full metrics, DOM text/layout, "
    "camera matrices and observation/timing settings. Omitted diagnostic fields mean no reported "
    "issue, not proven visual accuracy. output_complete describes captured-log completeness; "
    "preview_only describes truncation of the displayed output. Never infer submission from a preview. "
    "Absent code_changed/analysis_changed flags mean unchanged; changed_files names source additions, "
    "updates or deletions, and changed_analysis_files names changed helper files. "
    "The latest budget is in the notice before each model call. Successful render lists the newest "
    "candidate; earlier candidate indices remain usable and are included in history snapshots. "
    "Image paths follow attachment order. Matched video pairs give exact times and original-resolution "
    "paths; the attached comparison is an overview. Image comparisons label Target and Current. "
    "Panel source_bbox_xyxy uses original-pixel endpoints; display_rect_xywh locates the panel in "
    "the collage. Their width/height ratios map display coordinates to source coordinates."
)


def details_text(result):
    """Keep pretty-printed evidence readable through the existing line-paged tool."""
    return json.dumps(result, ensure_ascii=False, indent=2) + "\n"


def _drop(value, *keys):
    for key in keys:
        value.pop(key, None)


def _empty_fields(value, keys):
    for key in keys:
        if key in value and value[key] in (None, [], {}, ""):
            del value[key]


def _camera(camera):
    result = copy.deepcopy(camera)
    matrix = result.pop('matrix_world', None)
    if matrix is not None:
        result['position'] = [matrix[i][3] for i in range(3)]
        result['forward'] = [-matrix[i][2] for i in range(3)]
    _drop(result, 'world_to_clip', 'resolution')
    return result


def _panels(panels):
    for panel in panels:
        panel.pop('image_ref', None)
        if 'source_bbox_xyxy' in panel and 'display_rect_xywh' in panel:
            panel.pop('display_to_source_scale', None)
        if panel.get('label') in ('Target', 'Current render', 'Target crop', 'Current crop'):
            panel.pop('label')
        if panel.get('source_bbox_xyxy') == [0, 0, *panel.get('source_size', [])]:
            panel.pop('source_size', None)
        binding = panel.get('render_binding')
        if binding is not None:
            _drop(binding, 'artifact_ref', 'render_ref')
        _empty_fields(panel, ('render_binding',))


def _metric_summary(metrics, observation, diagnostic_limit):
    """Keep actionable anomalies and unknown extensions, never score fidelity."""
    value = copy.deepcopy(metrics)
    _drop(value, 'visible_text_lines', 'layout_geometry', 'main_text', 'renderer',
          'capture_method', 'frame_seconds', 'clock_mode', 'widget_counts',
          'text_chars', 'visible_elements', 'text_elements', 'svg_count', 'good_images',
          'controls', 'background_images', 'embedded_area_fraction', 'text_line_count')
    if 'camera' in value:
        value['camera'] = _camera(value['camera'])
    if value.get('requested_time_seconds') == value.get('invoked_time_seconds'):
        _drop(value, 'requested_time_seconds', 'invoked_time_seconds')
    # Different times must remain explicit, even in an otherwise OK render.
    if value.get('syntax') == 'pass':
        value.pop('syntax')
    if value.get('reopen_verified') is True:
        value.pop('reopen_verified')
    if 'pixel_stddev' in value:
        if value['pixel_stddev'] == 0:
            value['uniform_image'] = True
        value.pop('pixel_stddev')
    for key in ('broken_images', 'broken_area_fraction', 'clipped_text', 'occluded_text',
                'tiny_text', 'internal_scroll_containers', 'page_overflow', 'text_line_scan_truncated'):
        if value.get(key) in (0, False):
            value.pop(key, None)
    if value.get('width') == observation.get('width'):
        value.pop('width', None)
    if (isinstance(value.get('body_height'), (float, int))
            and value['body_height'] <= observation.get('height', 0)):
        value.pop('body_height')
    if value.get('main_display') not in (None, 'none'):
        value.pop('main_display')
    if value.get('canvas') and all(v == 'nonblank' for v in value['canvas']):
        value.pop('canvas')
    collisions = value.get('text_line_collisions')
    if collisions and len(collisions) > diagnostic_limit:
        value['text_line_collisions'] = collisions[:diagnostic_limit]
        value['text_line_collisions_total'] = len(collisions)
    _empty_fields(value, ('behavior', 'blocked_resources', 'page_errors', 'webgl',
                          'canvas', 'text_line_collisions'))
    return value


def project_tool_feedback(name, result, *, details_file, diagnostic_limit):
    """Optimize reviewed level 1–4 fields, retaining errors and all core handles.

    Full render/execute details must be registered before calling this function.
    Unknown fields pass through. The original result and image attachments are
    not modified. Budgets are supplied by ModelClient's latest request notice.
    """
    if name in ('render', 'execute') and not details_file:
        raise ValueError('Render/execute feedback requires a readable details_file')
    value = copy.deepcopy(result)
    ok = value.get('status') == 'ok'
    _drop(value, 'artifact_ref', 'result_ref', 'render_ref', 'params_hash',
          'runtime_identity', 'schema_version', 'training_ready', 'seconds',
          'operation', 'task_type', 'budget_remaining')
    if value.get('output_file'):
        value.pop('output_ref', None)
    if (value.get('changed_analysis_files')
            or value.get('workspace_changed') and not value.get('code_changed')):
        value['analysis_changed'] = True
    value.pop('workspace_changed', None)
    if value.get('code_changed') is False:
        value.pop('code_changed')
    _empty_fields(value, ('diagnostics', 'diagnostic', 'readonly_assets', 'artifacts'))
    for diagnostic in value.get('diagnostics', []):
        _empty_fields(diagnostic, ('evidence',))

    progress = value.get('episode_progress', {})
    _drop(progress, 'calls_remaining', 'model_calls_remaining', 'output_tokens_remaining',
          'seconds_remaining', 'current_revision', 'renders_remaining', 'executions_remaining',
          'current_starter_source')
    if progress.get('repeated_identical_calls', 0) < 2:
        progress.pop('repeated_identical_calls', None)
    if progress.get('next_step') == 'Make concrete visual corrections, then render and finish. Leave time for final verification.':
        progress.pop('next_step')
    elif progress.get('next_step', '').startswith('Budget is nearly exhausted.'):
        progress.pop('next_step')  # The next ModelClient notice supplies the current warning.
    elif progress.get('next_step', '').startswith('Write the complete first draft now.'):
        progress['next_step'] = 'Write a complete first draft; the entrypoint exists, so update or overwrite it.'
    elif progress.get('next_step', '').startswith('Do not repeat unchanged analysis.'):
        progress['next_step'] = 'Stop repeating read-only work; improve source, render and explicitly finish.'
    _empty_fields(value, ('episode_progress',))

    if name in ('apply_patch', 'shell_command') and 'changed_files' in value:
        value.pop('files', None)
    if name == 'shell_command':
        _drop(value, 'preview_chars', 'output_chars', 'output_lines')
        if ok and value.get('output_complete') is True and value.get('preview_only') is False:
            value.pop('output_file', None)
    if name == 'read_file':
        value.pop('requested_line_range', None)
    if name == 'grep_files':
        value['truncated'] = bool(value.pop('refine_search', False))
        if not value['truncated']:
            value.pop('total_matches', None)
    if name in ('read_file', 'list_dir', 'grep_files', 'view_image') and ok:
        value.pop('revision', None)
    if name == 'finish' and ok:
        value['submitted'] = True
        value.pop('episode_progress', None)

    # Use one video frame index, and bind image-task attachments to observations.
    original_images = result.get('images', [])
    for image in value.get('visible_images', []):
        ids = {i['observation_id'] for i in original_images if i.get('blob') == image.get('blob')}
        if len(ids) == 1:
            image['observation_id'] = ids.pop()
        image.pop('blob', None)
    for key in ('images', 'rendered_frames'):
        for image in value.get(key, []):
            image.pop('blob', None)
    for pair in value.get('matched_pairs', []):
        _drop(pair, 'target_ref', 'render_ref')
    represented = {i.get('observation_id') for i in value.get('matched_pairs', [])}
    represented.update(i.get('observation_id') for i in value.get('visible_images', []))
    if original_images and {i['observation_id'] for i in original_images} <= represented:
        value.pop('images', None)
    if value.get('matched_pairs'):
        paths = {p['render_path'] for p in value['matched_pairs']}
        if all(f['path'] in paths for f in value.get('rendered_frames', [])):
            value.pop('rendered_frames', None)
        binding = value.get('comparison_binding', {})
        if (binding.get('revision') == value.get('revision')
                and binding.get('timestamps_seconds') == [p['time_seconds'] for p in value['matched_pairs']]):
            value.pop('comparison_binding', None)
    if value.get('scoring_complete') == value.get('complete_observations'):
        value.pop('scoring_complete', None)
    if value.get('comparison_is_overview') is True:
        value.pop('comparison_is_overview')  # Defined once in FEEDBACK_PROTOCOL.
    for candidate in value.get('candidates', []):
        candidate.pop('artifact_ref', None)
    if name == 'render' and ok and value.get('candidates'):
        value['candidates'] = [value['candidates'][-1]]
    if 'comparison_binding' in value:
        _drop(value['comparison_binding'], 'artifact_ref', 'render_ref')
    _panels(value.get('panels', []))
    comparison = value.get('visual_comparison', {})
    _panels(comparison.get('panels', []))
    comparison.pop('instruction', None)
    _drop(value, 'coordinate_system', 'current_comparison')

    extensions = value.get('extensions', {})
    _drop(extensions, 'execution_ref', 'runtime_metrics', 'runtime_profile')
    if ok:
        extensions.pop('isolation', None)
    if extensions.get('isolation_probe') == 'passed':
        extensions.pop('isolation_probe')
    if details_file:
        value['details_file'] = details_file
        # The full blobs/logs are readable through details_file even on failure.
        value.pop('artifacts', None)
        observations = {o['id']: o for o in extensions.pop('observations', [])}
        sizes = {tuple(o[k] for k in ('width', 'height')) for o in observations.values()}
        if len(sizes) == 1:
            value['render_size'] = list(sizes.pop())
        elif sizes:
            value['render_sizes'] = {k: [o['width'], o['height']] for k, o in observations.items()}
        metrics = extensions.pop('metrics', {})
        summaries = {k: _metric_summary(v, observations.get(k, {}), diagnostic_limit)
                     for k, v in metrics.items()}
        summaries = {k: v for k, v in summaries.items() if v}
        if summaries:
            value['render_diagnostics'] = summaries
        temporal = extensions.pop('temporal', {})
        _drop(temporal, 'profile', 'seed', 'pixel_determinism', 'frame_initialization',
              'frame_count', 'timestamps_seconds')
        if temporal.get('complete') is True:
            temporal.pop('complete')
        if temporal.get('hidden_time_advance_ms') == 0:
            temporal.pop('hidden_time_advance_ms')
        if temporal:
            value['temporal_diagnostics'] = temporal
        _drop(extensions, 'source_files', 'supported_assets', 'scope')
        _empty_fields(extensions, ('asset_files',))
    execution = value.get('execution_feedback', {})
    if execution.get('status') == value.get('status'):
        execution.pop('status')
    _empty_fields(execution, ('diagnostics', 'validation_errors'))
    if execution.get('diagnostics') == value.get('diagnostics'):
        execution.pop('diagnostics', None)
    if details_file and 'camera' in execution:
        execution['camera'] = _camera(execution['camera'])
    _empty_fields(value, ('extensions', 'execution_feedback', 'visual_comparison',
                          'images', 'visible_images', 'rendered_frames', 'candidates'))
    return value
