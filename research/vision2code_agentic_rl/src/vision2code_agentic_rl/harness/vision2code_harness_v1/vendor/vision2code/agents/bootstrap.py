"""Verified initial workspaces, shared by generation engines and training replay.

Bootstrap observations are external evidence, never fabricated teacher tool actions.
"""
import json

from ..core.store import digest
from ..core.types import Result, Task


def image_paths(task):
    """Keep legacy target names, distinguish supplied draft renders explicitly."""
    items = []
    for n, image in enumerate(task.images):
        path = 'target.png' if n == 0 else f'target_{n}.png'
        if task.route == 'C' and image.role == 'candidate_render':
            path = f'student_render_{n}.png'
        items.append((path, image))
    return items


def evidence(store, task_ref, runtime=None, profile=None):
    task = store.json(task_ref, Task)
    if task.route != 'C' or task.initial_execution_ref is None:
        return None
    artifact = store.verify_artifact(task.student_draft, task.task_type)
    if artifact.assets != task.allowed_assets:
        raise ValueError('Student draft assets differ from allowed assets')
    ex = store.json(task.initial_execution_ref, Result)
    ren = store.json(task.initial_render_ref, Result)
    if ex.operation != 'execute' or ren.operation != 'render':
        raise ValueError('Invalid bootstrap operation')
    if any(r.artifact_ref != task.student_draft or r.task_type != task.task_type for r in (ex, ren)):
        raise ValueError('Bootstrap belongs to another source version')
    if ren.extensions.get('execution_ref') != task.initial_execution_ref.model_dump() or ex.runtime_identity != ren.runtime_identity:
        raise ValueError('Bootstrap execution/render mismatch')
    if ren.extensions.get('observations') != [o.model_dump() for o in task.observations]:
        raise ValueError('Bootstrap observation conditions changed')
    if runtime is not None and (ex.extensions.get('runtime_profile') != profile or
            ex.runtime_identity != runtime.runtime_identity(runtime.profiles[profile])):
        raise ValueError('Bootstrap runtime changed; explicitly revalidate the draft')
    if ren.status == 'ok':
        expected = {(i.blob.sha256, i.observation_id) for i in ren.images}
        supplied = {(i.blob.sha256, i.observation_id) for i in task.images if i.role == 'candidate_render'}
        if not expected or expected != supplied:
            raise ValueError('Bootstrap pixels differ from supplied draft observations')
    for image in ren.images:
        store.read(image.blob)
    value = dict(schema_version='vision2code.bootstrap.v1', task_ref=task_ref,
                 artifact_ref=task.student_draft, execution_ref=task.initial_execution_ref,
                 render_ref=task.initial_render_ref, student_checkpoint=task.student_checkpoint,
                 student_model=task.student_model, source='actual_student_generation',
                 teacher_action=False, execution_count=1, render_count=1,
                 execution_status=ex.status, render_status=ren.status,
                 observations=[o.model_dump() for o in task.observations])
    return store.put_json(value)


def install(gateway):
    """Idempotently register actual initial evidence and debit the shared render budget."""
    g = gateway
    ref = evidence(g.store, g.task_ref, g.harness, g.profile)
    if ref is None:
        return
    if g.state.get('bootstrap_ref'):
        if g.state['bootstrap_ref'] != ref.model_dump():
            raise ValueError('Initial workspace identity changed')
        return
    if g.state['revision'] or g.state['actions'] or g.workspace.current != g.task.student_draft:
        raise ValueError('Cannot bootstrap an already mutated workspace')
    data = g.store.json(ref)
    g.state['bootstrap_ref'] = ref.model_dump()
    g.state['executions'] += 1
    g.state['render_count'] += 1
    g.state['candidates'].append(dict(artifact_ref=data['artifact_ref'],
        execution_ref=data['execution_ref'], render_ref=data['render_ref'], revision=0,
        origin='student_initial', teacher_observed_at_bootstrap=True))
    if data['execution_status'] == 'ok':
        g.state['last_execute'] = data['execution_ref']
    if data['render_status'] == 'ok':
        g.state['last_render'] = data['render_ref']
        for path, image in image_paths(g.task):
            if image.role == 'candidate_render':
                g.state.setdefault('image_bindings', {})[path] = dict(
                    artifact_ref=data['artifact_ref'], revision=0, render_ref=data['render_ref'],
                    observation_id=image.observation_id, origin='student_initial')
    g.save()


def public_images(task):
    return [im for _, im in image_paths(task) if im.role in ('target', 'extra_view') or
            (task.route == 'C' and im.role == 'candidate_render')]


def debit_generation_budget(task, limits):
    """Student inference is part of, not additional to, the experiment budget."""
    result = dict(limits)
    if task.route != 'C':
        return result
    cost = task.source.get('student_generation_cost', {})
    unknown = cost.get('unknown_usage_attempts', 0)
    reserved = cost.get('reserved_unknown_output_tokens', 0)
    if unknown and (cost.get('reconciled_unknown_usage_attempts', 0) != unknown or
                    len(cost.get('interruption_refs', [])) != unknown or
                    type(reserved) is not int or reserved < unknown):
        raise ValueError('Student usage is unknown; reconcile before starting the editor')
    for key, value in [('max_model_calls', cost.get('http_attempts', 0)),
                       ('max_output_tokens', cost.get('completion_tokens', 0) + reserved)]:
        if type(value) is not int or value < 0:
            raise ValueError('Invalid student generation cost')
        result[key] -= value
        if result[key] <= 0:
            raise ValueError('Student exhausted the shared generation budget')
    return result
