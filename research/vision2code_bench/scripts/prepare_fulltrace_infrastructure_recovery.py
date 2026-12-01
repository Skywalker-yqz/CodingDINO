"""Freeze a small recovery campaign from an unchanged full evaluation and qualified renderer."""

import argparse
import json
import shutil
from pathlib import Path

from recover_fulltrace_infrastructure import (
    BLENDER,
    PATCHES,
    digest,
    qualified_sources,
    read,
    write,
)


def prepare(source, target, qualification, nodes=1):
    if nodes < 1 or nodes > 16:
        raise ValueError('Recovery nodes must be between 1 and 16')
    old = read(source / 'plan.json')
    if len(old['models']) != 1:
        raise ValueError('Expected a single selected model')
    proof = read(qualification / 'verified.json')
    if not all(proof.get(key) is True for key in
               ['passed', 'valid_geometry_unchanged', 'valid_render_pixels_unchanged']):
        raise ValueError('Renderer qualification incomplete')
    for name, expected in old['prepared_files'].items():
        if digest(source / name) != expected:
            raise ValueError('Prepared source campaign changed: ' + name)
    for folder in ['source160', 'source256']:
        for name, expected in read(source / folder / 'source_manifest.json')['files'].items():
            if digest(source / folder / 'RL' / name) != expected:
                raise ValueError('Frozen source changed: ' + name)
    target.mkdir(parents=True, exist_ok=False)
    for folder in ['source160', 'source256', 'source_bench', 'configs', 'ops']:
        shutil.copytree(source / folder, target / folder, symlinks=True,
                        ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    shutil.copyfile(source / 'cohort.json', target / 'cohort.json')
    # Clone only prepared inputs. No attempts, submissions, locks or controller state.
    old_run = Path(old['models'][0]['campaign'])
    run = target / old_run.relative_to(source)
    run.mkdir(parents=True)
    for folder in ['configs', 'ops']:
        shutil.copytree(old_run / folder, run / folder)
    for name in ['cohort.json', 'harness.json', 'evaluation_identity.json', 'source_manifest.json']:
        shutil.copyfile(old_run / name, run / name)

    def rebase(value):
        return value.replace(str(source), str(target))

    for folder in [target / 'ops', target / 'configs', run / 'ops', run / 'configs']:
        for path in folder.iterdir():
            if path.is_file():
                path.write_text(rebase(path.read_text()))
    for name in ['harness.json', 'evaluation_identity.json']:
        path = run / name
        path.write_text(rebase(path.read_text()))
    plan = json.loads(rebase(json.dumps(old)))
    selected = Path(plan['models'][0]['source'])
    for folder in ['source160', 'source256']:
        manifest_path = target / folder / 'source_manifest.json'
        manifest = read(manifest_path)
        manifest.update(source=str(target / folder / 'RL'),
                        parent_manifest=str(source / folder / 'source_manifest.json'),
                        parent_manifest_sha256=digest(source / folder / 'source_manifest.json'))
        if target / folder / 'RL' == selected:
            for name in PATCHES:
                before = selected / BLENDER / name
                after = qualification / 'candidate/source' / name
                if digest(before) != proof['sources']['baseline'][name] or digest(after) != proof['sources']['candidate'][name]:
                    raise ValueError('Renderer does not match qualification')
                shutil.copyfile(after, before)
                manifest['files'][BLENDER + name] = digest(before)
            manifest['renderer_recovery_changes'] = sorted(BLENDER + name for name in PATCHES)
        write(manifest_path, manifest)
    (run / 'source').mkdir()
    (run / 'source/RL').symlink_to(selected, target_is_directory=True)
    shutil.copyfile(selected.parent / 'source_manifest.json', run / 'source_manifest.json')
    assert (run / 'source/RL/research/svg_agentic_rl/scripts/agent.sh').is_file()

    replacements = {
        'node.py': [(f'os.environ["SOFY_NUM_NODES"] = "{old["nodes_per_model"]}"',
                     f'os.environ["SOFY_NUM_NODES"] = "{nodes}"'),
                    (f'int(os.environ["SOFY_NUM_NODES"]) == {old["nodes_per_model"]}',
                     f'int(os.environ["SOFY_NUM_NODES"]) == {nodes}')],
        'actor.py': [(f'world_size={old["nodes_per_model"]},', f'world_size={nodes},')],
    }
    for name, edits in replacements.items():
        path = run / 'ops' / name
        text = path.read_text()
        for before, after in edits:
            if text.count(before) != 1:
                raise ValueError('Unexpected frozen placement configuration: ' + before)
            text = text.replace(before, after)
        path.write_text(text)
    identity = read(run / 'evaluation_identity.json')
    identity.update(nodes=nodes, inference_replicas=nodes * 2)
    write(run / 'evaluation_identity.json', identity)
    config = read(run / 'configs/bench_server.json')
    config['expected_nodes'] = nodes
    write(run / 'configs/bench_server.json', config)
    config = read(run / 'configs/bench.json')
    config.update(trajectory_concurrency=nodes * 16, render_concurrency=nodes * 16, inference_replicas=nodes * 2)
    write(run / 'configs/bench.json', config)
    qualification_path = target / 'qualification/renderer_verified.json'
    write(qualification_path, proof)
    shutil.copyfile(Path(__file__).with_name('recover_fulltrace_infrastructure.py'),
                    target / 'ops/recover_fulltrace_infrastructure.py')
    plan.update(nodes_per_model=nodes, state='PREPARED_INFRASTRUCTURE_RECOVERY',
                reuse_previous_results=True, infrastructure_parent_campaign=str(source),
                renderer_recovery_qualification=dict(path=str(qualification_path), sha256=digest(qualification_path)))
    names = set(old['prepared_files']) | {'ops/recover_fulltrace_infrastructure.py',
                                        str(qualification_path.relative_to(target))}
    plan['prepared_files'] = {name: digest(target / name) for name in sorted(names)}
    write(target / 'plan.json', plan)
    if read(run / 'harness.json') != read(old_run / 'harness.json'):
        raise ValueError('Recovery changed harness behavior')
    qualified_sources(source, target)
    if digest(run / 'cohort.json') != plan['cohort_sha256']:
        raise ValueError('Recovery cohort changed')
    write(target / 'preparation_verified.json', dict(passed=True, source=str(source), target=str(target),
        source_qualification=str(qualification / 'verified.json'), nodes=nodes,
        original_attempts_copied=False, harness_unchanged=True, cohort_sha256=plan['cohort_sha256'],
        runtime_changes=sorted(BLENDER + name for name in PATCHES)))
    return plan


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-root', type=Path, required=True)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--qualification', type=Path, required=True)
    parser.add_argument('--nodes', type=int, default=1)
    args = parser.parse_args()
    result = prepare(args.source_root.resolve(), args.root.resolve(), args.qualification.resolve(), args.nodes)
    print(json.dumps(dict(prepared=True, root=result['root'], nodes=result['nodes_per_model'], gpu_tasks_submitted=False)))
