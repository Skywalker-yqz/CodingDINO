"""Normalize released evaluation cohorts; keep actor inputs separate from private GT."""
import argparse
import hashlib
import io
import json
import random
import re
from pathlib import Path

import pyarrow.parquet as pq
from PIL import Image

ROOT = Path(__file__).resolve().parent
DATA = (ROOT / 'data').resolve()
SEED = 20261110
PATHS = {
    '3dcodebench': 'vision2code/img_to_3d/3dcodebench',
    '3dharnessbench': 'vision2code/img_to_3d/3dharnessbench',
    'animation2code': 'video2code/animation2code',
    'animation2web': 'video2code/animation2web',
    '4dcodebench': 'video2code/4dcodebench',
    'code2video_compass_v2v': 'video2code/code2video_compass_v2v',
    'cc_hard': 'vision2code/img_to_web/cc_hard',
    'vfig': 'vision2code/img_to_svg/vfig',
    'drawai_bench': 'vision2code/img_to_svg/drawai_bench',
}


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(4 * 1024**2), b''):
            h.update(b)
    return h.hexdigest()


def link(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_symlink():
        if target.resolve() != source.resolve():
            raise ValueError(f'Conflicting link: {target}')
    elif not target.exists():
        target.symlink_to(source.resolve(), target_is_directory=source.is_dir())


def item(root, ident, modality, output, inputs, refs, **metadata):
    assert '/' not in ident and ident not in ('.', '..')
    sample = root / 'full/samples' / ident
    for role, files in [('input', inputs), ('private', refs)]:
        for name, path in files.items():
            link(path, sample / role / name)
    row = dict(id=ident, modality=modality, output=output,
               inputs={n: str(p.relative_to(DATA)) for n,p in inputs.items()},
               private_references={n: str(p.relative_to(DATA)) for n,p in refs.items()},
               metadata=metadata)
    row['missing_inputs'] = [n for n,p in inputs.items() if not p.is_file()]
    row['missing_references'] = [n for n,p in refs.items() if not p.exists()]
    row['input_ready'] = not row['missing_inputs']
    row['reference_ready'] = not row['missing_references']
    dump(sample / 'sample.json', row)
    return row


def image_file(value, dest):
    if not dest.exists():
        blob = value['bytes'] if isinstance(value, dict) else value
        with Image.open(io.BytesIO(blob)) as im:
            im.convert('RGB').save(dest)


def svg_reference(directory, source):
    receipt_path=directory/'render_receipt.json'
    if (directory/'target.png').exists():
        return json.loads(receipt_path.read_text()) if receipt_path.exists() else {'renderer':'cairosvg_native_dimensions_white'}
    from cairosvg.surface import PNGSurface
    errors=[]
    def deny_external(url, resource_type):
        raise ValueError('External resources are not allowed in reference SVG rendering')
    rendered=False
    for text,renderer in [(source,'cairosvg_native_dimensions_white'),
                          (re.sub(r'<!--.*?-->','',source,flags=re.S),'cairosvg_native_dimensions_white_comments_removed')]:
        try:
            PNGSurface.convert(bytestring=text.encode(),write_to=str(directory/'target.png'),background_color='white',url_fetcher=deny_external)
            rendered=True
            if text!=source:(directory/'render_input.svg').write_text(text)
            break
        except Exception as exc:errors.append(str(exc))
    if not rendered:
        import resvg_py
        # Local standalone strings; original reference source is never rewritten.
        (directory/'target.png').write_bytes(resvg_py.svg_to_bytes(svg_string=source,background='white'))
        renderer='resvg_native_dimensions_white'
    receipt={'renderer':renderer,'original_unchanged':True,'original_sha256':hashlib.sha256(source.encode()).hexdigest(),
             'comments_removed_for_derived_input':renderer.endswith('comments_removed'),
             'preceding_errors':errors,'target_sha256':sha(directory/'target.png')}
    dump(receipt_path,receipt)
    return receipt


def records(name):
    root = DATA / PATHS[name]
    raw = root / 'raw'
    rows = []
    if name in ('animation2code', 'animation2web'):
        if name == 'animation2web':
            link(DATA/PATHS['animation2code']/'raw', raw)
        meta = json.loads((ROOT/'receipts/anim2code__dataset.json').read_text())
        ids = sorted({f['rfilename'].split('/')[2] for f in meta['siblings'] if f['rfilename'].startswith('data/test/')})
        for ident in ids:
            p = raw / 'data/test' / ident
            rows.append(item(root,ident,'video','html_css_js',{'target.mp4':p/'animation.mp4'}, {'reference.html':p/'full.html','metadata.json':p/'metadata.json'},official_split='test',representation='web_animation_2d_or_3d'))
    elif name == '3dharnessbench':
        meta=json.loads((ROOT/'receipts/lingada__3DHarnessBench.json').read_text())
        ids=sorted({f['rfilename'].split('/')[1] for f in meta['siblings'] if f['rfilename'].startswith('benchmark/') and len(f['rfilename'].split('/'))>=3})
        for ident in ids:
            p=raw/'benchmark'/ident
            inputs={'target.png':p/'color_renders/Image_005.png'}
            refs={f'color_{i}.png':p/f'color_renders/Image_{i}.png' for i in ['005','015','025','035']}
            refs.update({f'grey_{i}.png':p/f'grey_renders/Image_{i}.png' for i in ['005','015','025','035']})
            refs.update({'reference.py':p/f'{ident}.py','reference.glb':p/f'{ident}.glb','reference_grey.glb':p/f'{ident}_grey.glb'})
            rows.append(item(root,ident,'image','blender_python',inputs,refs,protocol='single_view_color_005',available_protocols=['single_view','multi_view','active_visual','full_3d_interaction']))
    elif name == '3dcodebench':
        meta=json.loads((ROOT/'receipts/YipengGao__3DCode.json').read_text())
        ids=sorted({f['rfilename'].split('/')[1] for f in meta['siblings'] if f['rfilename'].startswith('3DCodeBench/')})
        for ident in ids:
            p=raw/'3DCodeBench'/ident
            views=raw/'3DCodeBench_ModelLogs/inputs'/ident
            # Released model-log inputs preserve the official input pixels.
            pngs={x.name:x for x in views.rglob('*.png')}
            inputs={'target.png':pngs.get('Image_005.png',views/'images/Image_005.png')}
            refs={'reference.py':p/f'{ident}.py','prompt_description.txt':p/'prompt_description.txt','prompt_instruction.txt':p/'prompt_instruction.txt'}
            refs.update(pngs)
            rows.append(item(root,ident,'image','blender_python',inputs,refs,protocol='single_view_005',image_source='official_model_logs_inputs'))
    elif name == '4dcodebench':
        meta=json.loads((ROOT/'receipts/4DCodeBench__Dataset-Synthetic.json').read_text())
        for f in meta['siblings']:
            if not f['rfilename'].startswith('videos/'):
                continue
            case=Path(f['rfilename']).stem
            rows.append(item(root,'synthetic__'+case,'video','dynamic_3d_world',{'target.mp4':raw/'synthetic/videos'/f'{case}.mp4'}, {'world.h5':raw/'synthetic/worlds'/f'{case}.h5'},domain='synthetic',source_id=case,world_format='official_packed_hdf5'))
        for line in (raw/'real/metadata.jsonl').read_text().splitlines():
            m=json.loads(line);case=m['case']
            rows.append(item(root,'real__'+case,'video','dynamic_3d_world',{'target.mp4':raw/'real/videos'/f'{case}.mp4'}, {'dynamic_mask.npz':raw/'real/annotations'/case/'dynamic_mask.npz'},domain='real',source_id=case,source_metadata=m))
    elif name == 'cc_hard':
        for i,r in enumerate(pq.read_table(raw/'CC-HARD.parquet').to_pylist()):
            ident=f'cc_hard_{i:04d}';p=root/'materialized'/ident;p.mkdir(parents=True,exist_ok=True)
            image_file(r['image'],p/'target.png');(p/'reference.html').write_text(r['text'])
            with Image.open(p/'target.png') as im: size=list(im.size)
            rows.append(item(root,ident,'image','html_css_js',{'target.png':p/'target.png'},{'reference.html':p/'reference.html'},official_split='train',use='evaluation_only',row_index=i,viewport=size))
    elif name == 'drawai_bench':
        manifest = json.loads((raw/'manifest.json').read_text())
        assert manifest['case_count'] == len(manifest['cases']) == 80
        for case in manifest['cases']:
            image, annotation = raw/case['image'], raw/case['annotation']
            assert sha(image) == case['image_sha256']
            assert sha(annotation) == case['annotation_sha256']
            with Image.open(image) as im:
                im.load()
                assert im.size == (case['width'], case['height'])
            rows.append(item(root,case['bench_id'],'image','svg',{'target.png':image},
                {'annotation.json':annotation}, official_split='test',
                dataset_version=manifest['version'], domain=case['domain'],
                source_type=case['source_type'], viewport=[case['width'],case['height']],
                annotation_canvas=[case['canvas_width'],case['canvas_height']],
                gt_annotations_actor_visible=False))
    elif name == 'vfig':
        for config in ['VFIG-Bench','VFIG-Bench-OOD']:
            files=sorted((raw/config).glob('*.parquet'))
            if not files: raise FileNotFoundError(config)
            for i,r in enumerate(pq.read_table(files).to_pylist()):
                ident=('id' if config=='VFIG-Bench' else 'ood')+f'_{i:04d}'
                p=root/'materialized'/ident;p.mkdir(parents=True,exist_ok=True)
                refs={};error=None;derivation='official_image'
                if 'svg' in r:
                    (p/'reference.svg').write_text(r['svg']);refs['reference.svg']=p/'reference.svg'
                    try:derivation=svg_reference(p,r['svg'])['renderer']
                    except Exception as exc:error=str(exc);derivation='render_failed'
                else:
                    image_file(r['image'],p/'target.png')
                rows.append(item(root,ident,'image','svg',{'target.png':p/'target.png'},refs,official_config=config,official_split='test',source_filename=r['filename'],target_derivation=derivation,render_error=error))
    elif name == 'code2video_compass_v2v':
        for line in (raw/'preview/v2v/records.jsonl').read_text().splitlines():
            r=json.loads(line);ident=r['task_id'];p=root/'materialized'/ident;p.mkdir(parents=True,exist_ok=True)
            (p/'prompt.txt').write_text(r['prompt']);dump(p/'official_record.json',r)
            rows.append(item(root,ident,'video','remotion_html_svg_canvas_threejs',{'target.mp4':p/'target.mp4','prompt.txt':p/'prompt.txt'}, {'official_record.json':p/'official_record.json'},release='preview',reference_url=r['reference_url'],interval=[r.get('keyclip_start_s'),r.get('keyclip_end_s')],reference_clip_summary=r.get('reference_clip_summary'),categories=r['video_categories']))
    return rows


def prepare(name):
    root=DATA/PATHS[name]
    rows=sorted(records(name),key=lambda r:r['id'])
    if len({r['id'] for r in rows})!=len(rows):raise ValueError('duplicate ids')
    subset=sorted(random.Random(SEED).sample(rows,min(32,len(rows))),key=lambda r:r['id'])
    for group,rs in [('full',rows),('subset32',subset)]:
        out=root/group;out.mkdir(parents=True,exist_ok=True)
        (out/'manifest.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rs))
        dump(out/'ids.json',[r['id'] for r in rs])
        if group=='subset32':
            for r in rs:link(root/'full/samples'/r['id'],out/'samples'/r['id'])
    summary=dict(benchmark=name,count=len(rows),subset_count=len(subset),seed=SEED,
                 selection='uniform sample from all sorted official IDs, independent of download success',
                 input_ready=sum(r['input_ready'] for r in rows),reference_ready=sum(r['reference_ready'] for r in rows),
                 missing_inputs=[r['id'] for r in rows if not r['input_ready']],
                 missing_references=[r['id'] for r in rows if not r['reference_ready']],
                 full_manifest_sha256=sha(root/'full/manifest.jsonl'),subset_ids_sha256=sha(root/'subset32/ids.json'),
                 full_scope='public_preview_only_60_of_693' if name=='code2video_compass_v2v' else 'released_evaluation_cohort',
                 subset_of_full=True)
    dump(root/'summary.json',summary)
    if name == 'animation2web':
        summary.update(source_benchmark='animation2code', independent_dataset=False,
                       task='animation_video_to_html_css_js',
                       evaluation_adapter_status='not_implemented')
        dump(root/'summary.json',summary)
    print(json.dumps(summary),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('names',nargs='+',choices=list(PATHS));a=p.parse_args()
    for name in a.names:prepare(name)
