"""Compact, version-bound observations. Raw evidence is never discarded."""
import base64,io,json,math
from PIL import Image,ImageChops,ImageDraw,ImageFont,ImageStat
from ..core.types import Blob,Result,safe_relative


def workspace_path(path):
    """Accept known private jail aliases; never resolve arbitrary host paths."""
    if path in ('/tmp/work','/work','/inputs'):return '.'
    for prefix in ('/tmp/work/','/work/','/inputs/'):
        if path.startswith(prefix):return path[len(prefix):]
    return path.removeprefix('./')


def load_image(g,path):
    path=workspace_path(path);safe_relative(path)
    assets=g.store.verify_artifact(g.workspace.current).assets
    if path in g.state['images']:blob=Blob.model_validate(g.state['images'][path])
    elif path in g.state['analysis']:blob=g.store.put(base64.b64decode(g.state['analysis'][path],validate=True))
    elif path in assets:blob=assets[path]
    else:raise ValueError('Image not in workspace: '+path)
    with Image.open(io.BytesIO(g.store.read(blob))) as im:
        if im.width*im.height>16777216:raise ValueError('Image pixel limit')
        if im.mode in ('RGBA','LA') or 'transparency' in im.info:
            rgba=im.convert('RGBA');rgb=Image.new('RGB',im.size,'white');rgb.paste(rgba,mask=rgba.getchannel('A'))
        else:rgb=im.convert('RGB')
    binding=g.state.get('image_bindings',{}).get(path)
    role='target' if path.startswith('target') and path in g.state['images'] else 'render' if binding else 'analysis_or_asset'
    return rgb,{'path':path,'image_ref':blob.model_dump(),'source_size':list(rgb.size),'role':role,'render_binding':binding}


def view(g,args):
    regions=args.get('regions')
    if regions and any(args.get(k) for k in ('paths','bbox')):raise ValueError('Use regions OR legacy paths/bbox; path may provide a common source')
    panels=[dict(p,path=p.get('path') or args.get('path')) for p in regions] if regions else [
        {'path':p,'bbox':args.get('bbox')} for p in args.get('paths',([args['path']] if args.get('path') else []))]
    if any(not p.get('path') for p in panels):raise ValueError('Each region needs a path or a common top-level path')
    difference = None
    if args.get('include_diff') and not args.get('compare_current'):
        raise ValueError('include_diff requires compare_current')
    if args.get('compare_current'):
        ref=g.state.get('last_render')
        if not ref:raise ValueError('Current code has no render; render before comparing')
        ren=g.store.json(Blob.model_validate(ref),Result)
        if ren.status!='ok' or ren.artifact_ref!=g.workspace.current:raise ValueError('Stale render: comparison refused')
        if g.task.input_modality == 'video' and not args.get('observation_id'):
            raise ValueError('Video comparison requires observation_id; available: '+', '.join(i.observation_id for i in g.task.images if i.role=='target'))
        target=next((i for i in g.task.images if i.role=='target' and (not args.get('observation_id') or i.observation_id==args['observation_id'])),None)
        if target is None:raise ValueError('Unknown target observation_id')
        image=next(i for i in ren.images if i.observation_id==target.observation_id)
        path=next((p for p,b in g.state['images'].items() if b==image.blob.model_dump() and g.state.get('image_bindings',{}).get(p,{}).get('render_ref')==ref),None)
        if not path:raise ValueError('Current render image is not registered')
        target_index=g.task.images.index(target);target_path='target.png' if target_index==0 else f'target_{target_index}.png'
        pairs=[{'path':target_path,'label':'Target'}, {'path':path,'label':'Current render'}]
        for box in args.get('compare_bboxes',[]):
            pairs.extend([{'path':target_path,'bbox':box,'label':'Target crop'},{'path':path,'bbox':box,'label':'Current crop'}])
        panels=pairs+panels
        if args.get('include_diff'):
            target_image, _ = load_image(g, target_path)
            rendered_image, _ = load_image(g, path)
            if target_image.size != rendered_image.size:
                difference = {'status': 'unavailable', 'reason': 'Pixel comparison requires equal original sizes'}
            else:
                diff_image = ImageChops.difference(target_image, rendered_image)
                difference = {'status': 'ok', 'regions': [], 'metrics': difference_stats(diff_image)}
                for box in args.get('compare_bboxes', []):
                    checked_box(diff_image, box)
                    difference['regions'].append({'bbox': box, **difference_stats(diff_image.crop(box))})
    if not 1<=len(panels)<=8:raise ValueError('Expected 1-8 panels')
    max_size=args.get('max_size',1536)
    if type(max_size)!=int or not 128<=max_size<=2048:raise ValueError('max_size must be 128..2048')
    if not regions and not args.get('compare_current') and len(panels)==1 and not panels[0].get('bbox'):
        # A plain single-image view keeps native pixels, avoiding information-free upsampling.
        im,meta=load_image(g,panels[0]['path']);w,h=im.size;im.thumbnail((max_size,max_size),Image.Resampling.LANCZOS)
        meta.update(source_bbox_xyxy=[0,0,w,h],display_rect_xywh=[0,0,*im.size],display_to_source_scale=[w/im.width,h/im.height])
        if max(im.size) > 200 * min(im.size):
            # Qwen rejects extreme aspect ratios. Keep every displayed pixel
            # and its original top-left coordinates; only add white canvas.
            size = (max(im.width, math.ceil(im.height / 200)),
                    max(im.height, math.ceil(im.width / 200)))
            canvas = Image.new('RGB', size, 'white')
            canvas.paste(im, (0, 0))
            im = canvas
            meta['display_canvas_size'] = list(size)
        output=g.image_result(im,f'observation_{g.state["actions"]}.png')
        return {'status':'ok','workspace_changed':False,'artifact_ref':g.workspace.current.model_dump(),'revision':g.state['revision'],
                'visible_images':[output],'panels':[meta],'current_comparison':False,'coordinate_system':'source_bbox uses original pixels; plain full-image views are not enlarged'}
    has_diff = difference is not None and difference['status'] == 'ok'
    panel_count = len(panels) + int(has_diff)
    ncols=min(args.get('columns',2),panel_count)
    if type(ncols)!=int or not 1<=ncols<=4:raise ValueError('columns must be 1..4')
    nrows=math.ceil(panel_count/ncols);cw=max_size//ncols;ch=max_size//nrows;header=46
    if ch<=header:raise ValueError('Panel too small')
    sheet=Image.new('RGB',(cw*ncols,ch*nrows),'#eeeeee');draw=ImageDraw.Draw(sheet)
    font=ImageFont.load_default(size=12);metadata=[];used_bottom=0
    for index,p in enumerate(panels):
        im,meta=load_image(g,p['path']);box=p.get('bbox') or [0,0,im.width,im.height]
        checked_box(im, box)
        x0,y0,x1,y1=box
        crop=im.crop(box);scale=min((cw-8)/crop.width,(ch-header-8)/crop.height)
        crop=crop.resize((max(1,round(crop.width*scale)),max(1,round(crop.height*scale))),Image.Resampling.LANCZOS)
        x=index%ncols*cw+4;y=index//ncols*ch+header
        sheet.paste(crop,(x,y));label=str(p.get('label') or meta['path'])[:60]
        draw.text((x,y-header+3),f'{index+1}: {label}',fill='black',font=font)
        binding=meta.get('render_binding') or {};version=(' rev='+str(binding['revision'])+' code='+binding['artifact_ref']['sha256'][:8]) if binding.get('artifact_ref') else ''
        draw.text((x,y-header+20),f'xyxy={box}'+version,fill='black',font=font)
        meta.update(label=label,source_bbox_xyxy=box,display_rect_xywh=[x,y,*crop.size],
                    display_to_source_scale=[(x1-x0)/crop.width,(y1-y0)/crop.height])
        metadata.append(meta)
        used_bottom=max(used_bottom,y+crop.height+4)
    if has_diff:
        diff_image.thumbnail((cw-8,ch-header-8),Image.Resampling.LANCZOS)
        x=len(panels)%ncols*cw+4
        y=len(panels)//ncols*ch+header
        sheet.paste(diff_image,(x,y))
        draw.text((x,y-header+3),'Absolute RGB difference',fill='black',font=font)
        draw.text((x,y-header+20),'Black means identical pixels',fill='black',font=font)
        used_bottom=max(used_bottom,y+diff_image.height+4)
    # Remove only canvas below all panels. Source pixels, labels and coordinate
    # mappings are unchanged; wide diagrams should not pay for a square of gray.
    sheet=sheet.crop((0,0,sheet.width,min(sheet.height,used_bottom)))
    output=g.image_result(sheet,f'observation_{g.state["actions"]}.png')
    return {'status':'ok','workspace_changed':False,'artifact_ref':g.workspace.current.model_dump(),'revision':g.state['revision'],
            'visible_images':[output],'panels':metadata,'coordinate_system':'bbox is in original source pixels; panel display_rect and inverse scales map collage coordinates',
            'current_comparison':bool(args.get('compare_current')),
            **({'difference':difference} if difference is not None else {})}


def checked_box(image, box):
    if len(box)!=4 or any(type(v)!=int for v in box):
        raise ValueError('bbox must contain four integer original-pixel coordinates')
    x0,y0,x1,y1=box
    if not 0<=x0<x1<=image.width or not 0<=y0<y1<=image.height:
        raise ValueError('Crop outside source dimensions')


def difference_stats(image):
    stats = ImageStat.Stat(image)
    return {'mae': sum(stats.mean)/3, 'rmse': math.sqrt(sum(v*v for v in stats.rms)/3)}


def log_preview(text,limit=1200):
    """Keep complete output in the store; preview head+tail without synthesized claims."""
    if len(text)<=limit:return text
    head=limit//3;tail=limivendor
    return text[:head]+'\n[... full output available via read_file ...]\n'+text[-tail:]


def save_log(g,result,preview_chars=None):
    if preview_chars is not None and (type(preview_chars)!=int or not 256<=preview_chars<=8192):raise ValueError('output_chars must be 256..8192')
    limit=preview_chars if preview_chars is not None else g.limits.get('shell_preview_chars',1200)
    text=result.get('output','');ref=g.store.put(text.encode(),'text/plain')
    path=f'_logs/shell_{g.state["actions"]}_{ref.sha256[:12]}.txt'
    g.state.setdefault('logs',{})[path]=ref.model_dump()
    return {'output':log_preview(text,limit),
            'output_ref':ref.model_dump(),'output_file':path,'output_chars':len(text),'output_lines':len(text.splitlines()),
            'output_complete':result.get('output_complete',True),'preview_only':len(text)>limit,'preview_chars':limit,
            'diagnostic':result.get('diagnostic')}
