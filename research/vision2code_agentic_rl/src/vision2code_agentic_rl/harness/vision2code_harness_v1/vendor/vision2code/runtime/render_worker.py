"""Trusted worker. Untrusted programs run only after the outer jail is established."""
import asyncio
import base64
import io
import json
import mimetypes
import os
import sys
from urllib.parse import unquote, urlsplit


def source_files(payload):
    return {p: base64.b64decode(v, validate=True) for p, v in payload['files'].items()}


def svg(payload):
    from defusedxml import ElementTree as ET
    from cairosvg.surface import PNGSurface
    files = source_files(payload)
    text = files[payload['entrypoint']]
    root = ET.fromstring(text, forbid_dtd=True, forbid_entities=True, forbid_external=True)
    if root.tag.split('}')[-1].lower() != 'svg':
        return {'status': 'failed', 'reason': 'not_svg'}
    for el in root.iter():
        tag = el.tag.split('}')[-1].lower()
        if tag in ('script', 'foreignobject', 'animate', 'animatetransform', 'animatemotion', 'set'):
            return {'status': 'unknown', 'reason': 'unsupported_static_svg_feature', 'tag': tag}
        if any(k.split('}')[-1].lower().startswith('on') for k in el.attrib):
            return {'status': 'failed', 'reason': 'active_svg_event_handler'}
    def fetch(url, resource_type):
        parts = urlsplit(url)
        path = unquote(parts.path).lstrip('/')
        if parts.scheme not in ('', 'https') or (parts.netloc and parts.netloc != 'artifact.invalid') or path not in files:
            raise ValueError('undeclared_svg_resource')
        return files[path]
    result = []
    for o in payload['observations']:
        png = PNGSurface.convert(bytestring=text, url='https://artifact.invalid/'+payload['entrypoint'],
                                 write_to=None, output_width=o['width'], output_height=o['height'],
                                 background_color=o['background'], unsafe=False, url_fetcher=fetch)
        result.append({'observation_id': o['id'], 'png': base64.b64encode(png).decode(), 'metrics': {'syntax': 'pass'}})
    return {'status': 'ok', 'observations': result}



async def svg_browser(payload):
    """Static SVG as an isolated image, using the same browser as references."""
    from defusedxml import ElementTree as ET
    from playwright.async_api import async_playwright
    from html import escape
    files=source_files(payload)
    root=ET.fromstring(files[payload['entrypoint']],forbid_dtd=True,forbid_entities=True,forbid_external=True)
    if root.tag.split('}')[-1].lower()!='svg':return {'status':'failed','reason':'not_svg'}
    for el in root.iter():
        if el.tag.split('}')[-1].lower() in ('script','foreignobject','animate','animatetransform','animatemotion','set'):
            return {'status':'failed','reason':'unsupported_static_svg_feature'}
        if any(k.split('}')[-1].lower().startswith('on') for k in el.attrib):
            return {'status':'failed','reason':'active_svg_event_handler'}
    results=[]
    async with async_playwright() as pw:
        browser=await pw.chromium.launch(headless=True,args=['--no-sandbox','--no-zygote','--in-process-gpu','--disable-dev-shm-usage','--disable-background-networking','--use-angle=swiftshader','--enable-unsafe-swiftshader'])
        for o in payload['observations']:
            ctx=await browser.new_context(viewport={'width':o['width'],'height':o['height']},device_scale_factor=1,locale='en-US',service_workers='block')
            async def route(req):
                u=urlsplit(req.request.url);name=unquote(u.path).lstrip('/')
                if u.scheme=='https' and u.netloc=='artifact.invalid' and name in files:
                    await req.fulfill(status=200,content_type=mimetypes.guess_type(name)[0] or 'application/octet-stream',body=files[name])
                else:await req.abort()
            await ctx.route('**/*',route)
            page=await ctx.new_page()
            await page.set_content('<!doctype html><style>html,body{margin:0;width:100%;height:100%;background:white}img{display:block;width:100%;height:100%;object-fit:contain}</style><img id="target" src="https://artifact.invalid/'+escape(payload['entrypoint'],quote=True)+'">')
            await page.wait_for_function("document.querySelector('img').complete",timeout=10000)
            if not await page.locator('img').evaluate('(i)=>i.naturalWidth>0'):
                await browser.close();return {'status':'failed','reason':'invalid_svg_image'}
            await page.evaluate('document.fonts.ready')
            png=await page.screenshot(type='png',animations='disabled')
            results.append({'observation_id':o['id'],'png':base64.b64encode(png).decode(),'metrics':{'syntax':'pass','renderer':'chromium_static_svg_v2'}})
            await ctx.close()
        await browser.close()
    return {'status':'ok','observations':results}


def canvas_has_content(png):
    """Reject a uniform WebGL canvas even when surrounding HTML contains text."""
    from PIL import Image,ImageStat,ImageChops
    im=Image.open(io.BytesIO(png)).convert('RGB')
    small=im.resize((128,128))
    if max(ImageStat.Stat(small).stddev)<1:return False
    bg=Image.new('RGB',small.size,small.getpixel((0,0)))
    diff=ImageChops.difference(small,bg).convert('L')
    return sum(n for value,n in enumerate(diff.histogram()) if value>8)>=16


WEBGL_CONTEXT_PROBE = """() => {
    const contexts = new WeakMap();
    const original = HTMLCanvasElement.prototype.getContext;
    HTMLCanvasElement.prototype.getContext = function(type, ...args) {
        const context = original.call(this, type, ...args);
        if (context && ['webgl', 'webgl2', 'experimental-webgl'].includes(type)) {
            contexts.set(this, context);
        }
        return context;
    };
    Object.defineProperty(window, '__v2c_webgl_contexts', {value: () =>
        Array.from(document.querySelectorAll('canvas')).flatMap((canvas, index) => {
            const gl = contexts.get(canvas);
            return gl ? [{index, width: canvas.width, height: canvas.height,
                lost: gl.isContextLost(), version: gl.getParameter(gl.VERSION)}] : [];
        })
    });
}"""


async def browser(payload):
    from playwright.async_api import async_playwright
    from metrics import METRICS, behavioral_checks
    files = source_files(payload)
    origin = 'https://artifact.invalid'
    is3d = payload['task_type'] == 'threejs'
    results = []
    async with async_playwright() as pw:
        args = ['--no-sandbox', '--no-zygote', '--in-process-gpu', '--disable-dev-shm-usage',
                '--disable-background-networking', '--use-angle=swiftshader', '--enable-unsafe-swiftshader']
        browser = await pw.chromium.launch(headless=True, args=args)
        for o in payload['observations']:
            context = await browser.new_context(viewport={'width': o['width'], 'height': o['height']},
                device_scale_factor=1, locale='en-US', timezone_id='UTC', service_workers='block', accept_downloads=False)
            blocked, errors = [], []
            async def route(req):
                url = urlsplit(req.request.url)
                path = unquote(url.path).lstrip('/') or payload['entrypoint']
                if url.scheme == 'https' and url.netloc == 'artifact.invalid' and path in files:
                    mime = mimetypes.guess_type(path)[0] or 'application/octet-stream'
                    await req.fulfill(status=200, content_type=mime, body=files[path])
                else:
                    blocked.append({'type': req.request.resource_type, 'url': req.request.url[:400]})
                    await req.abort('blockedbyclient')
            await context.route('**/*', route)
            if is3d:
                await context.add_init_script('(' + WEBGL_CONTEXT_PROBE + ')()')
            page = await context.new_page()
            page.on('pageerror', lambda e: errors.append(str(e)[:600]))
            # Deterministic time is a declared observation condition, not wall-clock delay.
            import datetime
            await page.clock.install(time=datetime.datetime(2026, 1, 1, tzinfo=datetime.timezone.utc))
            await page.clock.pause_at(datetime.datetime(2026, 1, 1, 0, 0, 1, tzinfo=datetime.timezone.utc))
            await page.goto(origin+'/'+payload['entrypoint'],
                            wait_until='load' if is3d else 'domcontentloaded', timeout=15000)
            if not is3d:
                await page.wait_for_function("document.readyState === 'complete' && [...document.images].every(i => i.complete)", timeout=10000)
            if o.get('camera'):
                # Optional task-declared camera bridge; never silently ignore a request.
                await page.wait_for_function("typeof window.__VISION2CODE_SET_CAMERA__ === 'function'", timeout=3000)
                await page.evaluate('(c) => window.__VISION2CODE_SET_CAMERA__(c)', o['camera'])
            if o['time_seconds']:
                await page.clock.run_for(round(o['time_seconds']*1000))
            await page.wait_for_timeout(payload.get('settle_ms',350))
            behavior = await behavioral_checks(page, o.get('actions', [])) if o.get('actions') else None
            metrics = await page.evaluate(METRICS)
            webgl = []
            if is3d:
                await page.clock.run_for(50)
                if errors:
                    await context.close()
                    return {'status':'failed','reason':'page_javascript_error','errors':errors,'message':errors[0]}
                webgl = await page.evaluate('window.__v2c_webgl_contexts()')
                if not webgl:
                    await context.close()
                    missing = [r['url'] for r in blocked if r['type'] == 'script' and r['url'].startswith(origin+'/')]
                    return {'status':'failed','reason':'webgl_not_ready','blocked':blocked,
                            'message':('Missing local script: '+', '.join(missing[:3])) if missing else 'No WebGL context created by the page'}
                if o['readiness'] == 'webgl' and any(x['lost'] for x in webgl):
                    await context.close()
                    return {'status':'unknown','reason':'webgl_context_lost'}
                visible=False
                for state in webgl:
                    canvas = page.locator('canvas').nth(state['index'])
                    if await canvas.is_visible():
                        visible=visible or canvas_has_content(await canvas.screenshot(type='png', animations='disabled', timeout=10000))
                if not visible:
                    await context.close()
                    return {'status':'failed','reason':'empty_webgl_canvas'}
            png = await page.screenshot(type='png', animations='disabled', timeout=10000)
            metrics.update(blocked_resources=blocked, page_errors=errors, behavior=behavior, webgl=webgl)
            results.append({'observation_id':o['id'],'png':base64.b64encode(png).decode(),'metrics':metrics})
            await context.close()
        await browser.close()
    return {'status':'ok','observations':results}


if __name__ == '__main__':
    if os.environ.get('DLM_ISOLATED_WORKER') != '1':
        raise SystemExit('Refusing host execution')
    try:
        payload = json.load(sys.stdin)
        result = (asyncio.run(svg_browser(payload)) if payload.get('svg_renderer')=='chromium' else svg(payload)) if payload['task_type']=='svg' else asyncio.run(browser(payload))
    except Exception as exc:
        result = {'status':'unknown','reason':type(exc).__name__,'message':str(exc)[-2400:]}
    print(json.dumps(result))
