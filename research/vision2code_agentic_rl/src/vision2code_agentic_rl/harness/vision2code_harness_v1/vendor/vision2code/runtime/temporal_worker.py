"""Trusted temporal worker, invoked only inside the existing private chroot jail.

SMIL/CSS seeks and an explicit native Three.js time bridge share one render API.
No reference media, host paths, network or credentials enter this worker.
"""
import asyncio
import base64
import datetime
import json
import mimetypes
import os
import sys
import time
from urllib.parse import unquote, urlsplit


class SceneNotReady(ValueError):
    """The generated scene did not expose its required deterministic time hooks."""


# Diagnose silent NaN/Infinity transforms without modifying valid scene values.
# WebGL2 array overloads may use only a slice of the supplied typed array.
WEBGL_FINITE_UNIFORMS = r'''(() => {
  const names = new WeakMap();
  for (const Context of [globalThis.WebGLRenderingContext, globalThis.WebGL2RenderingContext]) {
    if (!Context) continue;
    const proto = Context.prototype;
    const locate = proto.getUniformLocation;
    proto.getUniformLocation = function(program, name) {
      const location = locate.call(this, program, name);
      if (location) names.set(location, name);
      return location;
    };
    const methods = Object.getOwnPropertyNames(proto).filter(name =>
      /^uniform(?:[1-4]f[v]?|Matrix[2-4](?:x[2-4])?fv)$/.test(name));
    for (const name of methods) {
      const original = proto[name];
      proto[name] = function(...args) {
        if (args[0] !== null) {
          const arrayIndex = name.startsWith('uniformMatrix') ? 2 : name.endsWith('v') ? 1 : null;
          let values, start, end;
          if (arrayIndex !== null) {
            values = args[arrayIndex];
            start = args[arrayIndex + 1] === undefined ? 0 : Number(args[arrayIndex + 1]);
            const length = args[arrayIndex + 2] === undefined ? 0 : Number(args[arrayIndex + 2]);
            end = length === 0 ? values?.length : start + length;
          } else {
            values = args; start = 1; end = Number(name[7]) + 1;
          }
          for (let i = start; i < end; i++) {
            if (!Number.isFinite(Number(values[i]))) {
              const uniform = names.get(args[0]) || '(unnamed)';
              throw new Error(`Non-finite WebGL uniform ${uniform}[${i - start}] in ${name}. ` +
                'Check camera/object transforms, interpolation arguments, divisions and generated coordinates for NaN/Infinity.');
            }
          }
        }
        return original.apply(this, args);
      };
    }
  }
})();'''


def exception_detail(event, files):
    """Locate browser exceptions in submitted source, including parse errors."""
    detail = event['exceptionDetails']
    error = detail.get('exception', {}).get('description') or detail.get('text', 'JavaScript error')
    frames = detail.get('stackTrace', {}).get('callFrames', [])
    location = next((frame for frame in frames if frame.get('url')), detail)
    url = urlsplit(location.get('url', ''))
    line, column = location.get('lineNumber'), location.get('columnNumber')
    if url.netloc != 'artifact.invalid' or not isinstance(line, int):
        return error[:2400]
    path = unquote(url.path).lstrip('/')
    message = f'{path}:{line + 1}:{column + 1 if isinstance(column, int) else "?"}: {error[:1600]}'
    if path in files:
        lines = files[path].decode('utf-8', errors='replace').splitlines()
        for i in range(max(0, line - 1), min(len(lines), line + 2)):
            # Center long/minified lines around the reported column.
            start = max(0, column - 160) if i == line and isinstance(column, int) else 0
            message += f'\n{i + 1}: ' + ('…' if start else '') + lines[i][start:start + 400]
    return message


def validate_svg(text):
    from defusedxml import ElementTree as ET
    root = ET.fromstring(text, forbid_dtd=True, forbid_entities=True, forbid_external=True)
    if root.tag.split('}')[-1].lower() != 'svg':
        raise ValueError('not_svg')
    for el in root.iter():
        tag = el.tag.split('}')[-1].lower()
        if tag in ('script', 'foreignobject', 'image', 'audio', 'video', 'iframe'):
            raise ValueError('unsupported_active_or_raster_svg:' + tag)
        if any(k.split('}')[-1].lower().startswith('on') for k in el.attrib):
            raise ValueError('active_svg_event_handler')
        for key, val in el.attrib.items():
            if key.split('}')[-1].lower() == 'href' and not val.startswith('#'):
                raise ValueError('external_svg_reference')


async def render(payload, progress=None):
    from playwright.async_api import async_playwright, TimeoutError as PlaywrightTimeoutError
    files = {p: base64.b64decode(v, validate=True) for p, v in payload['files'].items()}
    kind = payload['task_type']
    if kind not in ('svg', 'threejs', 'html'):
        return {'status': 'failed', 'reason': 'temporal_task_not_supported'}
    if kind == 'svg':
        try:
            validate_svg(files[payload['entrypoint']])
        except Exception as exc:
            return {'status': 'failed', 'reason': 'invalid_animation_svg', 'message': str(exc)}
    obs = payload['observations']
    cfg = payload.get('temporal', {})
    if 'software_canvas' in cfg and type(cfg['software_canvas']) is not bool:
        return {'status': 'failed', 'reason': 'invalid_software_canvas'}
    if 'validate_webgl_uniforms' in cfg and type(cfg['validate_webgl_uniforms']) is not bool:
        return {'status': 'failed', 'reason': 'invalid_validate_webgl_uniforms'}
    if not obs or len(obs) > cfg.get('max_frames_per_render', 128):
        return {'status': 'failed', 'reason': 'temporal_frame_budget'}
    if len({(o['width'], o['height'], o['background']) for o in obs}) != 1:
        return {'status': 'failed', 'reason': 'mixed_temporal_viewports'}
    if any(o.get('actions') or o.get('camera') for o in obs):
        return {'status': 'failed', 'reason': 'temporal_extra_actions_unsupported'}
    direct_capture = kind == 'threejs' and cfg.get('capture_surface', False)
    navigation_timeout = cfg.get('navigation_timeout_ms', 15000)
    ready_timeout = cfg.get('ready_timeout_ms', 10000)
    screenshot_timeout = cfg.get('screenshot_timeout_ms', 10000)
    results = []
    errors, blocked = [], []
    if progress is None:
        progress = {}
    progress.update(phase='browser_launch', captured_frames=0)
    browser_events = []
    progress['browser_events'] = browser_events
    async with async_playwright() as pw:
        browser_args = [
            '--no-sandbox', '--no-zygote', '--in-process-gpu', '--disable-dev-shm-usage',
            '--disable-background-networking', '--use-angle=swiftshader', '--enable-unsafe-swiftshader']
        if cfg.get('software_canvas'):
            # CPU Skia avoids routing Canvas 2D blur through software WebGL.
            # WebGL remains enabled for native Three.js scenes.
            browser_args.append('--disable-accelerated-2d-canvas')
        browser = await pw.chromium.launch(headless=True, args=browser_args)
        browser.on('disconnected', lambda: browser_events.append('browser_disconnected'))
        first = obs[0]
        independent = cfg.get('independent_frames', False)
        if type(independent) is not bool:
            return {'status': 'failed', 'reason': 'invalid_temporal_frame_initialization'}
        async def initialize_frame():
            errors.clear(); blocked.clear()
            progress['phase'] = 'browser_context'
            ctx = await browser.new_context(viewport={'width': first['width'], 'height': first['height']},
                                            device_scale_factor=1, locale='en-US', service_workers='block')
            async def route(req):
                u = urlsplit(req.request.url); name = unquote(u.path).lstrip('/')
                if u.scheme == 'https' and u.netloc == 'artifact.invalid' and name in files:
                    await req.fulfill(status=200, content_type=mimetypes.guess_type(name)[0] or 'application/octet-stream', body=files[name])
                else:
                    blocked.append(req.request.url[:300]); await req.abort()
            await ctx.route('**/*', route)
            page = await ctx.new_page()
            diagnostics = await ctx.new_cdp_session(page)
            diagnostics.on('Runtime.exceptionThrown', lambda event: errors.append(exception_detail(event, files)))
            await diagnostics.send('Runtime.enable')
            page.on('crash', lambda: browser_events.append('page_crashed'))
            progress['phase'] = 'install_clock'
            epoch = datetime.datetime(2026, 1, 1, tzinfo=datetime.timezone.utc)
            await page.clock.install(time=epoch)
            await page.clock.pause_at(epoch + datetime.timedelta(seconds=1))
            await page.add_init_script('''(() => {let s=42; Math.random=()=>{s=(1664525*s+1013904223)>>>0;return s/4294967296;};})();''')
            if cfg.get('validate_webgl_uniforms'):
                await page.add_init_script(WEBGL_FINITE_UNIFORMS)
            progress['phase'] = 'navigation'
            await page.goto('https://artifact.invalid/' + payload['entrypoint'],
                            wait_until='load', timeout=navigation_timeout)
            progress['phase'] = 'fonts'
            await asyncio.wait_for(page.evaluate('document.fonts.ready'), ready_timeout / 1000)
            if errors:
                raise SceneNotReady('Fix JavaScript before rendering again:\n' + '\n'.join(errors))
            progress['phase'] = 'scene_ready'
            if kind == 'svg':
                await page.evaluate('''(o)=>{const s=document.documentElement;if(s.tagName.toLowerCase()!=='svg')throw Error('not svg');s.pauseAnimations();s.setAttribute('width',o.width);s.setAttribute('height',o.height);s.style.background=o.background;s.style.display='block';}''', first)
            else:
                try:
                    await page.wait_for_function("window.__VISION2CODE_READY__ === true && typeof window.__VISION2CODE_SET_TIME__ === 'function'", polling=50, timeout=ready_timeout)
                except PlaywrightTimeoutError as exc:
                    if browser_events:
                        raise
                    raise SceneNotReady(
                        'Initialize the scene synchronously, define window.__VISION2CODE_SET_TIME__(seconds), '
                        'then set window.__VISION2CODE_READY__=true. The clock is paused; initialization cannot '
                        'depend on requestAnimationFrame or timers. Page errors: ' + json.dumps(errors)
                        + '. Blocked resources: ' + json.dumps(blocked)
                    ) from exc
            cdp = await ctx.new_cdp_session(page) if direct_capture else None
            return ctx, page, cdp
        ctx, page, cdp = await initialize_frame()
        for frame_index, o in enumerate(obs):
            if independent and frame_index:
                await ctx.close()
                ctx, page, cdp = await initialize_frame()
            t = o['time_seconds']
            progress.update(phase='seek', observation_id=o['id'], time_seconds=t)
            frame_started = time.monotonic()
            if kind == 'svg':
                actual = await page.evaluate('''(t)=>{const s=document.documentElement;s.pauseAnimations();s.setCurrentTime(t);for(const a of document.getAnimations()){a.pause();a.currentTime=t*1000;}return s.getCurrentTime();}''', t)
                if abs(actual - t) > 1e-4:
                    return {'status':'failed','reason':'svg_seek_mismatch','message':f'{actual} != {t}'}
            else:
                # Catch only errors raised by generated scene code inside the page.
                # Browser crashes, transport failures and Python timeouts still
                # escape as infrastructure failures instead of being relabeled.
                seek = await asyncio.wait_for(page.evaluate('''async(t)=>{
                    try {await window.__VISION2CODE_SET_TIME__(t);return {ok:true};}
                    catch(e) {return {ok:false,error:String(e),stack:String(e?.stack||'')};}
                }''', t), screenshot_timeout / 1000)
                if not seek['ok']:
                    return {'status': 'failed', 'reason': 'scene_time_hook_error',
                            'message': f"{o['id']} at {t}s: {seek['error']}\n{seek['stack'][-2200:]}",
                            'progress': dict(progress)}
                actual = t  # Explicit bridge invocation receipt, not an assertion about object physics.
            progress['phase'] = 'webgl_probe'
            webgl = []
            if kind == 'threejs':
                webgl = await page.evaluate('''()=>[...document.querySelectorAll('canvas')].map(c=>{const g=c.getContext('webgl2')||c.getContext('webgl');return g?{width:c.width,height:c.height,lost:g.isContextLost()}:null;}).filter(Boolean)''')
                if not webgl or any(g['lost'] for g in webgl):
                    return {'status':'failed','reason':'temporal_webgl_not_ready','errors':errors}
            if errors:
                return {'status':'failed','reason':'page_javascript_error','message':'\n'.join(errors)}
            progress['phase'] = 'screenshot'
            if cdp is not None:
                response = await asyncio.wait_for(
                    cdp.send('Page.captureScreenshot', {'format': 'png', 'fromSurface': True,
                                                        'captureBeyondViewport': False, 'optimizeForSpeed': True}),
                    screenshot_timeout / 1000,
                )
                png_data = response['data']
            else:
                png = await page.screenshot(type='png', animations='allow', timeout=screenshot_timeout)
                png_data = base64.b64encode(png).decode()
            results.append({'observation_id': o['id'], 'png': png_data,
                            'metrics': {'renderer': 'chromium_temporal_v1', 'requested_time_seconds': t,
                                        'invoked_time_seconds': actual, 'clock_mode': 'smil_css_seek' if kind == 'svg' else 'explicit_scene_seek',
                                        'blocked_resources': list(blocked), 'page_errors': list(errors), 'webgl': webgl,
                                        'capture_method': 'cdp_surface' if direct_capture else 'playwright',
                                        'frame_seconds': round(time.monotonic() - frame_started, 3)}})
            progress['captured_frames'] = len(results)
        progress['phase'] = 'browser_close'
        await ctx.close(); await browser.close()
    return {'status':'ok','observations':results,
            'temporal':{'profile':'chromium_temporal_v1','frame_count':len(results),'complete':True,
                        'timestamps_seconds':[o['time_seconds'] for o in obs], 'seed':42,
                        'hidden_time_advance_ms':0,'pixel_determinism':'environment_specific',
                        'frame_initialization':'independent_context_scene_seed' if independent else 'shared_context'}}


if __name__ == '__main__':
    if os.environ.get('DLM_ISOLATED_WORKER') != '1':
        raise SystemExit('Refusing host execution')
    progress = {}
    try:
        result = asyncio.run(render(json.load(sys.stdin), progress))
    except Exception as exc:
        context = json.dumps(progress, sort_keys=True)
        result = {'status': 'failed' if isinstance(exc, SceneNotReady) else 'unknown',
                  'reason': type(exc).__name__, 'progress': progress,
                  'message': f'{context}\n{str(exc)[-2200:]}'}
    print(json.dumps(result))
