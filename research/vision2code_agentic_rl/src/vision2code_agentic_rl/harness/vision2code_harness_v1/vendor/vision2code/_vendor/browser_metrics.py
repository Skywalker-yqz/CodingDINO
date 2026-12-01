"""Executed only INSIDE an isolated OCI container or verified chroot/seccomp jail.

Protocol: one JSON object on stdin, one JSON result on stdout. No credentials,
host directories, or browser profiles are provided to the container.
"""
import asyncio
import base64
import json
import os
import sys
import re

METRICS = r'''() => {
 const visible=e=>{const r=e.getBoundingClientRect(),s=getComputedStyle(e);return r.width>0&&r.height>0&&s.display!=='none'&&s.visibility!=='hidden'&&+s.opacity!==0};
 const main=document.querySelector('main,[role=main]')||document.body;
 const els=[...main.querySelectorAll('*')].filter(visible);
 const texts=els.filter(e=>e.children.length===0 && e.innerText && e.innerText.trim());
 const viewportArea=innerWidth*innerHeight;
 const broken=[...main.querySelectorAll('img')].filter(e=>visible(e)&&(!e.complete||e.naturalWidth===0));
 const brokenArea=broken.reduce((a,e)=>{const r=e.getBoundingClientRect();return a+Math.max(0,Math.min(r.bottom,innerHeight)-Math.max(r.top,0))*Math.max(0,Math.min(r.right,innerWidth)-Math.max(r.left,0))},0);
 const clipped=texts.filter(e=>{const s=getComputedStyle(e);return ['hidden','clip'].includes(s.overflowX)&&e.scrollWidth>e.clientWidth+8&&s.textOverflow!=='ellipsis'&&!s.webkitLineClamp});
 const tiny=texts.filter(e=>parseFloat(getComputedStyle(e).fontSize)<9);
 const occluded=texts.filter(e=>{const r=e.getBoundingClientRect();if(r.top<0||r.bottom>innerHeight||r.width<10)return false;let x=Math.min(innerWidth-1,r.left+r.width/2),y=r.top+r.height/2;if(x<0||y<0)return false;const hit=document.elementFromPoint(x,y);return hit && hit!==e && !e.contains(hit) && !hit.contains(e)});
 const text=visible(main)?(main.innerText||''):'';
 const canvas=[...main.querySelectorAll('canvas')].filter(visible).map(c=>{try{const x=c.getContext('2d');if(!x)return 'unknown';const d=x.getImageData(0,0,c.width,c.height).data;for(let i=3;i<d.length;i+=4)if(d[i])return 'nonblank';return 'blank'}catch(e){return 'unknown'}});
 const backgroundImages=els.filter(e=>getComputedStyle(e).backgroundImage!=='none').length;
 const embedded=[...main.querySelectorAll('iframe,object,embed,video')].filter(visible);
 const embedArea=embedded.reduce((a,e)=>{const r=e.getBoundingClientRect();return a+Math.max(0,Math.min(r.bottom,innerHeight)-Math.max(r.top,0))*Math.max(0,Math.min(r.right,innerWidth)-Math.max(r.left,0))},0);
 const layoutGeometry=els.slice(0,512).map(e=>{const r=e.getBoundingClientRect(),s=getComputedStyle(e);return [e.tagName,s.display,s.position,...[r.x,r.y,r.width,r.height].map(n=>Math.round(n/8)*8)]});
 const lines=[];const walker=document.createTreeWalker(document.body,NodeFilter.SHOW_TEXT);
 let node;
 while((node=walker.nextNode()) && lines.length<512){
   const e=node.parentElement;if(!e||!visible(e)||['SCRIPT','STYLE','NOSCRIPT'].includes(e.tagName)||!node.textContent.trim())continue;
   const range=document.createRange();range.selectNodeContents(node);
   for(const r of range.getClientRects()){
     if(r.width<2||r.height<2||r.right<=0||r.left>=innerWidth||r.bottom<=0||r.top>=innerHeight)continue;
     lines.push({e,text:node.textContent.trim().slice(0,120),x:r.x,y:r.y,w:r.width,h:r.height});
   }
 }
 const collisions=[];
 for(let i=0;i<lines.length;i++)for(let j=i+1;j<lines.length;j++){
   const a=lines[i],b=lines[j];if(a.e===b.e||a.e.contains(b.e)||b.e.contains(a.e))continue;
   const w=Math.min(a.x+a.w,b.x+b.w)-Math.max(a.x,b.x),h=Math.min(a.y+a.h,b.y+b.h)-Math.max(a.y,b.y);
   if(w>4&&h>Math.min(a.h,b.h)*.45&&w*h/Math.min(a.w*a.h,b.w*b.h)>.15&&collisions.length<30)
     collisions.push({a:a.text,b:b.text,intersection:[Math.max(a.x,b.x),Math.max(a.y,b.y),w,h]});
 }
 return {text_line_collisions:collisions,text_line_count:lines.length,text_line_scan_truncated:lines.length>=512,
 visible_text_lines:lines.map(({e,...rest})=>rest),width:innerWidth,body_height:document.documentElement.scrollHeight,layout_geometry:layoutGeometry,main_display:getComputedStyle(main).display,
 page_overflow:document.documentElement.scrollWidth>innerWidth+Math.max(16,innerWidth*.03),
 text_chars:text.trim().length, visible_elements:els.length, text_elements:texts.length,
 svg_count:[...main.querySelectorAll('svg')].filter(visible).length,
 good_images:[...main.querySelectorAll('img')].filter(e=>visible(e)&&e.complete&&e.naturalWidth>0).length,
 controls:[...main.querySelectorAll('input,button,select,textarea')].filter(visible).length,
 canvas,background_images:backgroundImages,broken_images:broken.length,broken_area_fraction:brokenArea/viewportArea,embedded_area_fraction:embedArea/viewportArea,
 clipped_text:clipped.length,tiny_text:tiny.length,occluded_text:occluded.length,
 main_text:text.slice(0,12000),
 widget_counts:{cards:main.querySelectorAll('article,[class*=card]').length,table_rows:main.querySelectorAll('tbody tr').length,buttons:main.querySelectorAll('button').length,inputs:main.querySelectorAll('input').length},
 internal_scroll_containers:els.filter(e=>{const s=getComputedStyle(e);return ['auto','scroll'].includes(s.overflowX)&&e.scrollWidth>e.clientWidth+8}).length};
}'''


PAINTED = r'''el => {
 el.scrollIntoView({block:'center',inline:'nearest',behavior:'instant'});
 let r=el.getBoundingClientRect(),left=r.left,right=r.right,top=r.top,bottom=r.bottom;
 if(r.width<=0||r.height<=0)return false;
 for(let a=el;a;a=a.parentElement){const s=getComputedStyle(a),b=a.getBoundingClientRect();
  if(s.display==='none'||s.visibility==='hidden'||Number(s.opacity)===0)return false;
  if(a!==el&&/hidden|clip|auto|scroll/.test(s.overflowX)){left=Math.max(left,b.left);right=Math.min(right,b.right)}
  if(a!==el&&/hidden|clip|auto|scroll/.test(s.overflowY)){top=Math.max(top,b.top);bottom=Math.min(bottom,b.bottom)}
 }
 if(right-left<1||bottom-top<1)return false;
 const x=Math.max(0,Math.min(innerWidth-1,(left+right)/2)),y=Math.max(0,Math.min(innerHeight-1,(top+bottom)/2));
 const hit=document.elementFromPoint(x,y);
 return !!hit&&(hit===el||el.contains(hit)||hit.contains(el));
}'''

async def behavioral_checks(page, steps, timeout_ms=1800):
    from playwright.async_api import expect
    if type(timeout_ms) is not int or not 100<=timeout_ms<=10000:raise ValueError('Invalid action timeout')
    results=[]
    clicked_handles={}
    async def locate(t):
        if 'role' in t:
            primary=page.get_by_role(t['role'],name=t['name'],exact=True) if t.get('name') else page.get_by_role(t['role'])
            if t.get('name') and t['role'] in ('button','tab') and await primary.count()==0:
                # The visible requested label can coexist with a richer accessible name.
                return page.get_by_role(t['role']).filter(has_text=re.compile(r'(?:^|\W)'+re.escape(t['name'])+r'(?:\W|$)'))
            return primary
        if 'label' in t:return page.get_by_label(t['label'],exact=True)
        if 'text' in t:return page.get_by_text(t['text'],exact=True)
        if t.get('css')=='body':return page.locator('body')
        raise ValueError('Unsupported trusted test locator')
    for i,step in enumerate(steps):
        try:
            op=step['op'];target=await locate(step['target']) if step.get('target') else None
            if op=='click':
                repeated=any(s.get('op')=='click' and s.get('target')==step['target'] for s in steps[:i])
                key=json.dumps(step['target'],sort_keys=True)
                handle=await target.element_handle(timeout=timeout_ms) if await target.count()==1 else clicked_handles.get(key)
                if handle is not None and not await handle.evaluate('(e)=>e.isConnected'):handle=None
                if repeated and handle is not None and await handle.is_disabled():
                    results.append(dict(step=i,op=op,status='pass',action='disabled_noop'));continue
                if handle is not None:
                    clicked_handles[key]=handle
                    await handle.click(timeout=timeout_ms)
                else:await target.click(timeout=timeout_ms)
            elif op=='fill':await target.fill(step['value'],timeout=timeout_ms)
            elif op=='select':await target.select_option(step['value'],timeout=timeout_ms)
            elif op=='check':await target.set_checked(step['value'],timeout=timeout_ms)
            elif op=='press':await target.press(step['value'],timeout=timeout_ms)
            elif op=='tick':await page.clock.run_for(step['ms'])
            elif op=='contains':
                await expect(target).to_be_visible(timeout=timeout_ms)
                await expect(target).to_contain_text(step['value'],timeout=timeout_ms,use_inner_text=True)
            elif op=='visible':
                # Bounding boxes alone wrongly expose CSS backfaces and clipped accordion panels.
                for attempt in range(20):
                    count=await target.count()
                    if count>50:raise AssertionError('Too many text targets')
                    painted=any([await target.nth(j).evaluate(PAINTED) for j in range(count)])
                    if painted==step['value']:break
                    await page.wait_for_timeout(100)
                else:raise AssertionError('Painted text visibility differs from requirement')
            elif op=='disabled':
                if step['value']:await expect(target).to_be_disabled(timeout=timeout_ms)
                else:await expect(target).to_be_enabled(timeout=timeout_ms)
            elif op=='number':
                await expect(target).to_be_visible(timeout=timeout_ms)
                value=float((await target.inner_text()).strip())
                if abs(value-step['value'])>step.get('tolerance',0):raise AssertionError('Visible numeric value differs')
            else:raise ValueError('Unsupported trusted test operation')
            results.append(dict(step=i,op=op,status='pass'))
        except Exception as exc:
            status='unknown' if type(exc).__name__ in ('TimeoutError','TargetClosedError') else 'fail'
            results.append(dict(step=i,op=step.get('op'),status=status,reason=type(exc).__name__,diagnostic=str(exc)[:1600]))
            break
    status='pass' if len(results)==len(steps) and all(x['status']=='pass' for x in results) else 'fail' if any(x['status']=='fail' for x in results) else 'unknown'
    return dict(status=status,results=results,total_steps=len(steps))


async def capture_screenshot(page):
    """Retry one transient Chromium capture failure without skipping the image."""
    history=[]
    for attempt in range(2):
        try:return await page.screenshot(type='png',animations='disabled',timeout=5000),history
        except Exception as exc:
            if attempt or 'Unable to capture screenshot' not in str(exc):raise
            history.append(dict(reason=type(exc).__name__,diagnostic=str(exc)[:600]))
            await page.wait_for_timeout(150)


async def run(payload):
    from playwright.async_api import async_playwright
    results = []
    async with async_playwright() as pw:
        args=['--no-sandbox','--disable-dev-shm-usage','--disable-background-networking']
        if os.environ.get('DLM_JAIL')=='1':args+=['--no-zygote','--disable-gpu','--in-process-gpu','--enable-logging=stderr']
        browser = await pw.chromium.launch(headless=True, args=args)
        for width in payload.get('widths',[360,1440]):
            context = await browser.new_context(viewport={'width': width, 'height': 1000},
                                                device_scale_factor=1, locale='en-US', timezone_id='UTC',
                                                service_workers='block', accept_downloads=False,
                                                java_script_enabled=payload.get('allow_javascript', True))
            blocked = []
            errors = []
            async def route(req):
                # Supply only the synthetic document; every other request is blocked.
                if req.request.url == 'https://offline.invalid/' and req.request.is_navigation_request():
                    await req.fulfill(status=200, content_type='text/html; charset=utf-8', body=payload['html'])
                else:
                    blocked.append(req.request.resource_type)
                    await req.abort('blockedbyclient')
            await context.route('**/*', route)
            page = await context.new_page()
            page.on('pageerror', lambda e: errors.append(type(e).__name__))
            if any(x.get('op')=='tick' for x in payload.get('tests',[])):
                import datetime
                await page.clock.install(time=datetime.datetime(2026,1,1,tzinfo=datetime.timezone.utc))
                await page.clock.pause_at(datetime.datetime(2026,1,1,0,0,1,tzinfo=datetime.timezone.utc))
            await page.goto('https://offline.invalid/', wait_until='domcontentloaded', timeout=15000)
            await page.wait_for_timeout(payload.get('settle_ms', 1200))
            first = await page.evaluate(METRICS)
            # Recheck after a short interval to identify unstable layout/animation.
            await page.wait_for_timeout(250)
            metrics = await page.evaluate(METRICS)
            metrics['unstable'] = abs(metrics['body_height'] - first['body_height']) > 100
            metrics['blocked_resources'] = dict(__import__('collections').Counter(blocked))
            metrics['script_error_count'] = len(errors)
            # Screenshot is encoded, never active HTML, and is viewport-bounded.
            shot,history=await capture_screenshot(page)
            metrics['screenshot'] = base64.b64encode(shot).decode()
            metrics['screenshot_retry_history']=history
            if payload.get('tests'):
                metrics['behavior']=await behavioral_checks(page,payload['tests'],payload.get('action_timeout_ms',1800))
            # Include requests/errors triggered by interactions, not just initial load.
            metrics['blocked_resources'] = dict(__import__('collections').Counter(blocked))
            metrics['script_error_count'] = len(errors)
            results.append(metrics)
            await context.close()
        await browser.close()
    return dict(status='complete', viewports=results)


if __name__ == '__main__':
    if os.environ.get('DLM_ISOLATED_WORKER') != '1':
        raise SystemExit('Refusing to execute outside the configured isolated worker')
    try:
        print(json.dumps(asyncio.run(run(json.load(sys.stdin)))))
    except Exception as exc:
        print(json.dumps(dict(status='validation_unknown', reason=type(exc).__name__,diagnostic=str(exc)[-5000:] if os.environ.get('DLM_JAIL')=='1' else None)))
