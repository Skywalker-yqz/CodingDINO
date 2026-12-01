"""Trusted ASCII/Python/TikZ backend. Entire worker runs in the common offline jail."""
import base64,io,json,os,re,subprocess,sys,traceback
from pathlib import Path,PurePosixPath

def unpack(files,root):
    for name,data in files.items():
        p=PurePosixPath(name)
        if p.is_absolute() or '..' in p.parts or '\\' in name or str(p)!=name:raise ValueError('unsafe_workspace_path')
        path=root/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(base64.b64decode(data,validate=True))

def blob(data,mime):return {'data':base64.b64encode(data).decode(),'media_type':mime}

def compile_chart(payload):
    work=Path('/tmp/work');work.mkdir();unpack(payload['files'],work)
    entry=payload['entrypoint'];src=(work/entry).read_text();cfg=payload.get('runtime_options',{})
    if payload['dialect']=='python':
        command=['/usr/bin/python3.12','/figure_launcher.py',str(work/entry),str(cfg.get('seed',42)),str(cfg.get('dpi',150))]
    elif payload['dialect']=='tikz':
        engine=cfg.get('tex_engine','pdflatex')
        if engine not in ('pdflatex','xelatex'):return dict(status='unknown',reason='unsupported_tex_engine')
        if not Path('/usr/bin/'+engine).exists():return dict(status='unknown',reason='tex_runtime_missing')
        if re.search(r'\\(?:write18|openout|openin|read|directlua)\b',src):
            return dict(status='failed',reason='unsupported_active_tex')
        if '\\documentclass' not in src:
            wrapper='\\documentclass[tikz,border=2pt]{standalone}\n\\usepackage{pgfplots}\n\\pgfplotsset{compat=1.18}\n\\begin{document}\n'+src+'\n\\end{document}\n'
            with (work/'v2c_wrapper.tex').open('x') as f:f.write(wrapper)
            entry='v2c_wrapper.tex'
        command=[engine,'-no-shell-escape','-halt-on-error','-interaction=nonstopmode','-jobname=figure',entry]
    else:return dict(status='unknown',reason='unsupported_chart_dialect')
    env=dict(os.environ,HOME='/tmp',TEXMFHOME='/tmp/texmf',TEXMFVAR='/tmp/texmf-var',TEXMFCONFIG='/tmp/texmf-config',
             openin_any='p',openout_any='p',shell_escape='f',MKTEXPK='0',MKTEXTFM='0',PYTHONHASHSEED=str(cfg.get('seed',42)),MPLBACKEND='Agg',MPLCONFIGDIR='/tmp/mpl',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    completed=subprocess.run(command,cwd=work,env=env,capture_output=True,timeout=90)
    log=(completed.stdout+completed.stderr).decode(errors='replace')
    artifacts={'execution.log':blob(log.encode(),'text/plain')}
    if completed.returncode:
        missing=bool(re.search(r'No module named|not found|File .+ not found|I can.t find file|cannot open shared object|font[^\n]*not loadable',log,re.I))
        return dict(status='unknown' if missing else 'failed',reason='dependency_missing' if missing else 'source_execution_failed',
                    message=log[-3000:],artifacts=artifacts)
    if payload['dialect']=='tikz':
        pdf=work/'figure.pdf'
        if not pdf.exists():return dict(status='failed',reason='no_pdf_output',artifacts=artifacts)
        info=subprocess.run(['/usr/bin/pdfinfo',str(pdf)],capture_output=True,text=True,timeout=15)
        pages=re.search(r'^Pages:\s+(\d+)',info.stdout,re.M)
        if not pages:return dict(status='unknown',reason='pdf_page_count_unknown',artifacts=artifacts)
        if int(pages[1])!=1:return dict(status='failed',reason='multiple_pdf_pages',message='Expected one target figure/page',artifacts=artifacts)
        subprocess.run(['/usr/bin/pdftoppm','-png','-singlefile','-r',str(cfg.get('dpi',150)),str(pdf),str(work/'figure')],capture_output=True,check=True,timeout=45)
        png=work/'figure.png'
        if (work/'v2c_wrapper.tex').exists():artifacts['wrapper.tex']=blob((work/'v2c_wrapper.tex').read_bytes(),'application/x-tex')
    else:
        candidates=sorted(Path('/tmp/figures').glob('*.png'))
        if len(candidates)>1:return dict(status='failed',reason='multiple_output_figures',message='Combine target panels into a single figure',artifacts=artifacts)
        png=candidates[0] if candidates else next((work/n for n in ('output.png','figure.png','plot.png','result.png') if (work/n).exists()),None)
        pdf=png.with_suffix('.pdf') if png else work/'output.pdf'
        if png is None:
            if pdf.exists():
                info=subprocess.run(['/usr/bin/pdfinfo',str(pdf)],capture_output=True,text=True,timeout=15)
                pages=re.search(r'^Pages:\s+(\d+)',info.stdout,re.M)
                if not pages:return dict(status='unknown',reason='pdf_page_count_unknown',artifacts=artifacts)
                if int(pages[1])!=1:return dict(status='failed',reason='multiple_pdf_pages',artifacts=artifacts)
                subprocess.run(['/usr/bin/pdftoppm','-png','-singlefile','-r','150',str(pdf),str(work/'figure')],capture_output=True,check=True,timeout=45);png=work/'figure.png'
            else:return dict(status='failed',reason='no_figure_output',artifacts=artifacts)
    from PIL import Image
    with Image.open(png) as im:
        im.load()
        if im.width*im.height>32_000_000:return dict(status='failed',reason='figure_size_limit',artifacts=artifacts)
        dims=list(im.size)
    artifacts['figure.png']=blob(png.read_bytes(),'image/png')
    if pdf.exists():artifacts['figure.pdf']=blob(pdf.read_bytes(),'application/pdf')
    return dict(status='ok',artifacts=artifacts,metrics={'source_dimensions':dims,'execution_kind':'native_program','seed':cfg.get('seed',42),
                   'dialect':payload['dialect'],'launcher':'figure_launcher_v1','source_unchanged':True})

def observe(payload):
    from PIL import Image,ImageOps,ImageStat
    output=[]
    for o in payload['observations']:
        if payload['task_type']=='ascii':
            from text_grid import render_text
            text=base64.b64decode(payload['files'][payload['entrypoint']]).decode('utf-8')
            png,metrics=render_text(text,o)
        else:
            raw=base64.b64decode(payload['compiled_png'],validate=True)
            with Image.open(io.BytesIO(raw)) as source:
                source.load();original=source.size
                # Preserve aspect ratio; report fitting rather than changing the source program.
                rgb=Image.new('RGBA',source.size,o.get('background','white'));rgb.alpha_composite(source.convert('RGBA'))
                im=ImageOps.pad(rgb.convert('RGB'),(o['width'],o['height']),color=o.get('background','white'),method=Image.Resampling.LANCZOS)
            buf=io.BytesIO();im.save(buf,format='PNG');png=buf.getvalue()
            metrics={'source_dimensions':original,'canvas_policy':'contain_center','source_reexecuted':False}
        with Image.open(io.BytesIO(png)) as im:metrics['pixel_stddev']=sum(ImageStat.Stat(im.convert('RGB')).stddev)/3
        output.append({'observation_id':o['id'],'png':base64.b64encode(png).decode(),'metrics':metrics})
    return dict(status='ok',observations=output)

def main(payload):
    if payload['operation']=='render':return observe(payload)
    if payload['task_type']=='ascii':
        from text_grid import validate_text,grid
        text=base64.b64decode(payload['files'][payload['entrypoint']]).decode('utf-8');validate_text(text)
        return dict(status='ok',metrics={'execution_kind':'validate_text_grid','rows':len(grid(text))})
    return compile_chart(payload)

if __name__=='__main__':
    try:result=main(json.load(sys.stdin))
    except (FileNotFoundError,ModuleNotFoundError) as e:result=dict(status='unknown',reason='dependency_missing',message=str(e))
    except subprocess.CalledProcessError as e:result=dict(status='unknown',reason='rasterizer_failed',message=str(e),diagnostic=(e.stderr or b'').decode(errors='replace')[-3000:] if isinstance(e.stderr,bytes) else str(e.stderr)[-3000:])
    except subprocess.TimeoutExpired as e:result=dict(status='unknown',reason='execution_timeout',message=str(e))
    except Exception as e:result=dict(status='failed',reason=type(e).__name__,message=str(e),diagnostic=traceback.format_exc()[-3000:])
    print(json.dumps(result))
