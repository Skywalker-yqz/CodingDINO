"""Lossless ASCII validation and deterministic monospace rendering."""
import io,math

FONT='/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf'

def validate_text(text):
    if not isinstance(text,str) or not text or not any(c != ' ' and c != '\n' for c in text):
        raise ValueError('empty_ascii')
    if any(c!='\n' and not 32<=ord(c)<=126 for c in text):
        raise ValueError('unsupported_ascii_character')
    if len(text.encode())>2_000_000:raise ValueError('source_byte_budget')
    return text.split('\n')

def grid(text):
    # A terminal line separator is serialization, not another visible drawing row.
    lines=validate_text(text)
    if lines[-1]=='':lines=lines[:-1]
    return lines

def dimensions(text, options=None):
    from PIL import ImageFont
    o=options or {};font=ImageFont.truetype(FONT,int(o.get('font_size',20)))
    cw=font.getlength('M');lh=int(o.get('line_height',26));padding=int(o.get('padding',20))
    lines=grid(text)
    return max(100,math.ceil(max(map(len,lines))*cw)+padding*2),max(64,len(lines)*lh+padding*2)

def render_text(text, observation):
    from PIL import Image,ImageDraw,ImageFont
    lines=grid(text);o=observation.get('options',{})
    if o.get('font_id','dejavu_sans_mono')!='dejavu_sans_mono':raise ValueError('unsupported_font')
    size=int(o.get('font_size',20));lh=int(o.get('line_height',26));padding=int(o.get('padding',20))
    if not 8<=size<=96 or not size<=lh<=128 or not 0<=padding<=256:raise ValueError('invalid_text_grid_options')
    width,height=observation['width'],observation['height']
    im=Image.new('RGB',(width,height),observation.get('background','white'));font=ImageFont.truetype(FONT,size)
    cw=font.getlength('M');draw=ImageDraw.Draw(im)
    overflow=max(map(len,lines))*cw+padding*2>width or len(lines)*lh+padding*2>height
    for y,line in enumerate(lines):
        # Place cells separately: no kerning or variable spacing, including punctuation.
        for x,char in enumerate(line):draw.text((padding+x*cw,padding+y*lh),char,font=font,fill=o.get('foreground','black'))
    b=io.BytesIO();im.save(b,format='PNG')
    return b.getvalue(),dict(rows=len(lines),columns=max(map(len,lines)),cell_width=cw,line_height=lh,font_size=size,
                          padding=padding,overflow=overflow,charset='ascii7',execution_kind='validate_text_grid')

def compare_grid(expected,actual):
    a,b=grid(expected),grid(actual);rows=max(len(a),len(b));cols=max(max(map(len,a)),max(map(len,b)))
    left=[(a[i] if i<len(a) else '').ljust(cols) for i in range(rows)]
    right=[(b[i] if i<len(b) else '').ljust(cols) for i in range(rows)]
    same=sum(x==y for aa,bb in zip(left,right) for x,y in zip(aa,bb))
    # Foreground accuracy prevents empty padding from inflating reconstruction.
    n=sum(x!=' ' or y!=' ' for aa,bb in zip(left,right) for x,y in zip(aa,bb))
    hit=sum(x==y and (x!=' ' or y!=' ') for aa,bb in zip(left,right) for x,y in zip(aa,bb))
    return dict(grid_exact=left==right,character_accuracy=same/max(1,rows*cols),foreground_character_accuracy=hit/max(1,n),
                line_accuracy=sum(x==y for x,y in zip(left,right))/rows,grid_edit_distance=rows*cols-same,rows=rows,columns=cols)
