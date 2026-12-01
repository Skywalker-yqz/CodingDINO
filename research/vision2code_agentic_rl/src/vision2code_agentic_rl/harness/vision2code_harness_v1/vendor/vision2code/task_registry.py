"""Native task contracts shared by all generation, execution and export entrypoints."""
DOMAINS = {
    'svg': {'entrypoint': 'result.svg', 'initial': '<svg xmlns="http://www.w3.org/2000/svg"/>',
            'extensions': ('.svg',), 'guidance': 'Use native vector SVG. Do not embed the target raster.'},
    'html': {'entrypoint': 'index.html', 'initial': '<!doctype html><html><body></body></html>',
             'extensions': ('.html', '.css', '.js', '.mjs', '.json', '.svg'),
             'guidance': 'Use native HTML/CSS/JS. Make requested interactions work and support the declared viewports. No network/CDN resources; only declared local assets.'},
    'threejs': {'entrypoint': 'index.html', 'initial': '<!doctype html><html><body></body></html>',
                'extensions': ('.html', '.css', '.js', '.mjs', '.json', '.ts', '.tsx', '.jsx', '.svg'),
                'guidance': 'Use native Three.js in index.html, importing the provided ./three.module.js. Create a real WebGL scene. Set renderer size to the declared viewport. For camera observations implement window.__VISION2CODE_SET_CAMERA__ = c => {camera.position.set(...c.position); camera.lookAt(...c.target); renderer.render(scene,camera)}. No CDN, npm installs or undeclared assets. The native runtime does not build TS/R3F; use those dialects only when an explicit build profile is supplied.'},
    'blender': {'entrypoint': 'scene.py', 'initial': 'import bpy\n', 'extensions': ('.py',),
                'guidance': 'Write native Blender Python in scene.py (Blender 4.5.9). Local helper Python modules and declared assets are supported with relative paths from the workspace root. Only execute/render run bpy in its dedicated jail; the analysis shell has no bpy. Build the object in world coordinates; the backend supplies studio lighting, framing and camera, clears the initial scene, and saves a .blend. Use diffuse_color as well as shader nodes for materials. Render observations use the supplied camera/viewport. No external filesystem, processes or network.'},
}

DOMAINS['ascii'] = {
 'entrypoint':'result.txt', 'initial':'', 'dialect':'ascii', 'extensions':('.txt',),
 'guidance':'Write the complete ASCII drawing into result.txt using printable ASCII and LF only. Preserve spaces and line breaks; no tabs, ANSI codes or Unicode. Rendering uses the declared fixed monospace grid. Use execute/render to inspect the text drawing. Do not submit an image or a Python renderer instead of ASCII.'}
CHART_DIALECTS = {
 'python': {'entrypoint':'figure.py','initial':'import matplotlib.pyplot as plt\n','dialect':'python',
  'extensions':('.py','.json','.csv','.txt'),
  'guidance':'Write native Python/Matplotlib in figure.py. NumPy, SciPy, pandas, seaborn, sympy and networkx are provided in the chart runtime. Use the Agg backend; leave the final figure open or save it to output.png or output.pdf in the current directory. The trusted launcher captures open figures. Combine subplots into one figure matching the target. Only declared assets are available. Do not load or embed target pixels. Use execute/render, not the analysis shell, for target execution and rendering.'},
 'tikz': {'entrypoint':'figure.tex','initial':r'\documentclass[tikz,border=2pt]{standalone}'+'\n'+r'\begin{document}\begin{tikzpicture}\end{tikzpicture}\end{document}'+'\n','dialect':'tikz',
  'extensions':('.tex','.sty','.bib','.csv','.txt'),
  'guidance':'Write native TikZ/PGFPlots in figure.tex, preferably a complete standalone LaTeX document. The fixed runtime provides pdfLaTeX/XeLaTeX and common TeX Live drawing packages. Shell escape, external paths and package installation are disabled. Use declared local assets only; do not embed the target raster. Produce one figure/page; execute/render returns compile logs and the actual PDF/PNG.'}}
DOMAINS['chart'] = CHART_DIALECTS['python']
TASK_TYPES = tuple(DOMAINS)


def resolve_profile(config, task):
    overrides=config.get('task_profiles_by_modality',{}).get(task.input_modality,{})
    value=overrides.get(task.task_type,config['task_profiles'][task.task_type])
    if isinstance(value,dict):
        if task.output_dialect not in value: raise ValueError('No runtime for task dialect')
        return value[task.output_dialect]
    return value


NEMO_THREE = {**DOMAINS['threejs'], 'entrypoint':'result.js', 'initial':'// Build the target scene here.\n', 'dialect':'nemo_buildscene',
 'guidance':'Return a native result.js module exporting synchronous function buildScene({THREE,width,height,seed,helpers}) which returns {scene,camera}. Do not create a renderer, use DOM/network/imports, or embed reference pixels. The trusted host provides rendering. Standard geometry/materials and helpers.canvasTexture(width,height,paint) procedural textures are supported. The scene must contain visible volumetric 3D geometry. Call render with task_type=threejs to inspect it.'}

def domain(task_type, contract=None, dialect="native"):
    if task_type=='chart':
        if dialect not in CHART_DIALECTS: raise ValueError('chart requires python or tikz dialect')
        return CHART_DIALECTS[dialect]
    if task_type=='blender' and contract=='blender_5_0_1':
        return {**DOMAINS['blender'], 'guidance':DOMAINS['blender']['guidance'].replace('Blender 4.5.9','Blender 5.0.1')}
    if task_type=='threejs' and contract=='nemo_buildscene': return NEMO_THREE
    try:
        return DOMAINS[task_type]
    except KeyError:
        raise ValueError('Unsupported task_type: '+str(task_type)) from None

