"""Native workspace policies; execution and observations still use one Harness API."""
import ast
import json
from pathlib import PurePosixPath

from defusedxml import ElementTree

from ..core.types import safe_relative


from ..task_registry import DOMAINS, NEMO_THREE, domain


def validate(files, task_type='svg', dialect='native'):
    """Mechanical checks only; a syntactically valid file is not quality acceptance."""
    spec = domain(task_type, dialect=dialect)
    if not files or len(files) > 128:
        raise ValueError('Expected 1-128 source files; no changes applied')
    total = 0
    for path, source in files.items():
        safe_relative(path)
        if any(p.startswith('.') for p in PurePosixPath(path).parts):
            raise ValueError('Hidden workspace source paths are not allowed')
        suffix = PurePosixPath(path).suffix.lower()
        if suffix not in spec['extensions'] or (task_type == 'svg' and '/' in path):
            raise ValueError('Unsupported native source path for '+task_type+': '+path)
        size = len(source.encode('utf-8')); total += size
        if size > 2_000_000 or total > 2_000_000:
            raise ValueError('Source byte limit exceeded')
        if suffix == '.svg':
            try:
                node = ElementTree.fromstring(source, forbid_dtd=True, forbid_entities=True, forbid_external=True)
            except ElementTree.ParseError as exc:
                line, column = exc.position
                lines = source.splitlines()
                excerpt = lines[line - 1][max(0, column - 100):column + 100] if 0 < line <= len(lines) else ''
                raise ValueError(
                    f'{path}: invalid SVG XML at line {line}, column {column}: {exc}. '
                    f'Rejected source near the error: {json.dumps(excerpt, ensure_ascii=False)}. '
                    'No source changes applied. Fix this syntax in the generated SVG; '
                    'escape literal & and < in text as &amp; and &lt;, and quote attributes. '
                    'Unicode letters and superscripts are valid XML text.'
                ) from exc
            if node.tag.split('}')[-1] != 'svg':
                raise ValueError('SVG root required')
        elif suffix == '.py':
            ast.parse(source, filename=path)
        elif suffix == '.json':
            json.loads(source)
    return files
