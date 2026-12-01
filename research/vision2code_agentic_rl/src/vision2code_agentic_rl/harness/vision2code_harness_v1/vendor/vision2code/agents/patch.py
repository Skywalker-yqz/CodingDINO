"""Transactional Codex patch parser. No filesystem writes occur while parsing."""
from .domains import validate


def apply(files, patch, task_type='svg', validate_result=True):
    lines = patch.splitlines(keepends=True)
    if not lines or lines[0].strip() != '*** Begin Patch' or lines[-1].strip() != '*** End Patch':
        raise ValueError('Complete Begin/End Patch envelope required; no changes applied')
    result = dict(files); i = 1
    while i < len(lines)-1:
        header = lines[i].rstrip('\r\n'); i += 1
        if header.startswith('*** Add File: '):
            path = header[14:]; content = []
            if path in result: raise ValueError('Add File already exists')
            while i < len(lines)-1 and not lines[i].startswith('*** '):
                if not lines[i].startswith('+'): raise ValueError('Add File lines require +')
                content.append(lines[i][1:]); i += 1
            result[path] = ''.join(content)
        elif header.startswith('*** Delete File: '):
            path = header[17:]
            if path not in result: raise ValueError('Delete File does not exist')
            del result[path]
        elif header.startswith('*** Update File: '):
            path = header[17:]
            if path not in result: raise ValueError('Update File does not exist')
            text = result[path]
            while i < len(lines)-1 and not lines[i].startswith('*** '):
                if not lines[i].startswith('@@'): raise ValueError('Update hunk requires @@')
                i += 1; old = []; new = []
                while i < len(lines)-1 and not lines[i].startswith(('@@','*** ')):
                    line = lines[i]; i += 1
                    if line.startswith(' '): old.append(line[1:]); new.append(line[1:])
                    elif line.startswith('-'): old.append(line[1:])
                    elif line.startswith('+'): new.append(line[1:])
                    elif line.strip() == '\\ No newline at end of file':
                        if old: old[-1] = old[-1].rstrip('\r\n')
                        if new: new[-1] = new[-1].rstrip('\r\n')
                    else: raise ValueError('Invalid patch line prefix')
                before, after = ''.join(old), ''.join(new)
                # Contextual patches may end at the source's final unterminated line.
                if before and text.count(before) == 0 and before.endswith('\n') and text.endswith(before[:-1]):
                    before = before[:-1]; after = after.removesuffix('\n')
                if not before or text.count(before) != 1: raise ValueError('Hunk must match exactly once; no changes applied')
                text = text.replace(before, after, 1)
            result[path] = text
        else: raise ValueError('Expected Add, Update or Delete File')
    from ..core.types import safe_relative
    for path in result: safe_relative(path)
    return validate(result, task_type) if validate_result else result
