"""Cheap non-executing checks; no source rewriting or design complexity rules."""
import ast
import re
from html.parser import HTMLParser


def check(task_type,source,dialect="native"):
    if not source.strip():return 'empty_source'
    if '\x00' in source or source.count('\ufffd')>max(8,len(source)//100):return 'corrupt_text'
    secrets=[r'-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----',
             r'\bsk-[A-Za-z0-9_-]{25,}\b',r'\bAKIA[A-Z0-9]{16}\b']
    if any(re.search(p,source) for p in secrets):return 'potential_sensitive_credential'
    if task_type=='ascii':
        from .runtime.text_grid import validate_text
        try:validate_text(source)
        except ValueError as e:return str(e)
    if task_type=='blender' or (task_type=='chart' and dialect=='python'):
        try:ast.parse(source)
        except SyntaxError:return 'python_syntax_error'
    if task_type in ('html','threejs') and re.match(r'\s*(?:<\?xml[^>]*>\s*)?<svg(?:\s|>)',source,re.I):
        return 'svg_only_is_not_html'
    if task_type=='svg':
        from defusedxml import ElementTree as ET
        try:
            root=ET.fromstring(source,forbid_dtd=True,forbid_entities=True,forbid_external=True)
            if root.tag.split('}')[-1].lower()!='svg':return 'not_svg'
        except Exception:return 'unsafe_or_invalid_svg_xml'
    return None
