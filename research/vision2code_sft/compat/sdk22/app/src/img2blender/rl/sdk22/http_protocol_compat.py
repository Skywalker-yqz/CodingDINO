"""Resolve the ErrorResponse module move without enabling legacy PPU behavior."""
import ast
import hashlib
import importlib
import inspect
import textwrap


def error_response_class():
    for module in ('vllm.entrypoints.serve.engine.protocol',
                   'vllm.entrypoints.openai.engine.protocol'):
        try:
            imported = importlib.import_module(module)
        except ModuleNotFoundError as exc:
            # Do not hide a missing dependency inside a module that does exist.
            if not module.startswith(exc.name):
                raise
            continue
        cls = imported.ErrorResponse
        assert 'error' in cls.model_fields
        return cls
    raise ImportError('No supported vLLM ErrorResponse schema')


def adapt_http_setup(original):
    source = textwrap.dedent(inspect.getsource(original))
    tree = ast.parse(source)
    changed = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == 'vllm.entrypoints.serve.engine.protocol':
            assert [(n.name, n.asname) for n in node.names] == [('ErrorResponse', None)]
            # Only this moved schema import is adapted. Renderer, image/token
            # preprocessing and the SDK22 numeric runtime remain unchanged.
            node.module = __name__  # Package-qualified after the standalone source port.
            changed += 1
    assert changed == 1, 'Re-audit changed upstream HTTP implementation'
    namespace = dict(original.__globals__)
    exec(compile(ast.fix_missing_locations(tree), __file__, 'exec'), namespace)
    adapted = namespace[original.__name__]
    adapted.compatibility_receipt = dict(
        source_sha256=hashlib.sha256(source.encode()).hexdigest(),
        changed_imports=changed, legacy_profile_unchanged=True)
    return adapted


# The schema is intentionally imported lazily from inside the actor method.
# Learner drivers only need portable actor class definitions.
def __getattr__(name):
    if name == 'ErrorResponse':
        return error_response_class()
    raise AttributeError(name)
