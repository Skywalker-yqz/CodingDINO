"""Explicit interpreter support for Ray runtimes predating native py_executable."""
import os
from ray._private.runtime_env.plugin import RuntimeEnvPlugin
class InterpreterPlugin(RuntimeEnvPlugin):
    name='py_executable'
    @staticmethod
    def validate(runtime_env_dict):
        value=runtime_env_dict.get('py_executable')
        if value is not None and (not isinstance(value,str) or not os.path.isabs(value) or not os.access(value,os.X_OK)):
            raise ValueError('py_executable must be an existing absolute executable')
    def modify_context(self,uris,runtime_env,context,logger):
        self.validate(runtime_env)
        context.py_executable=runtime_env['py_executable']
