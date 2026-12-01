"""Translate only explicit equivalent defaults across vLLM argument schemas."""
import dataclasses

def normalize_engine_kwargs(kwargs, args_class=None):
 if args_class is None:
  from vllm.engine.arg_utils import AsyncEngineArgs
  args_class=AsyncEngineArgs
 fields={f.name for f in dataclasses.fields(args_class)}
 result=dict(kwargs);mapped=[]
 # NeMo mainline adds this vLLM >=0.28 selector. The qualified 0.27
 # processor already performs rescale/normalize on CPU in float32; there is
 # no device-normalization option. Never drop a request for device math.
 if 'mm_device_do_normalize' in result and 'mm_device_do_normalize' not in fields:
  if result.pop('mm_device_do_normalize') is not False:
   raise ValueError('This runtime cannot honor device image normalization')
  mapped.append({'key':'mm_device_do_normalize','value':False,'equivalent_runtime_behavior':'CPU HF image normalization, same pixel tensor checked against learner'})
 unknown=set(result)-fields
 if unknown:raise TypeError('Unsupported engine arguments with no declared semantic mapping: '+', '.join(sorted(unknown)))
 return result,mapped
