import os
"""Explicit, hash-checked infrastructure recovery overlay; original receipts remain immutable."""
from pathlib import Path
import json,hashlib
MANIFEST=Path(os.environ['V2C_RECOVERY_OVERRIDES']) if os.environ.get('V2C_RECOVERY_OVERRIDES') else Path('/nonexistent/vision2code-recovery-overrides.json')
def verified_request_timeout(original, receipt, entry):
 if entry.get('classification')!='verified_request_timeout_1800':return False
 episode=receipt.get('episode',{})
 if receipt['score']['status']!='not_submitted' or episode.get('failure')!='wall_timeout' or episode.get('submitted_ref'):return False
 harness=original.parents[3]/'harness.json';events=original.parent/'episode/events.jsonl'
 for path,key in [(harness,'harness_sha256'),(events,'events_sha256')]:
  if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest()!=entry.get(key):return False
 if json.loads(harness.read_text()).get('wall_seconds') is not None:return False
 history=events.read_text().splitlines()
 if not history or json.loads(history[-1]).get('source')!='environment':return False
 timings=episode.get('timings',{})
 measured=timings.get('model_seconds',0)+sum(timings.get('tool_seconds',{}).values())+timings.get('completion_trace_seconds',0)+timings.get('feedback_seconds',0)
 return 1790<episode.get('elapsed_seconds',0)-measured<1850

def resolve_receipt(original, *, manifest=None):
 original=Path(original)
 selected=Path(manifest) if manifest is not None else MANIFEST
 if not selected.exists():return original,None
 mapping=json.loads(selected.read_text());entry=mapping.get(str(original.resolve()))
 if entry is None:return original,None
 replacement=Path(entry['replacement'])
 for p,key in [(original,'original_sha256'),(replacement,'replacement_sha256')]:
  if hashlib.sha256(p.read_bytes()).hexdigest()!=entry[key]:raise ValueError(f'Recovery receipt changed: {p}')
 old=json.loads(original.read_text());new=json.loads(replacement.read_text())
 if old['score']['status']!='infrastructure_error' and not verified_request_timeout(original,old,entry):raise ValueError('Recovery overlay is limited to infrastructure errors')
 for key in ('sample_id','benchmark','original_id','input_sha256','user_prompt_sha256'):
  if old[key]!=new[key]:raise ValueError(f'Recovery identity mismatch: {key}')
 if new['score']['status'] not in ('scored','not_submitted') or not new.get('episode'):raise ValueError('Recovery requires a terminal evaluated episode, including model-quality failures')
 if (new['score']['status']=='scored') != bool(new['episode'].get('submitted_ref')):raise ValueError('Recovery status/submission mismatch')
 if entry.get('classification')=='verified_generated_code_nonterminating_loop':
  proof_path=Path(entry['proof'])
  if hashlib.sha256(proof_path.read_bytes()).hexdigest()!=entry['proof_sha256']:raise ValueError('Candidate classification proof changed')
  proof=json.loads(proof_path.read_text())
  if proof['original_sha256']!=entry['original_sha256'] or not proof['passed']:raise ValueError('Candidate classification identity mismatch')
  if old['episode']!=new['episode'] or new['score']['status']!='not_submitted':raise ValueError('Classification must preserve the unsuccessful episode')
  blob=proof['code_blob'];code=original.parent/'store/objects'/blob['sha256'][:2]/blob['sha256'];data=code.read_bytes()
  if len(data)!=blob['size'] or hashlib.sha256(data).hexdigest()!=blob['sha256']:raise ValueError('Candidate code proof changed')
  events=original.parent/'episode/events.jsonl'
  if hashlib.sha256(events.read_bytes()).hexdigest()!=proof['events_sha256']:raise ValueError('Candidate trajectory changed')
 return replacement,entry
