import os
os.environ['CUDA_VISIBLE_DEVICES']=''
import signal
signal.alarm(120)
import json, hashlib, collections
from pathlib import Path
import torch
torch.set_num_threads(2)
p=Path('/home/ubuntu/qwen-ministral-long-context-20261007/runs/rotary-precision-v001-lily-gpu-20261014T193246783296Z')
r=p/'result'
sha=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
supervisor=json.loads((p/'supervisor-status.json').read_text())
assert supervisor['stage']=='completed' and supervisor['returncode']==0
results={policy:json.loads((r/policy/'child-result.json').read_text()) for policy in ('high','highest')}
fields=('frequencies_fp32','cos_bf16','sin_bf16','inv_freq','original_inv_freq')
count=collections.Counter();hashes={};index={}
for policy,v in results.items():
 assert v['status']=='complete' and v['policy']==policy and v['cuda_device']=='cuda:1'
 assert v['precision_runtime_before']==v['precision_runtime_after']
 assert v['precision_runtime_before']['environment']['NVIDIA_TF32_OVERRIDE'] is None
 assert v['precision_runtime_before']['environment']['TORCH_ALLOW_TF32_CUBLAS_OVERRIDE'] is None
 assert v['precision_runtime_before']['cuda_matmul_allow_tf32']==(policy=='high')
 assert len(v['records'])==48
 assert v['max_cuda_allocated_bytes']<=1024**3
 for row in v['records']:
  key=(policy,row['arm'],row['repeat'],row['segment']);assert key not in index
  index[key]=row
  f=r/policy/row['path'];assert f.is_file() and not f.is_symlink()
  assert sha(f)==row['sha256'];hashes[str(f.relative_to(p))]=row['sha256']
  count['artifact_hashes']+=1

def load(key):
 row=index[key];return torch.load(r/key[0]/row['path'],weights_only=True,map_location='cpu')

def eq(a,b):
 assert a.dtype==b.dtype and a.shape==b.shape and torch.equal(a,b)
 count['tensor_equalities']+=1

for key,row in index.items():
 value=load(key)
 expected=torch.arange(row['start'],row['end']).unsqueeze(0)
 eq(value['positions'],expected)
 for f in fields:assert bool(torch.isfinite(value[f]).all())
 assert value['cos_bf16'].dtype==value['sin_bf16'].dtype==torch.bfloat16
 assert value['frequencies_fp32'].dtype==torch.float32
 assert value['inv_freq'].dtype==(torch.float32 if key[1]=='constructor' else torch.bfloat16)
 eq(value['inv_freq'],value['original_inv_freq'])
 # Independent K=1 frequency product from recorded source operands, without the worker helper.
 frequency=(value['inv_freq'].float()[None,None,:]*expected.float()[:,:,None])
 eq(value['frequencies_fp32'],frequency)
 count['cpu_operand_recomputations']+=1
 if key[3] in ('prefix','suffix'):
  reference=load((key[0],key[1],key[2],'full'))
  for f in fields[:3]:eq(reference[f][:,row['start']:row['end']],value[f])
  count['full_split_records']+=1
  del reference
 if key[2]==1:
  reference=load((key[0],key[1],0,key[3]))
  for f in fields:eq(reference[f],value[f])
  count['repeat_records']+=1
  del reference
 if key[0]=='highest':
  reference=load(('high',key[1],key[2],key[3]))
  for f in fields:eq(reference[f],value[f])
  count['cross_policy_records']+=1
  del reference
 del value
assert not torch.cuda.is_initialized()
manifest=json.loads((r/'result.json').read_text())
assert len(manifest['comparisons'])==208 and manifest['all_tested_tensors_equal']
actual_bytes=sum(x.stat().st_size for x in r.rglob('*') if x.is_file())
assert actual_bytes<=512*1024**2
print(json.dumps(dict(status='complete',attempt=p.name,independent_tensor_audit_passed=True,counts=dict(count),actual_artifact_bytes=actual_bytes,artifact_sha256=hashes,source_result_sha256=sha(r/'result.json'),source_supervisor_sha256=sha(p/'supervisor-status.json'),cuda_initialized=False,scientific_transfer_success=False,native_gate_pass_claimed=False,interpretation='All tested positional frequency/trig tensor comparisons are exact. This closes only this rotary-policy hypothesis, not the unresolved full-model reconstruction mismatch.')))
