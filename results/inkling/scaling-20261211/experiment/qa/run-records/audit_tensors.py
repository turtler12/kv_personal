"""Check every stored scaled tensor against the frozen scalar formula and baseline."""
from pathlib import Path
import torch
from scripts.inkling_official_inventory import read, save

torch.set_num_threads(2)
root=Path('/experiment')
plan=read(root/'plan.json')
base=read(root/'baseline/mapping.json')
scales=read(root/'scales.json')
vector=read(root/'qa-vector-gains.json')['gains']
rows=[]
for name,ks,vs in [('key-scaled',True,False),('value-scaled',False,True),('both-scaled',True,True),('vector-fit',True,True)]:
    mapping=read(root/name/'mapping.json')
    checked=0;changed=0
    for job in plan['items']:
        uid=job['uid'];h=job['boundary']['native_head_tokens']
        for rank in range(8):
            a=torch.load(root/'baseline/small'/(base['items'][uid]['artifact']+f'.rank{rank}.pt'),weights_only=True,mmap=True)
            b=torch.load(root/name/'small'/(mapping['items'][uid]['artifact']+f'.rank{rank}.pt'),weights_only=True,mmap=True)
            assert a['identity']==b['identity'] and a['prefix_sha256']==b['prefix_sha256']
            for spec,old,new in zip(a['snapshot']['signature'],a['snapshot']['states'],b['snapshot']['states'],strict=True):
                assert old['kv_start']==new['kv_start'] and old['conv_start']==new['conv_start']
                for state,tensor in old['groups'].items():
                    expected=tensor
                    enabled=(state=='cached_k' and ks) or (state=='cached_v' and vs)
                    if (spec['visit']+1)%6==0 and enabled:
                        visit=str(spec['visit']+1)
                        if name=='vector-fit':gain=vector[visit]['k' if state=='cached_k' else 'v'][rank]
                        else:gain=scales['key'][visit] if state=='cached_k' else scales['value'][visit][rank]
                        expected=tensor.clone()
                        expected[h:]=(tensor[h:].float()*gain).bfloat16()
                        assert torch.equal(tensor[:h],new['groups'][state][:h])
                        changed+=int(torch.count_nonzero(new['groups'][state]!=tensor))
                    assert torch.equal(expected,new['groups'][state]),(name,uid,rank,spec['visit'],state)
                    checked+=1
    rows.append(dict(variant=name,tensors_verified=checked,changed_coordinates=changed,all_equal_to_declared_formula=True))
    print(rows[-1],flush=True)
save(root/'tensor-formula-audit.json',rows)
