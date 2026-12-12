"""Frozen original-ridge scalar ablation on deterministic fixed-tail requests."""
import copy
import json
import os
import shutil
from pathlib import Path
import sys

import torch
from kvt_vllm import inkling_pilot as pilot
from kvt_vllm.inkling_map import save_translated
from kvt_vllm.inkling_transfer import digest, file_digest, load_rank
from scripts.inkling_official_inventory import read, save
from scripts.inkling_dev_decoder_queue import stage
from types import SimpleNamespace

ROOT = Path('/experiment')
OLD = Path('/home/ubuntu/fixed-tail-20261209')
torch.set_num_threads(4)

def prepare():
    source = OLD / 'work/tail-1024/plan.json'
    plan = read(source)
    pilot.check_plan(plan)
    keep = ('arc_chat@off:', 'locomo@off:', 'longbench2_chat@off:',
            'quality_chat@off:', 'ruler@off:', 'zebralogic@off:')
    jobs = [j for j in plan['items'] if j['uid'].startswith(keep)]
    assert len(jobs) == 6
    body = {k:v for k,v in plan.items() if k != 'plan_sha256'}
    body['items'] = jobs
    body['quality']['ledger']['items'] = [j['boundary'] for j in jobs]
    body['parent_plan_sha256'] = plan['plan_sha256']
    body['scope'] = 'Six previously examined development prompts, fixed opening/tail, original ridge scalar ablation'
    plan = pilot.freeze_plan(body)
    save(ROOT/'plan.json',plan)
    base = ROOT/'baseline'
    save(base/'plan.json',plan)
    if not (base/'mini').exists():
        (base/'mini').symlink_to(OLD/'work/tail-1024/mini',target_is_directory=True)
    (base/'small').mkdir(exist_ok=True)
    wanted = {'engine.json'}
    for j in jobs:
        wanted.update(q.name for q in (OLD/'receiver').glob(j['head_artifact']+'.rank*'))
    for name in wanted:
        shutil.copy2(OLD/'receiver'/name,base/'small'/name)
    save(ROOT/'provenance.json',dict(source_plan=str(source),source_sha256=file_digest(source),
        checkpoint='/home/ubuntu/inkling-day1/logs/inkling-day1-train-20261207T2140Z/ridge',
        checkpoint_index_sha256=file_digest(Path('/ridge/index.json')),
        selected_uids=[j['uid'] for j in jobs],selection='Six tasks with retained captures; choice made before new answers',
        policy=plan['repair_policy'],selector=False,scale_source=read(ROOT/'scales.json'),
        scale_application='Only mapped global KV rows after original native opening, FP32 multiply on archived BF16 output then round BF16. Local and convolution states cloned exactly.'))

def scale_and_stage():
    plan=read(ROOT/'plan.json')
    src=ROOT/'baseline'
    parent=read(src/'mapping.json')
    scales=read(ROOT/'scales.json')
    save(src/'variant.json',dict(name='baseline',deployable=True,oracle_only=False))
    cases=[dict(name='native-small',kind='native-full',plan=str(ROOT/'plan.json'),plan_sha256=plan['plan_sha256'])]
    cases.append(dict(name='baseline',kind='mapped',plan=str(src/'plan.json'),plan_sha256=plan['plan_sha256'],variant=str(src),receiver=str(src/'small')))
    for variant,ks,vs in [('key-scaled',True,False),('value-scaled',False,True),('both-scaled',True,True),('vector-fit',True,True)]:
        out=ROOT/variant
        save(out/'plan.json',plan)
        used_scales=read(ROOT/'qa-vector-gains.json') if variant=='vector-fit' else scales
        save(out/'variant.json',dict(name=variant,deployable=True,oracle_only=False,key_scaling=ks,value_scaling=vs,scales=used_scales))
        mapping=dict(plan_sha256=plan['plan_sha256'],mapper_digest=digest([parent['mapper_digest'],used_scales,variant,ks,vs]),items={})
        proof=[]
        for job in plan['items']:
            row=parent['items'][job['uid']]
            h=job['boundary']['native_head_tokens']
            envelopes=[]
            for receipt in row['rank_receipts']:
                snapshot=load_rank(src/'small',row['artifact'],receipt)
                rank=snapshot['rank']
                changed=0
                for spec,state in zip(snapshot['signature'],snapshot['states'],strict=True):
                    if (spec['visit']+1)%6:continue
                    assert spec['heads']==1 and state['kv_start']==0
                    for group,enabled,key in [('cached_k',ks,'key'),('cached_v',vs,'value')]:
                        original=state['groups'][group]
                        if enabled:
                            if variant == 'vector-fit':
                                vector_gains=read(ROOT/'qa-vector-gains.json')
                                gain=vector_gains['gains'][str(spec['visit']+1)]['k' if key=='key' else 'v'][rank]
                            else:
                                gain=scales[key][str(spec['visit']+1)]
                                if key=='value':gain=gain[rank]
                            value=original.clone()
                            value[h:]=(value[h:].float()*gain).bfloat16()
                            assert torch.equal(value[:h],original[:h])
                            assert torch.isfinite(value).all()
                            state['groups'][group]=value
                            changed+=int(torch.count_nonzero(value!=original))
                envelopes.append(dict(snapshot=snapshot,identity=receipt['identity'],prefix_sha256=receipt['prefix_sha256']))
                proof.append(dict(uid=job['uid'],rank=rank,changed_coordinates=changed))
            artifact='scale-'+digest([mapping['mapper_digest'],job['uid']])
            translation=copy.deepcopy(row['translation'])
            translation.update(parent_mapper_sha256=translation['mapper_sha256'],mapper_sha256=mapping['mapper_digest'],scalar_variant=variant)
            mapping['items'][job['uid']]=dict(artifact=artifact,parent_artifact=row['artifact'],translation=translation,**save_translated(out/'small',artifact,envelopes))
            save(out/'mapping.json',mapping)
            print(variant,job['uid'],flush=True)
        save(out/'tensor-audit.json',proof)
        cases.append(dict(name=variant,kind='mapped',plan=str(out/'plan.json'),plan_sha256=plan['plan_sha256'],variant=str(out),receiver=str(out/'small')))
    save(ROOT/'queue-config.json',dict(cases=cases))
    stage(SimpleNamespace(config=ROOT/'queue-config.json',output=ROOT/'queue'))
    print('All cases staged',flush=True)

if __name__=='__main__':
    (prepare if sys.argv[1]=='prepare' else scale_and_stage)()
