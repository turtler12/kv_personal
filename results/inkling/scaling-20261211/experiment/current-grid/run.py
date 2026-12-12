"""Fit key and value gains for compact-grid-v4 on frozen document cohorts."""
import hashlib
import json
import time
from pathlib import Path
import torch
from scripts.inkling_grid_readout_fit import prepare, load
from scripts.inkling_query_grounded_fit import attention, query_data

ROOT=Path('/home/ubuntu/inkling-reading-capture-20261210-v4/captures')
PARENT=Path('/home/ubuntu/inkling-global-student-20261210/compact-grid-v4')
OUT=Path('/home/ubuntu/inkling-grid-scaling-20261211')
SCALES=[0.8,0.9,0.95,1.,1.05,1.1,1.2,1.3]


def read(p):return json.loads(p.read_text())
def sha(p):
    d=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):d.update(b)
    return d.hexdigest()
def write(name,value):
    temp=OUT/(name+'.tmp');temp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');temp.replace(OUT/name)


def examples(doc,w,checked):
    dense,a,ix,phi,source=prepare(ROOT,doc,w['projection'],checked)
    n,h=dense['prefix_length'],dense['head_length']
    suffix=len(dense['y'])-n
    shifted=torch.arange(len(a)+suffix)+n-len(a)
    original=torch.arange(len(dense['y']))
    for ref in doc['query_shards']:
        state=load(ROOT,ref,checked);rank=state['rank']
        assert state['input_ids_sha256'] in (None,dense['prompt_sha256'])
        for bank in range(8):
            cell=bank*8+rank
            actual=dense['y'][:,2*bank:2*bank+2,rank*128:(rank+1)*128].float()
            native=state['visits'][6*bank+5]
            ids=torch.linspace(0,len(native['positions'])-1,min(8,len(native['positions']))).round().long().unique()
            q,bias,sinks,target=query_data(native,shifted,ids)
            _,original_bias,_,_=query_data(native,original,ids)
            teacher,oracle=attention(q,actual[:,0],actual[:,1],original_bias,sinks)
            oracle_error=float((oracle-target).square().sum()/target.square().sum().clamp_min(1e-6))
            assert oracle_error < .006, (doc['id'],bank,rank,oracle_error)
            probability=teacher.exp()
            pooled=torch.zeros(*probability.shape[:-1],len(a)+suffix+1)
            pooled.scatter_add_(-1,ix.expand(*probability.shape[:-1],-1),probability[...,:n])
            pooled[...,len(a):]=probability[...,n:]
            src=source[cell].float()
            k=torch.cat([src[:,0],actual[n:,0]])
            v=torch.cat([src[:,1],actual[n:,1]])
            k[h:len(a)]=(k[h:len(a)]+phi[cell,h:]@w['key'][cell].float()).bfloat16().float()
            v[h:len(a)]=(v[h:len(a)]+phi[cell,h:]@w['value'][cell].float()).bfloat16().float()
            yield bank,rank,q,bias,sinks,target,pooled,k,v,h,len(a),oracle_error


def kl(teacher,logp):
    live=teacher>0
    return float((teacher[live]*(teacher[live].log()-logp[live])).sum()/teacher.shape[0]/teacher.shape[1])


def scaled(x,lo,hi,gain):
    y=x.clone();y[lo:hi]=(y[lo:hi]*gain).bfloat16().float();return y


def main():
    started=time.time();torch.set_num_threads(6)
    m=read(ROOT/'manifest.json');index=read(PARENT/'index.json')
    assert index['selected']['key_fraction']==0 and index['selected']['value_fraction']==1
    assert sha(PARENT/'weights.pt')==index['weights_sha256']
    w=torch.load(PARENT/'weights.pt',weights_only=True,map_location='cpu')
    assert w['key'].count_nonzero()==0
    select=lambda split,count: sorted([d for d in m['docs'] if d['split']==split],key=lambda d:hashlib.sha256(d['id'].encode()).hexdigest())[:count]
    fit=select('fit',8);test=select('calibration',12)
    assert len(fit)==8 and len(test)==12
    assert {d['context_sha256'] for d in fit}.isdisjoint(d['context_sha256'] for d in test)
    write('protocol.json',dict(parent_index_sha256=sha(PARENT/'index.json'),manifest_sha256=sha(ROOT/'manifest.json'),fit_ids=[d['id'] for d in fit],test_ids=[d['id'] for d in test],key_scales=SCALES,query_positions_per_head=8,scope='Eight global visits, all KV heads, actual native Small query heads and full causal keys. Parent uses native compact Small K and Mini-conditioned V correction. Whole vector scales affect compact interior only.',test_status='Held out from new scalar fit. These calibration documents helped select the frozen parent and were previously examined.',value_fit='One scalar per bank/head, equal-document/output-normalized least squares with 1% ridge toward 1 and clamp [0.5,1.5]. Fit with baseline keys; reuse same value gains in both arms.'))
    checked=set();key_losses=torch.zeros(8,len(SCALES),dtype=torch.double)
    vv=torch.zeros(8,8,dtype=torch.double);vy=vv.clone();fit_rows=[]
    for i,doc in enumerate(fit):
        for bank,rank,q,bias,sinks,target,teacher,k,v,lo,hi,oracle_error in examples(doc,w,checked):
            logs=[]
            for j,gain in enumerate(SCALES):
                lp,out=attention(q,scaled(k,lo,hi,gain),v,bias,sinks)
                loss=kl(teacher,lp);key_losses[bank,j]+=loss/8/len(fit);logs.append(loss)
                if gain==1:
                    weights=lp[...,lo:hi].exp()
                    contribution=torch.einsum('qht,td->qhd',weights,v[lo:hi])
                    residual=target-(out-contribution)
                    energy=target.square().sum(-1,keepdim=True).clamp_min(1e-4)
                    vv[bank,rank]+=(contribution.square()/energy).sum(-1).mean().double()/len(fit)
                    vy[bank,rank]+=(contribution*residual/energy).sum(-1).mean().double()/len(fit)
            fit_rows.append(dict(uid=doc['id'],bank=bank,head=rank,attention_kl_by_scale=logs,oracle_nmse=oracle_error))
        print('fit',i+1,doc['id'],round(time.time()-started,1),flush=True)
        write('status.json',dict(stage='fit',done=i+1,total=len(fit)))
    selected=[SCALES[int(row.argmin())] for row in key_losses]
    value_gains=((vy+.01*vv)/(1.01*vv).clamp_min(1e-12)).clamp(.5,1.5)
    gains=dict(key=selected,value=value_gains.tolist(),key_calibration_kl=key_losses.tolist())
    write('gains.json',gains);write('fit-rows.json',fit_rows)
    rows=[]
    for i,doc in enumerate(test):
        for bank,rank,q,bias,sinks,target,teacher,k,v,lo,hi,oracle_error in examples(doc,w,checked):
            ks=scaled(k,lo,hi,selected[bank]);vs=scaled(v,lo,hi,float(value_gains[bank,rank]))
            scores={}
            for name,keys,values in [('baseline',k,v),('keys',ks,v),('values',k,vs),('both',ks,vs)]:
                lp,out=attention(q,keys,values,bias,sinks)
                scores[name]=dict(kl=kl(teacher,lp),readout_nmse=float(((out-target).square().sum(-1)/target.square().sum(-1).clamp_min(1e-4)).mean()))
            assert scores['baseline']['kl']==scores['values']['kl'] and scores['keys']['kl']==scores['both']['kl']
            rows.append(dict(uid=doc['id'],bank=bank,head=rank,oracle_nmse=oracle_error,scores=scores))
        print('test',i+1,doc['id'],round(time.time()-started,1),flush=True)
        write('test-rows.json',rows);write('status.json',dict(stage='test',done=i+1,total=len(test)))
    bydoc=[]
    for doc in test:
        subset=[r for r in rows if r['uid']==doc['id']];assert len(subset)==64
        bydoc.append(dict(uid=doc['id'],scores={name:{metric:sum(r['scores'][name][metric] for r in subset)/64 for metric in ['kl','readout_nmse']} for name in ['baseline','keys','values','both']}))
    summary=dict(complete=True,n_fit=8,n_test=12,elapsed_seconds=time.time()-started,gains=gains,oracle_max_nmse=max(r['oracle_nmse'] for r in fit_rows+rows),mean={name:{metric:sum(r['scores'][name][metric] for r in bydoc)/len(bydoc) for metric in ['kl','readout_nmse']} for name in ['baseline','keys','values','both']},paired={name:dict(wins=sum(r['scores'][name]['readout_nmse']<r['scores']['baseline']['readout_nmse'] for r in bydoc),losses=sum(r['scores'][name]['readout_nmse']>r['scores']['baseline']['readout_nmse'] for r in bydoc)) for name in ['keys','values','both']})
    write('per-document.json',bydoc);write('summary.json',summary);write('status.json',dict(stage='complete',done=12,total=12));print(summary,flush=True)

if __name__=='__main__':
    with torch.inference_mode():main()
