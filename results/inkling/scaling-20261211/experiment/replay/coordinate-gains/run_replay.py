"""Replay frozen scalar variants against native queries on six archived documents."""
import argparse
import ast
import hashlib
import json
import math
import statistics
import time
from pathlib import Path

import numpy as np
import torch


def read(path):
    return json.loads(path.read_text())


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def functions(path, names, namespace):
    nodes = [node for node in ast.parse(path.read_text()).body
             if isinstance(node, ast.FunctionDef) and node.name in names]
    assert {node.name for node in nodes} == names
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), 'exec'), namespace)


def write(path, data):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def evaluate(q, bias, sinks, k, v, teacher_lp, teacher_output):
    scores = torch.einsum('bqhd,bkhd->bhqk', q, k) / math.sqrt(k.shape[-1]) + bias
    lp = torch.cat([scores, sinks.permute(0, 2, 1).unsqueeze(-1)], -1).log_softmax(-1)
    out = torch.einsum('bhqk,bkhd->bqhd', lp[..., :-1].exp(), v)
    delta = (out - teacher_output).square()
    energy = teacher_output.square()
    valid = teacher_lp.isfinite()
    kl = (teacher_lp.exp() * (teacher_lp.masked_fill(~valid, 0) - lp.masked_fill(~valid, 0))).sum(-1)
    per_query_error = delta.sum(-1) / energy.sum(-1).clamp_min(1e-5)
    metrics = dict(
        attention_kl=float(kl.mean()),
        readout_relative_mse=float(delta.mean() / energy.mean().clamp_min(1e-5)),
        readout_per_query_relative_mse=float(per_query_error.mean()),
        top_token_agreement=float((teacher_lp[..., :-1].argmax(-1) == lp[..., :-1].argmax(-1)).float().mean()),
        sink_mass=float(lp[..., -1].exp().mean()),
    )
    assert all(math.isfinite(v) for v in metrics.values())
    return metrics, lp, out


def main(args):
    torch.set_num_threads(6)
    torch.set_float32_matmul_precision('highest')
    args.output.mkdir(parents=True, exist_ok=True)
    namespace = dict(torch=torch, hashlib=hashlib, read=read, digest=digest)
    ridge_code = args.code / 'scripts/inkling_ridge_fit.py'
    query_code = args.code / 'scripts/inkling_plato_queries.py'
    functions(ridge_code, {'aligned_rows', 'load_shard', 'file_identity', 'file_digest', 'require', 'indices'}, namespace)
    functions(query_code, {'load_probe'}, namespace)
    load, align, load_probe, sha = [namespace[k] for k in ('load_shard', 'aligned_rows', 'load_probe', 'file_digest')]
    manifest = read(args.features / 'features.json')
    index = read(args.ridge / 'index.json')
    frozen = read(args.scales)
    docs = [d for d in manifest['documents'] if d.get('shared')]
    assert len(docs) == 6 and all(d['split'] == 'selection' for d in docs)
    assert sha(args.ridge / 'index.json') == '485065f8099b4abf9582553f2a25f38e1f4af20c69e90f548d2d57f596ff4b80'
    checked = {}
    shared = {d['id']: load(args.features, d['shared'], checked) for d in docs}
    query_files = []
    for d in docs:
        stem = digest(d['id'])
        query_files.extend(dict(path=str(p), sha256=sha(p)) for p in [args.queries / (stem+'.json'), *[args.queries/(stem+f'.rank{r}.pt') for r in range(8)]])
    provenance = dict(
        format='inkling-crossfit-coordinate-scalar-replay-v1', selector=False, device='cpu',
        original_ridge_index_sha256=sha(args.ridge / 'index.json'),
        feature_manifest_sha256=sha(args.features/'features.json'), scales=frozen,
        code_sha256={str(p):sha(p) for p in [ridge_code, query_code, Path(__file__)]},
        source_queries=query_files, documents=[d['id'] for d in docs],
        scope='Eight global visits; native Small saved queries against all sampled causal prefix keys; native learned relative biases and sink. Same six previously examined selection documents.',
        arithmetic='K and V = BF16(BF16(FP32 ridge output) * per-head coordinate-MSE gain fitted on five other documents). Identity uses original BF16 ridge outputs.',
        metrics='readout_relative_mse pools all coordinates per document/visit; readout_per_query_relative_mse first divides each query/head squared residual sum by native energy, floored at 1e-5, then averages. Summary gives equal document and visit weight.',
    )
    write(args.output/'protocol.json', provenance)
    rows = []
    started = time.time()
    with torch.inference_mode():
        for visit in range(5, 48, 6):
            weights = {}
            specs = {}
            for state in ['cached_k', 'cached_v']:
                spec = next(s for s in manifest['maps'] if s['target_visit'] == visit and s['state'] == state)
                specs[state] = spec
                weights[state] = load(args.ridge, index['maps'][spec['id']], checked)['W'].float()
            for doc in docs:
                uid = doc['id']
                scale = frozen['document_scales'][uid][str(visit+1)]
                kscale = torch.tensor(scale['key']).reshape(1,1,8,1)
                vscale = torch.tensor(scale['value']).reshape(1,1,8,1)
                live, q, bias, sinks = load_probe(args.queries, uid, manifest, shared[uid], visit, 'cpu')
                native = {}
                predicted = {}
                for state in ['cached_k', 'cached_v']:
                    spec = specs[state]
                    ref = next(r for r in spec['shards'] if r['document_id'] == uid)
                    donor, receiver, embedding = align(shared[uid], load(args.features, ref, checked), doc, spec)
                    x = torch.cat([donor[live].flatten(1), embedding[live].flatten(1)],1).float()
                    predicted[state] = (x @ weights[state]).reshape(1,-1,8,128)
                    native[state] = receiver[live].float().reshape(1,-1,8,128)
                k = predicted['cached_k'].bfloat16().float()
                v = predicted['cached_v'].bfloat16().float()
                scaled_k = (k*kscale).bfloat16().float()
                scaled_v = (v*vscale).bfloat16().float()
                true_scores = torch.einsum('bqhd,bkhd->bhqk',q,native['cached_k'])/math.sqrt(128)+bias
                teacher_lp = torch.cat([true_scores,sinks.permute(0,2,1).unsqueeze(-1)],-1).log_softmax(-1)
                teacher_out = torch.einsum('bhqk,bkhd->bqhd',teacher_lp[...,:-1].exp(),native['cached_v'])
                variants={
                    'native':(native['cached_k'],native['cached_v']),
                    'baseline':(k,v), 'key_scaled':(scaled_k,v),
                    'value_scaled':(k,scaled_v),'both_scaled':(scaled_k,scaled_v),
                    'key_only_control':(k,native['cached_v']),
                    'key_only_scaled_control':(scaled_k,native['cached_v']),
                    'value_only_control':(native['cached_k'],v),
                    'value_only_scaled_control':(native['cached_k'],scaled_v),
                }
                for name,(kk,vv) in variants.items():
                    metrics,lp,output=evaluate(q,bias,sinks,kk,vv,teacher_lp,teacher_out)
                    rows.append(dict(document=uid,visit=visit+1,variant=name,queries=q.shape[1],sampled_keys=k.shape[1],**metrics))
                    if name=='native':assert metrics['readout_relative_mse']==0 and metrics['attention_kl']==0
                print('complete',visit+1,uid,'elapsed',round(time.time()-started,2),flush=True)
                write(args.output/'rows.json',rows)
    summary={}
    rng=np.random.default_rng(20261211)
    bootstrap=rng.integers(0,len(docs),(10000,len(docs)))
    for name in variants:
        subset=[r for r in rows if r['variant']==name]
        assert len(subset)==48
        summary[name]={f:statistics.mean(r[f] for r in subset) for f in metrics}
        paired={}
        for metric in ['attention_kl','readout_relative_mse','readout_per_query_relative_mse']:
            effects=[]
            for doc in docs:
                a=statistics.mean(r[metric] for r in subset if r['document']==doc['id'])
                b=statistics.mean(r[metric] for r in rows if r['document']==doc['id'] and r['variant']=='baseline')
                effects.append(a-b)
            boot=np.array(effects)[bootstrap].mean(1)
            paired[metric]=dict(delta=statistics.mean(effects),ci95=np.quantile(boot,[.025,.975]).tolist(),document_deltas=effects)
        summary[name]['paired_difference_vs_baseline']=paired
    write(args.output/'summary.json',dict(complete=True,documents=6,global_visits=8,rows=len(rows),elapsed_seconds=time.time()-started,variants=summary,
         confidence='Percentile paired document bootstrap, 10,000 draws with fixed seed. Six already examined documents give limited precision.'))
    write(args.output/'verified-inputs.json',[dict(path=str(p),sha256=entry[1]) for p,entry in checked.items()])
    print('FINISHED',json.dumps({n: {m:v[m] for m in ['attention_kl','readout_relative_mse','readout_per_query_relative_mse']} for n,v in summary.items()}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ['features','ridge','queries','code','scales','output']:p.add_argument('--'+name,type=Path,required=True)
    main(p.parse_args())
