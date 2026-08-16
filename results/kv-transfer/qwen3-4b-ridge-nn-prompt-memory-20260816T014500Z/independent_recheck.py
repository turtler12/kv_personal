"""Recompute the benchmark's decision metrics without importing project scorers."""

import collections
import json
import math
import pathlib
import re
import statistics

ROOT = pathlib.Path(__file__).resolve().parent
repo = ROOT.parents[2]
out = ROOT
prior = repo/'results/kv-transfer/qwen3-4b-instruct-to-thinking-prompt-memory-20260815T232500Z'
cases = [json.loads(x) for x in (repo/'benchmarks/kv_transfer_functional_v1/cases.jsonl').read_text().splitlines() if x.strip()]
rows = [json.loads(x) for x in (out/'functional-results.jsonl').read_text().splitlines() if x.strip()]
old = [json.loads(x) for x in (prior/'functional-results.jsonl').read_text().splitlines() if x.strip()]
analysis = json.loads((out/'analysis.json').read_text())
evidence_report = json.loads((out/'answer-evidence-report.json').read_text())
functional = json.loads((out/'functional-report.json').read_text())
variants = ('target_native','direct','mapped','ridge_nn','no_context')
by = {(r['case_id'],r['variant']):r for r in rows}
assert len(rows)==200 and len(by)==200
counts=collections.Counter(r['variant'] for r in rows)
assert counts==collections.Counter({v:40 for v in variants})
assert set(c['id'] for c in cases)==set(k[0] for k in by)

def norm(s, cs=False):
    s=re.sub(r'\s+',' ',s.strip())
    return s if cs else s.casefold()
def evidence(c, response):
    s=c['scorer']; cs=bool(s.get('case_sensitive',False)); actual=norm(response,cs)
    if s['type']=='exact': return float(norm(s['expected'],cs) in actual)
    return sum(any(norm(term,cs) in actual for term in group) for group in s['groups'])/len(s['groups'])
def agree(ref,cand):
    return sum(i<len(cand) and cand[i]==tok for i,tok in enumerate(ref))/len(ref)

scores={v:[] for v in variants}; complete={v:[] for v in variants}
first={v:[] for v in variants if v!='target_native'}
cont={v:[] for v in variants if v!='target_native'}
exact={v:[] for v in variants if v!='target_native'}
for c in cases:
    native=by[(c['id'],'target_native')]
    for v in variants:
        r=by[(c['id'],v)]; e=evidence(c,r['response']); scores[v].append(e); complete[v].append(e==1)
        if v!='target_native':
            first[v].append(r['first_token_id']==native['first_token_id'])
            cont[v].append(agree(native['continuation_token_ids'],r['continuation_token_ids']))
            exact[v].append(norm(r['response'])==norm(native['response']))
metrics={v:{'evidence_mean':statistics.fmean(scores[v]),'evidence_complete':statistics.fmean(complete[v])} for v in variants}
for v in first:
    metrics[v]|={'first_token_native_agreement':statistics.fmean(first[v]),'continuation_native_agreement':statistics.fmean(cont[v]),'exact_response_native_agreement':statistics.fmean(exact[v])}
for v in variants:
    assert math.isclose(metrics[v]['evidence_mean'], evidence_report['variants'][v]['mean_evidence_score'], abs_tol=1e-15)
    assert math.isclose(metrics[v]['evidence_complete'], evidence_report['variants'][v]['complete_evidence_rate'], abs_tol=1e-15)
    assert math.isclose(metrics[v]['evidence_mean'], analysis['variants'][v]['evidence_mean'], abs_tol=1e-15)
    assert math.isclose(metrics[v]['evidence_complete'], analysis['variants'][v]['evidence_complete'], abs_tol=1e-15)
for v in first:
    f=functional['native_cache_fidelity'][v]
    assert math.isclose(metrics[v]['first_token_native_agreement'], f['native_first_token_agreement']['rate'], abs_tol=1e-15)
    assert math.isclose(metrics[v]['continuation_native_agreement'], f['native_continuation_token_agreement_mean'], abs_tol=1e-15)
    assert math.isclose(metrics[v]['exact_response_native_agreement'], f['native_response_exact_agreement']['rate'], abs_tol=1e-15)
diff_e=[b-a for a,b in zip(scores['mapped'],scores['ridge_nn'])]
diff_c=[b-a for a,b in zip(cont['mapped'],cont['ridge_nn'])]
def paired(ds):
    m=statistics.fmean(ds); se=statistics.stdev(ds)/math.sqrt(len(ds))
    return {'mean_delta':m,'standard_error':se,'ci95':[m-1.96*se,m+1.96*se], 'wins':sum(d>0 for d in ds),'losses':sum(d<0 for d in ds),'ties':sum(d==0 for d in ds)}
pe=paired(diff_e); pc=paired(diff_c)
saved=analysis['ridge_nn_vs_static_ridge']
for got, key in ((pe,'evidence_score'),(pc,'native_continuation_agreement')):
    exp=saved[key]
    assert math.isclose(got['mean_delta'],exp['mean_delta'],abs_tol=1e-15)
    assert math.isclose(got['standard_error'],exp['standard_error'],abs_tol=1e-15)
    assert all(math.isclose(a,b,abs_tol=1e-15) for a,b in zip(got['ci95'],exp['normal_ci95']))
    assert (got['wins'],got['losses'],got['ties'])==(exp['wins'],exp['losses'],exp['ties'])
changes=[]
for c,a,b in zip(cases,scores['mapped'],scores['ridge_nn']):
    if a!=b: changes.append({'case_id':c['id'],'ridge':a,'ridge_nn':b,'delta':b-a})
assert [x['case_id'] for x in changes]==['semantic_recall_01','semantic_recall_03','semantic_recall_04','reasoning_02','end_task_quality_04']
assert first['mapped']==first['ridge_nn'] and sum(first['mapped'])==25
old_by={(r['case_id'],r['variant']):r for r in old}
new_fields=set().union(*(set(by[k])-set(v) for k,v in old_by.items()))
assert new_fields=={'residual_checkpoint_sha256','residual_checkpoint_step','residual_checkpoint_path'}
for k,v in old_by.items():
    candidate={name:value for name,value in by[k].items() if name not in new_fields}
    assert candidate==v, k
assert {r['residual_checkpoint_sha256'] for r in rows}=={'76b13ca0ea521393a685a511a1c7d5c21b59c6268222092c2e607535e85bd128'}
assert {r['residual_checkpoint_step'] for r in rows}=={80}
assert all(r['prefix_token_sha256']==by[(r['case_id'],'target_native')]['prefix_token_sha256'] for r in rows)
assert all(r['probe_token_sha256']==by[(r['case_id'],'target_native')]['probe_token_sha256'] for r in rows)
trunc={v:sum(by[(c['id'],v)]['generation_truncated'] for c in cases) for v in variants}
assert trunc=={'target_native':35,'direct':32,'mapped':34,'ridge_nn':33,'no_context':34}
assert metrics['no_context']['evidence_complete']==.05
result={'status':'PASS','row_counts':dict(counts),'baseline_rows_exact_prior':True,'new_baseline_fields':sorted(new_fields),'metrics':metrics,'paired_evidence':pe,'paired_continuation':pc,'changed_cases':changes,'first_token_vectors_identical':True,'truncation_counts':trunc,'checkpoint_provenance_all_rows':True}
path = ROOT / 'independent-recheck.json'
path.write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
print(json.dumps(result,indent=2,sort_keys=True))
