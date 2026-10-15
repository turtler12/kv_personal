import collections, datetime, hashlib, importlib.util, json, math
from pathlib import Path
import numpy as np
p=Path(__file__).resolve().parent
snapshot='transfer-lily-snapshot-20261014T034125222496Z.json'
s=json.loads((p/snapshot).read_text()); rows=s['natural_rows']; m=s['files']['manifest.json']
spec=importlib.util.spec_from_file_location('natural_data',p/'fact-supervision-candidate-v007/natural_data.py'); module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
meta=json.loads((p/'natural-v001-lily-dev-input-metadata.json').read_text());inputs={x['id']:x for x in meta['cases']}
lengths={x['id']:x for x in json.loads((p/'natural-v001-lily-token-verification.json').read_text())['cases'] if x['split']=='dev'}
failures=[];reconstruction_failures=[];results={}
assert len(rows)==len(inputs)==48 and len({x['id'] for x in rows})==48 and set(x['id'] for x in rows)==set(inputs)
assert s['supervisor']['stage']=='completed' and s['supervisor']['returncode']==0 and s['files']['failure.json'] is None
assert m['args']['split']=='dev' and m['args']['budgets']==[16384,32768]
frozen=[json.loads(x) for x in s['frozen_model_audit_raw'].splitlines() if x]
assert len(frozen)==2 and all(x['training'] is False and x['trainable_parameters']==0 for x in frozen)
for budget in [16384,32768]:
 selected=[x for x in rows if x['budget']==budget]; assert len(selected)==24
 correct=collections.Counter();nonterminated={a:[] for a in ['native','split-native','no-context']};greedy=[];diffs=[];cosines=[];errors=[];paired=collections.Counter();provenance=[]
 for r in selected:
  i=inputs[r['id']];l=lengths[r['id']];prefix=r['target_positions'];suffix=r['target_suffix_tokens'];native=r['arms']['native'];split=r['arms']['split-native'];label=r['id']
  if any(r[k]!=i[k] for k in ['split','budget','case_hash','document_sha256']): failures.append(label+': input metadata mismatch')
  if (prefix!=l['target_prefix_positions'] or suffix!=l['target_suffix_positions'] or r['source_positions']!=l['source_prefix_positions'] or prefix+suffix+64!=l['target_total_reserved_positions'] or prefix+suffix+64>budget): failures.append(label+': token-length provenance mismatch')
  wanted={'native':prefix+suffix,'split-native':suffix,'no-context':len(m['target_front'])+suffix}
  scores={}
  for arm,out in r['arms'].items():
   parsed=module.parse_natural_answer(out['answer']);ex=parsed==i['answer'];correct[arm]+=ex;scores[arm]=ex
   if out['expected']!=i['answer'] or out['exact'] is not ex or out['parsed_answer']!=parsed: failures.append(label+'/'+arm+': scoring mismatch')
   ls=out['forward_lengths'];ids=out['answer_ids']
   if not ls or ls[0]!=wanted[arm] or any(n!=1 for n in ls[1:]) or len(ls)!=len(ids)+(0 if out['ended'] else 1):failures.append(label+'/'+arm+': forward trace mismatch')
   if not ids or out['first_token_id']!=ids[0] or any(type(n)!=int or n<0 for n in ids) or len(ids)>64:failures.append(label+'/'+arm+': invalid generated IDs')
   # Exact emitted EOS token is observed as ID 2 in all completed output sequences.
   if out['ended'] is not (ids[-1]==2):failures.append(label+'/'+arm+': EOS flag/token mismatch')
   if not out['ended']:nonterminated[arm].append(label)
  if native['answer_ids']!=split['answer_ids']:greedy.append(label)
  c=split['native_first_cosine'];e=split['native_first_max_abs'];cosines.append(c);errors.append(e)
  if not math.isfinite(c) or c<.999 or not math.isfinite(e) or not 0<=e<=.5:reconstruction_failures.append(label+': first-logit numerical threshold failed')
  paired[str((scores['native'],scores['no-context']))]+=1;diffs.append(int(scores['native'])-int(scores['no-context']))
  provenance.append(dict(id=label,case_hash=r['case_hash'],target_prefix_positions=prefix,target_full_prompt_positions=prefix+suffix,source_prefix_positions=r['source_positions']))
 rng=np.random.default_rng(20261014);d=np.array(diffs);boot=d[rng.integers(0,24,size=(20000,24))].mean(axis=1);ci=np.quantile(boot,[.025,.975]).tolist();gap=float(d.mean())
 reconstruction_failures += [x+': native/split greedy IDs differ' for x in greedy]
 reconstruction_failures += [x+'/'+arm+': generation did not reach EOS' for arm in ['native','split-native'] for x in nonterminated[arm]]
 results[str(budget)]=dict(count=24,correct=dict(correct),accuracy={a:n/24 for a,n in correct.items()},native_minus_no_context=gap,paired_bootstrap_95pct=ci,bootstrap_replicates=20000,bootstrap_seed=20261014,paired_correctness_counts=dict(paired),fixed_headroom_gate=.15,headroom_passed=gap>=.15,greedy_mismatch_ids=greedy,greedy_mismatch_count=len(greedy),nonterminated_ids=nonterminated,nonterminated_counts={a:len(v) for a,v in nonterminated.items()},min_first_logit_cosine=min(cosines),max_first_logit_abs_error=max(errors),all_first_logit_numerical_gates_passed=min(cosines)>=.999 and max(errors)<=.5,all_native_split_greedy_ids_match=not greedy,reconstruction_gate_passed=not greedy and not nonterminated['native'] and not nonterminated['split-native'] and min(cosines)>=.999 and max(errors)<=.5,target_prefix_positions_min=min(x['target_positions'] for x in selected),target_prefix_positions_max=max(x['target_positions'] for x in selected),cases=provenance)
a=dict(audited_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),attempt=s['attempt'],snapshot=snapshot,snapshot_sha256=hashlib.sha256((p/snapshot).read_bytes()).hexdigest(),source_version='src-v006',input_metadata_file='natural-v001-lily-dev-input-metadata.json',frozen_dev_sha256=meta['sha256'],input_provenance_scoring_and_forward_trace_checks_passed=not failures,failures=failures,both_models_frozen=True,budgets=results,all_48_cases_completed=True,native_natural_headroom_passed=all(x['headroom_passed'] for x in results.values()),reconstruction_failures=reconstruction_failures,reconstruction_passed=not reconstruction_failures,first_logit_vectors_retained=False,numerical_proof_scope='Recorded metrics plus computation-code review; no stored full logit vectors',generation_cap=64,quality_scores_include_all_cases_regardless_of_EOS=True,mapped_quality_evaluated=False,development_only=True,final_outcomes_seen=False,scientific_success=False,placement=m['placement'],transport=m['transport'],dtype=m['dtype'],next='Preserve failed natural headroom and reconstruction evidence. Audit alternative public whole-document development benchmark eligibility before selecting a new natural final. Continue independently preregistered synthetic training development.')
with (p/'natural-v006-native-headroom-audit.json').open('x') as f:json.dump(a,f,indent=2);f.write('\n')
print(json.dumps({k:v for k,v in a.items() if k not in ['budgets','reconstruction_failures']},indent=2))
for b,v in results.items():print(b,{k:x for k,x in v.items() if k not in ['cases','greedy_mismatch_ids','nonterminated_ids']})
