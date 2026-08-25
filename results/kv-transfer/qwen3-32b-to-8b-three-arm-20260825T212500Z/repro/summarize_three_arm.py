import json, hashlib
from pathlib import Path
import numpy as np

root=Path('artifacts/qwen3-32b-to-8b-20260825T212500Z-amended002')
a=json.loads((root/'three-arm-results-1k-8k.json').read_text())
b=json.loads((root/'three-arm-results-16k.json').read_text())
rows=a['results']+b['results']
assert len(rows)==36
arms=['8b_native','32b_to_8b_mapped','32b_native']
lengths=sorted(set(r['prompt_tokens'] for r in rows))
summary={}
for length in lengths:
  summary[str(length)]={}
  for arm in arms:
    xs=[r for r in rows if r['prompt_tokens']==length and r['arm']==arm]
    assert len(xs)==3,(length,arm,len(xs))
    def pct(key,p): return float(np.percentile([x[key] for x in xs],p))
    outputs=[x['output_text'] for x in xs]
    phase_wall={}
    for name in xs[0]['phases']:
      phase_wall[name]={'p50_ms':float(np.percentile([x['phases'][name]['wall_ms'] for x in xs],50)),'p95_ms':float(np.percentile([x['phases'][name]['wall_ms'] for x in xs],95))}
    if arm=='32b_to_8b_mapped':
      active=[(x['phases']['source_prefill']['wall_ms']+2*x['phases']['cache_transfer_and_map']['wall_ms']+x['phases']['first_decode']['wall_ms']+x['phases']['remaining_decode']['wall_ms'])/1000 for x in xs]
      reserved=[2*x['total_latency_ms']/1000 for x in xs]
    else:
      active=[x['total_latency_ms']/1000 for x in xs]
      reserved=active
    summary[str(length)][arm]={
      'n':3,'ttft_p50_ms':pct('ttft_ms',50),'ttft_p95_ms':pct('ttft_ms',95),
      'decode_tps_p50':pct('decode_tokens_per_sec',50),'decode_tps_p05':pct('decode_tokens_per_sec',5),
      'total_latency_p50_ms':pct('total_latency_ms',50),'total_latency_p95_ms':pct('total_latency_ms',95),
      'active_gpu_seconds_estimate_p50':float(np.percentile(active,50)),
      'reserved_gpu_seconds_p50':float(np.percentile(reserved,50)),
      'usd_formula_active': 'active_gpu_seconds_estimate_p50 / 3600 * provider_usd_per_gpu_hour',
      'needle_success_rate':sum('ZEPHYR-4821' in o for o in outputs)/len(outputs),
      'deterministic_output_rate':max(outputs.count(o) for o in set(outputs))/len(outputs),
      'output_preview':outputs[0][:240],
      'phase_wall':phase_wall,
      'peak_vram_bytes_max':{d:max((x['peak_vram_bytes'].get(d) or 0) for x in xs) for d in set().union(*(x['peak_vram_bytes'] for x in xs))},
      'transferred_cache_bytes':xs[0]['transferred_cache_bytes'],
    }

progress=json.loads((root/'evaluation/progress.json').read_text())
evalj=json.loads((root/'evaluation.json').read_text())
rng=np.random.default_rng(20260825)
paired={}
for task in ['hellaswag','piqa']:
  correct=progress['tasks'][task]['correct']
  oracle=np.asarray(correct['oracle'],dtype=float); mapped=np.asarray(correct['mapped'],dtype=float)
  delta=mapped-oracle; n=len(delta)
  draws=delta[rng.integers(0,n,size=(10000,n))].mean(axis=1)
  paired[task]={'n':n,'8b_native_accuracy':float(oracle.mean()),'32b_to_8b_accuracy':float(mapped.mean()),'paired_delta':float(delta.mean()),'paired_bootstrap_95_ci':[float(np.percentile(draws,2.5)),float(np.percentile(draws,97.5))],'resamples':10000}
quality={
 'pipeline_stage_passed':json.loads((root/'stages/evaluate.json').read_text())['passed'],
 'pipeline_threshold_note':'Stage pass uses permissive pilot runtime thresholds and is not a positive headline result.',
 'wikitext':{
   '8b_native':{k:evalj['oracle'][k] for k in ['prefix_nll','prefix_perplexity','next_token_kl_from_oracle','next_token_top1_agreement','attention_output_cosine']},
   '32b_to_8b':{k:evalj['mapped'][k] for k in ['prefix_nll','prefix_perplexity','next_token_kl_from_oracle','next_token_top1_agreement','attention_output_cosine']},
 },
 'paired_tasks':paired,
 'headline_interpretation':'reject_quality_transfer_win' if any(v['paired_bootstrap_95_ci'][1] < 0 for v in paired.values()) else 'inconclusive',
}
payload={'schema_version':'qwen3-three-arm-preliminary-summary/v1','status':'complete','quality':quality,'systems':summary,'limitations':['32B-native task accuracy was not measured by the frozen quality evaluator.','Systems sweep uses one real-corpus retrieval prompt per length and three measured repetitions after one warmup.','Dollar cost is not reported because no provider USD/GPU-hour rate was frozen; GPU-seconds and a conversion formula are reported.','The 16K cell initially exposed full-logit prefill OOM; the bounded-logit rerun passed and the failed log is retained.']}
(root/'three-arm-summary.json').write_text(json.dumps(payload,indent=2)+'\n')
lines=['# Qwen3 32B-prefill to 8B-decode preliminary results','','## Headline','','The quality-transfer hypothesis is **rejected for this mapper and protocol**. The mapped 8B arm is worse than native 8B on HellaSwag and does not improve PIQA.','','## Held-out quality','','| Task | 8B native | 32B→8B | Paired delta | 95% CI |','|---|---:|---:|---:|---:|']
for task,v in paired.items(): lines.append(f"| {task} | {v['8b_native_accuracy']:.3f} | {v['32b_to_8b_accuracy']:.3f} | {v['paired_delta']:+.3f} | [{v['paired_bootstrap_95_ci'][0]:+.3f}, {v['paired_bootstrap_95_ci'][1]:+.3f}] |")
lines += ['','WikiText: mapped PPL 27.90 versus native-8B 8.30; mapped next-token agreement 48.4%; mapped 32-token rollout agreement 4.54%.','','## Systems','','| Prefix tokens | Arm | TTFT p50 ms | Decode TPS p50 | Total p50 ms | Needle success |','|---:|---|---:|---:|---:|---:|']
for length in lengths:
 for arm in arms:
  v=summary[str(length)][arm]; lines.append(f"| {length} | {arm} | {v['ttft_p50_ms']:.2f} | {v['decode_tps_p50']:.2f} | {v['total_latency_p50_ms']:.2f} | {v['needle_success_rate']:.0%} |")
lines += ['','Cold 32B→8B TTFT includes 32B prefill, cache transfer/mapping, and the first 8B token. Decode TPS excludes the first token and uses fixed 64-token generation.','Dollar cost requires multiplying reported GPU-seconds by the provider GPU-hour rate.','', '## Evidence boundary','',*['- '+x for x in payload['limitations']]]
(root/'three-arm-summary.md').write_text('\n'.join(lines)+'\n')
for name in ['three-arm-summary.json','three-arm-summary.md']:
 p=root/name; (root/(name+'.sha256')).write_text(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {name}\n")
print((root/'three-arm-summary.md').read_text())
