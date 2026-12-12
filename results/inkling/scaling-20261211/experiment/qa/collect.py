"""Join complete fresh scalar arms with hash-matched archived native Mini answers."""
import hashlib
import json
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
RUN = ROOT / 'run-records'

def read(path):
    return json.loads(path.read_text())

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def write(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')

def option_text(answer, options):
    if isinstance(answer,str) and len(answer)==1 and 'A'<=answer<='Z' and options:
        index=ord(answer)-ord('A')
        if index<len(options):
            return answer+' — '+str(options[index])
    return answer

plan=read(RUN/'plan.json')
queue=read(RUN/'queue/queue.json')
progress=read(RUN/'queue/progress.json')
assert progress['complete']
archived={r['uid']:r for r in map(json.loads,(ROOT/'native-mini-archived.jsonl').read_text().splitlines())}
manifest={r['uid']:r for r in plan['quality']['manifest']['items']}
cases={}
for case in queue['cases']:
    p=RUN/'queue'/case['root']/'summary.json'
    data=read(p)
    assert data['complete'] and len(data['rows'])==6
    cases[case['name']]={r['uid']:r for r in data['rows']}
rows=[]
for job in plan['items']:
    uid=job['uid']; item=manifest[uid]
    original=archived[uid]['native_mini']
    assert original['generation']==job['generation']
    assert original['raw_response']['input_ids_sha256']==job['boundary']['input_ids_sha256']
    answers={'native-mini':dict(score=original['score'],scoring=original['score_detail'],
        final=original['answer_raw'],raw_response=original['raw_response'],historical=True,
        source=archived[uid]['source_path'],source_sha256=archived[uid]['source_sha256'])}
    for name,group in cases.items():
        r=group[uid]
        response=r['response'] if name=='native-small' else r['response']['response']
        assert response['input_ids_sha256']==job['boundary']['input_ids_sha256']
        assert r['scoring']['score_status']=='scored'
        answers[name]=dict(score=r['scoring']['score'],scoring=r['scoring'],final=response['text'],
            raw_response=response,historical=False,
            token_count=len(response['raw_output_ids']),truncated=response['truncated'])
    for answer in answers.values():
        detail=answer['scoring'].get('score_detail',answer['scoring']).get('detail',{})
        prediction=detail.get('pred',detail.get('answer'))
        answer['scorer_prediction']=prediction
        answer['scorer_prediction_display']=option_text(prediction,item.get('options'))
    baseline=answers['baseline']; flags=[]
    for name,a in answers.items():
        if name in ('baseline','native-mini','native-small'):continue
        if a['score']>baseline['score']:flags.append(name+' improved score')
        if a['score']<baseline['score']:flags.append(name+' reduced score')
        if a['final']!=baseline['final']:flags.append(name+' changed answer text')
        if a.get('truncated'):flags.append(name+' reached output budget')
    if answers['native-small']['score']>baseline['score']:flags.append('baseline loses native Small quality')
    rows.append(dict(uid=uid,benchmark=item['eval_id'],question=item['question'],options=item.get('options'),
        gold=item['gold'],gold_display=option_text(item['gold'],item.get('options')),
        context=item.get('context'),generation=job['generation'],
        original_prompt_tokens=len(job['boundary']['input_ids']),native_opening_tokens=job['boundary']['native_head_tokens'],
        mapped_prefix_length=job['prefix_length'],input_ids_sha256=job['boundary']['input_ids_sha256'],
        answers=answers,flags=flags))
(ROOT/'paired-answers.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
summary=dict(n=len(rows),scope='Previously examined six-question deterministic fixed-tail development diagnostic',
    baseline='Original day-one ridge. Full original-position prefix, native opening and deterministic document tail. No selector.',
    plan_sha256=plan['plan_sha256'],provenance=read(RUN/'provenance.json'),metrics={},
    scoring='Original per-task canonical scorer, original full generation budgets, paired exact prompt token IDs',
    paired_answers_sha256=sha(ROOT/'paired-answers.jsonl'))
native_correct=[r for r in rows if r['answers']['native-small']['score']==1]
for name in rows[0]['answers']:
    vals=[r['answers'][name] for r in rows]
    summary['metrics'][name]=dict(mean_score=mean(a['score'] for a in vals),
        scores={r['benchmark']:r['answers'][name]['score'] for r in rows},
        native_small_full_credit_retained=sum(r['answers'][name]['score']==1 for r in native_correct),
        native_small_full_credit_count=len(native_correct),
        wins_vs_baseline=sum(r['answers'][name]['score']>r['answers']['baseline']['score'] for r in rows),
        losses_vs_baseline=sum(r['answers'][name]['score']<r['answers']['baseline']['score'] for r in rows),
        changed_final_vs_baseline=sum(r['answers'][name]['final']!=r['answers']['baseline']['final'] for r in rows),
        mean_output_tokens=mean(len(a['raw_response']['raw_output_ids']) for a in vals),
        truncated=sum(a['raw_response']['truncated'] for a in vals))
write(ROOT/'summary.json',summary)
print(json.dumps(summary['metrics'],indent=2))
