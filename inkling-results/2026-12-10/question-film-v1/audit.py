import hashlib,json,random,statistics
from pathlib import Path
from tokenizers import Tokenizer
q=Path('/home/ubuntu/quality-hillclimb-20261210')
v=Path('/home/ubuntu/inkling-reading-capture-20261210-v4')
r=q/'candidates/question-film-v1'
m=json.loads((r/'index.json').read_text())
assert m['complete'] and not m['nominated']
assert hashlib.sha256((r/'weights.pt').read_bytes()).hexdigest()==m['weights_sha256']
rows=json.loads((r/'calibration.json').read_text())
side=json.loads((q/'v4-query-position-sidecar.json').read_text())
sides={x['uid']:x for x in side['rows']}
source={x['uid']:x for x in map(json.loads,(v/'inputs/questions.jsonl').read_text().splitlines())}
tokpath=Path('/home/ubuntu/inkling-day1/models/Small/tokenizer.json')
assert hashlib.sha256(tokpath.read_bytes()).hexdigest()==side['tokenizer_pin']['files']['tokenizer.json']['sha256']
tok=Tokenizer.from_file(str(tokpath))
evidence=json.loads((r/'question-boundaries.json').read_text())
spots=[]
for item in evidence:
 s=sides[item['uid']]; original=source[item['uid']]
 assert item['positions']==s['question_positions']
 assert set(item['positions']).isdisjoint(s['continuation_positions'])
 assert item['original_ids_sha256']==original['input_ids_sha256']
 decoded=tok.decode(item['question_token_ids'],skip_special_tokens=False)
 assert decoded and decoded in original['question'], (item['uid'],decoded,original['question'])
 if not any(x['family']==original['family'] for x in spots):
  spots.append(dict(uid=item['uid'],family=original['family'],question=original['question'],decoded_conditioner=decoded,
                    original_question_char_span=item['source_char_span'],question_positions=[min(item['positions']),max(item['positions'])],
                    teacher_continuation_present=bool(s['continuation_positions']),teacher_continuation_excluded=True))
rng=random.Random(6501)
deltas=[x['nmse']['question']-x['nmse']['unconditional'] for x in rows]
boot=sorted(statistics.mean(rng.choices(deltas,k=len(deltas))) for _ in range(10000))
report=dict(complete=True,checkpoint_sha256=hashlib.sha256((r/'index.json').read_bytes()).hexdigest(),
 question_boundaries_sha256=hashlib.sha256((r/'question-boundaries.json').read_bytes()).hexdigest(),
 n=32,by_family={family:{name:statistics.mean(x['nmse'][name] for x in rows if x['family']==family) for name in ('frozen','unconditional','question')} for family in sorted({x['family'] for x in rows})},
 paired_question_minus_unconditional=dict(mean=statistics.mean(deltas),bootstrap95=[boot[249],boot[9749]],question_wins=sum(x<0 for x in deltas),question_losses=sum(x>0 for x in deltas)),
 question_boundaries_verified=len(evidence),conditioner_tokens_total=sum(len(x['positions']) for x in evidence),
 answer_containing_rows_safely_masked=sum(bool(sides[x['uid']]['continuation_positions']) for x in evidence),
 uncertain_conditioners=0,spot_checks=spots,
 conclusion='No heldout readout improvement; no downstream quality nomination or GPU arm. Native-query readout surrogate only.')
(r/'audit.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
