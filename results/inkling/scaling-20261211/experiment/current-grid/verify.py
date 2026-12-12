import hashlib
import json
from pathlib import Path
import numpy as np

root=Path(__file__).resolve().parent
read=lambda name:json.loads((root/name).read_text())
summary,protocol,rows,fit,docs=[read(name) for name in ['summary.json','protocol.json','test-rows.json','fit-rows.json','per-document.json']]
assert summary['complete'] and len(rows)==12*64 and len(fit)==8*64 and len(docs)==12
assert set(protocol['fit_ids']).isdisjoint(protocol['test_ids'])
assert {r['uid'] for r in rows}==set(protocol['test_ids'])
assert {r['uid'] for r in fit}==set(protocol['fit_ids'])
for uid in protocol['test_ids']:
 cells={(r['bank'],r['head']) for r in rows if r['uid']==uid}
 assert cells=={(b,h) for b in range(8) for h in range(8)}
assert max(r['oracle_nmse'] for r in rows+fit)<.00001
for row in rows:
 assert row['scores']['keys']['kl']==row['scores']['both']['kl']
 assert row['scores']['baseline']['kl']==row['scores']['values']['kl']
rng=np.random.default_rng(20261211)
ix=rng.integers(0,12,size=(10000,12));ci={}
for arm in ['keys','values','both']:
 ci[arm]={}
 for metric in ['kl','readout_nmse']:
  delta=np.asarray([r['scores'][arm][metric]-r['scores']['baseline'][metric] for r in docs])
  ci[arm][metric]={'mean_delta':float(delta.mean()),'paired_document_bootstrap_95':np.quantile(delta[ix].mean(1),[.025,.975]).tolist()}
out={'checks_passed':True,'test_cells':len(rows),'fit_cells':len(fit),'seed':20261211,'bootstrap_draws':10000,'paired_deltas':ci,'artifacts_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in root.glob('*.json') if p.name!='verification.json'}}
(root/'verification.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out['paired_deltas'],indent=2))
