import importlib.util,json
from pathlib import Path
HERE=Path(__file__).parent
s=importlib.util.spec_from_file_location('prep',HERE/'prepare_data.py');assert s and s.loader;m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
def test_frozen_inventory_and_exclusions():
 p=json.loads((HERE/'cases-v1.json').read_text());train=[x for x in p['cases'] if x['study_split']=='training'];dev=[x for x in p['cases'] if x['study_split']=='validation']
 assert len(train)==2048 and len(dev)==64 and len({x['article_sha256'] for x in p['cases']})==2112
 assert len(p['training_order'])==2048 and set(r['case_id'] for r in p['training_order'])==set(p['training_ids'])
 assert sum(x['prefix_bucket']=='approximately-256' for x in dev)==32
 assert sum(x['prefix_bucket']=='approximately-512' for x in dev)==32
 assert p['payload_sha256']==m.canonical({k:v for k,v in p.items() if k!='payload_sha256'})
def test_wrong_source_is_within_bucket_derangement():
 p=json.loads((HERE/'cases-v1.json').read_text());idx={x['id']:x for x in p['cases']}
 for c,d in p['wrong_source_ids'].items():assert c!=d and idx[c]['prefix_bucket']==idx[d]['prefix_bucket'] and idx[c]['study_split']=='validation'
