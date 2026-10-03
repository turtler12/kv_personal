"""Freeze reused broad TRAIN and a fresh article-disjoint DEV cohort."""
from __future__ import annotations
import argparse,hashlib,importlib.util,json,sys
from pathlib import Path
from typing import Any
SCHEMA='natural-pure-kl-generalization-cases/v1'; SEED=2026100110

def load(path:Path,name:str)->Any:
 spec=importlib.util.spec_from_file_location(name,path); assert spec and spec.loader
 module=importlib.util.module_from_spec(spec);sys.modules[name]=module;spec.loader.exec_module(module);return module

def canonical(v:Any)->str:return hashlib.sha256(json.dumps(v,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def build(scale:dict[str,Any],fresh:list[dict[str,Any]],exposed_count:int)->dict[str,Any]:
 train=[dict(x) for x in scale['cases'] if x['study_split']=='training']
 if len(train)!=2048 or len(fresh)!=64 or any(x['study_split']!='validation' for x in fresh):raise ValueError('inventory changed')
 cases=train+fresh; ids=[x['id'] for x in fresh]
 wrong={}
 for bucket in ('approximately-256','approximately-512'):
  group=[x['id'] for x in fresh if x['prefix_bucket']==bucket]
  if len(group)!=32:raise ValueError('DEV bucket balance changed')
  for i,c in enumerate(group):wrong[c]=group[(i+1)%len(group)]
 evidence=[{'case_id':c,'case_article_sha256':next(x['article_sha256'] for x in fresh if x['id']==c),'donor_case_id':wrong[c],'donor_article_sha256':next(x['article_sha256'] for x in fresh if x['id']==wrong[c])} for c in ids]
 payload={'schema':SCHEMA,'seed':SEED,'cases':cases,'training_ids':scale['training_ids'],'training_order':scale['training_order'],'training_order_sha256':scale['training_order_sha256'],'validation_ids':ids,'wrong_source_ids':wrong,'wrong_source_evidence':evidence,'reused_training_payload_sha256':scale['payload_sha256'],'exposed_article_count_before_selection':exposed_count,'updates':2048,'epochs':1,'scored_tokens':64,'training_only_optimization':True,'dev_selection_outcome_blind':True,'quality_certified':False,'promotion_allowed':False}
 payload['payload_sha256']=canonical({k:v for k,v in payload.items() if k!='payload_sha256'});return payload

def main()->int:
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();root=Path(__file__).resolve().parents[1]
 scale_path=root/'natural-scale-pilot-v1/cases-v1.json'; scale=json.loads(scale_path.read_text()); sp=load(root/'natural-scale-pilot-v1/prepare_data.py','scale_prepare'); mesh=load(Path('research/router/research/real_kv_transfer/mesh_data.py').resolve(),'mesh_data'); rendering=load(root/'natural-scale-pilot-v1/mesh_rendering.py','rendering')
 from transformers import AutoTokenizer
 tokpaths={k:Path(v['path']) for k,v in scale['tokenizers'].items()}; toks={k:AutoTokenizer.from_pretrained(v,local_files_only=True,use_fast=True) for k,v in tokpaths.items()}
 exposed=sp.exposed_article_hashes(root,exclude=a.output); unavailable=set(exposed)
 parquet=[Path(x['path']) for x in scale['corpus']['pin']['files']]
 fresh=sp._select(split='dev',study_split='validation',seed=SEED,count_per_bucket=32,parquet_paths=parquet,pin_path=root/'data-scale-v1/corpus-pin.json',mesh_data=mesh,rendering=rendering,tokenizers=toks,unavailable=unavailable)
 value=build(scale,fresh,len(exposed));a.output.write_text(json.dumps(value,indent=2,sort_keys=True,allow_nan=False)+'\n');return 0
if __name__=='__main__':raise SystemExit(main())
