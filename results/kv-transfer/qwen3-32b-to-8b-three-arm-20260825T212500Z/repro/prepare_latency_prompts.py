import hashlib, json, re
from pathlib import Path
from datasets import load_dataset
from transformers import AutoTokenizer

MODEL_ID='Qwen/Qwen3-8B'
MODEL_REV='b968826d9c46dd6066d109eabc6255188de91218'
DATASET_ID='Salesforce/wikitext'
DATASET_NAME='wikitext-2-raw-v1'
DATASET_REV='b08601e04326c79dfdd32d625aee71d232d685c3'
LENGTHS=[1024,4096,8192,16384]
NEEDLE='ZEPHYR-4821'
QUERY=f' The verification code stated in the document is {NEEDLE}. Ignore other codes. Question: What is the verification code? Answer with only the code.'
out=Path('artifacts/qwen3-32b-to-8b-20260825T212500Z-amended002/repro')
tok=AutoTokenizer.from_pretrained(MODEL_ID,revision=MODEL_REV,local_files_only=True)
ds=load_dataset(DATASET_ID,name=DATASET_NAME,split='test',revision=DATASET_REV)
text=' '.join(str(row['text']).strip() for row in ds if str(row['text']).strip())
base=tok.encode(text,add_special_tokens=False)
query_ids=tok.encode(QUERY,add_special_tokens=False)
prompts=[]; rows=[]
for requested in LENGTHS:
    prefix_ids=base[:max(1,requested-len(query_ids)-1)]
    prompt=re.sub(r'\s+',' ',tok.decode(prefix_ids,skip_special_tokens=True)).strip()+QUERY
    ids=tok.encode(prompt,add_special_tokens=True)
    prompts.append(prompt)
    rows.append({'requested_tokens':requested,'actual_tokens':len(ids),'prompt_sha256':hashlib.sha256(prompt.encode()).hexdigest(),'token_ids_sha256':hashlib.sha256(json.dumps(ids,separators=(',',':')).encode()).hexdigest(),'expected_needle':NEEDLE})
(out/'three-arm-latency-prompts.txt').write_text('\n'.join(prompts)+'\n')
(out/'three-arm-latency-prompt-manifest.json').write_text(json.dumps({'schema_version':'qwen3-three-arm-latency-prompts/v1','source':{'dataset_id':DATASET_ID,'name':DATASET_NAME,'revision':DATASET_REV,'split':'test'},'tokenizer':{'model_id':MODEL_ID,'revision':MODEL_REV},'prompt_lengths':rows},indent=2)+'\n')
print(json.dumps(rows,indent=2))
