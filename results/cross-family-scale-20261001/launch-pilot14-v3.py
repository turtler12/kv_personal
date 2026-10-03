import json,os,subprocess,time
from pathlib import Path
root=Path('/home/ubuntu/cross-family-scale-20261001')
name='14b-pilot-v3'
import tarfile
(root/'src-v3').mkdir()
with tarfile.open(root/'deploy-v3.tar.gz') as archive: archive.extractall(root/'src-v3')
source='/home/ubuntu/.cache/huggingface/hub/models--NousResearch--Meta-Llama-3.1-8B-Instruct/snapshots/d10aef7999a2b5ba950ab3974312feeedbfe0b77'
target=json.loads((root/'Qwen3-14B.ready.json').read_text())
print(target,flush=True)
# Pinned path is explicit because the download manifest is also an audit record.
target='/home/ubuntu/cross-family-scale-20261001/models/models--Qwen--Qwen3-14B/snapshots/40c069824f4251a91eefaf281ebe4c544efd3e18'
argv=['/home/ubuntu/model-mesh-20260926/runtime/bin/python','-u','-m','router.research.real_kv_transfer.cross_family_scale','--source',source,'--target',target,'--output',str(root/name),'--seed','202610110','--train-count','4','--dev-count','2','--test-count','4','--warmup-count','2','--buckets','128','1024','--steps','8','--eval-every','8','--benchmark-count','2','--benchmark-repeats','1']
env=os.environ.copy();env.update(PYTHONPATH=str(root/'src-v3/research'),USE_TF='0',TOKENIZERS_PARALLELISM='false')
with (root/(name+'.log')).open('x') as log:
    process=subprocess.Popen(argv,cwd=root/'src-v3',env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
record={'pid':process.pid,'argv':argv,'time':time.time(),'source_bundle':'src-v3'}
(root/(name+'-launch.json')).write_text(json.dumps(record,indent=2))
print(json.dumps(record),flush=True)
