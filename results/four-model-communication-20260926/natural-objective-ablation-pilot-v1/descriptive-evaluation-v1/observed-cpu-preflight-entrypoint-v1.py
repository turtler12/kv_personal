import hashlib,importlib,importlib.util,json,pathlib,sys,time
rows=[{'bytes': 2552, 'path': '/home/ubuntu/model-mesh-20260926/natural-objective-ablation-pilot-v1/descriptive-evaluation-v1/code-v1/PLAN.md', 'sha256': 'ba1e148cd0960cd68b7af2be5551ca5a9c7f3ec6519f4dc628a0d38decadc8ae'}, {'bytes': 24344, 'path': '/home/ubuntu/model-mesh-20260926/natural-objective-ablation-pilot-v1/descriptive-evaluation-v1/code-v1/compare_descriptive.py', 'sha256': 'bdb39753b015c44e469e95e4bfbf0e2898e203498561a3d0e7c765d4ff727ac7'}, {'bytes': 5568, 'path': '/home/ubuntu/model-mesh-20260926/natural-objective-ablation-pilot-v1/descriptive-evaluation-v1/code-v1/descriptive-protocol-v1.json', 'sha256': '94da619279e390183c88c1d2a8a52d65409f292f8be6ba3929b6758b0450c44a'}, {'bytes': 23407, 'path': '/home/ubuntu/model-mesh-20260926/natural-objective-ablation-pilot-v1/descriptive-evaluation-v1/code-v1/descriptive_base.py', 'sha256': '42ff599c79c7681f2809564a922362c32f9e5e96600aa7f7bff42dd0fe641140'}, {'bytes': 18685, 'path': '/home/ubuntu/model-mesh-20260926/natural-objective-ablation-pilot-v1/descriptive-evaluation-v1/code-v1/evaluation_driver.py', 'sha256': '31daedd089066c2d0703f75be1bdc0fcdecffec6584a72b25c374578588bb2b4'}, {'bytes': 6314, 'path': '/home/ubuntu/model-mesh-20260926/natural-objective-ablation-pilot-v1/descriptive-evaluation-v1/code-v1/failure-independent-acceptance-v1.json', 'sha256': '5edce7d2d32dd958f3687fc8a7dfc07bc910cbd7212b35624dcec0ca88a51898'}]
for r in rows:
 f=pathlib.Path(r['path']);assert f.is_file() and not f.is_symlink() and f.stat().st_size==r['bytes'] and hashlib.sha256(f.read_bytes()).hexdigest()==r['sha256']
path=pathlib.Path('/home/ubuntu/model-mesh-20260926/natural-objective-ablation-pilot-v1/descriptive-evaluation-v1/code-v1/evaluation_driver.py');sys.path.insert(0,str(path.parent))
spec=importlib.util.spec_from_file_location('staged_driver_preflight',path);m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m)
p,payload=m.validate(path.parent/'descriptive-protocol-v1.json','94da619279e390183c88c1d2a8a52d65409f292f8be6ba3929b6758b0450c44a')
modules=['torch','transformers','mesh_rendering','roster_runtime','transfer_runtime','transfer_controls','mesh_adapter','mesh_architectures']
loaded=[importlib.import_module(name).__name__ for name in modules]
if 'descriptive_base' in p['code']:
 spec=importlib.util.spec_from_file_location('staged_descriptive_preflight',p['code']['descriptive_base']['path']);b=importlib.util.module_from_spec(spec);sys.modules[spec.name]=b;spec.loader.exec_module(b);loaded.append('descriptive_base')
else:loaded.append(importlib.import_module('train_core').__name__)
import torch
assert not torch.cuda.is_initialized()
print(json.dumps({'unix':time.time(),'protocol_sha256':'94da619279e390183c88c1d2a8a52d65409f292f8be6ba3929b6758b0450c44a','all_payload_hashes_verified':True,'imported_modules':loaded,'cuda_initialized':torch.cuda.is_initialized(),'cases':len(payload['cases'])}))
