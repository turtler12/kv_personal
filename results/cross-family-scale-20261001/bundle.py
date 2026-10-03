from pathlib import Path
import hashlib,json,tarfile,io,sys
root=Path(__file__).resolve().parents[2]
version=sys.argv[1]
if not version.startswith('v') or not version[1:].isdigit(): raise ValueError(version)
names=['cross_family_prefill','cross_family_alignment','cross_family_alignment_fast','cross_family_training','cross_family_transport','cross_family_multigpu','cross_family_scale_data','cross_family_scale_eval','cross_family_scale']
files=[root/'research/router/research/real_kv_transfer'/f'{n}.py' for n in names]
files += [root/'research/tests/real_kv_transfer'/f'test_{n}.py' for n in ['cross_family_multigpu','cross_family_scale','cross_family_scale_eval']]
out=root/'results/cross-family-scale-20261001'
manifest={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
manifest_file=out/f'deploy-{version}-manifest.json'
with manifest_file.open('x') as stream: json.dump(manifest,stream,indent=2)
archive=out/f'deploy-{version}.tar.gz'
with tarfile.open(archive,'x:gz') as tar:
    for p in files: tar.add(p,arcname=str(p.relative_to(root)))
    for name in ['research/router/__init__.py','research/router/research/__init__.py','research/router/research/real_kv_transfer/__init__.py']:
        info=tarfile.TarInfo(name); info.size=0; tar.addfile(info,io.BytesIO(b''))
    tar.add(manifest_file,arcname='manifest.json')
    tar.add(out/'remote_gpu_smoke.py',arcname='remote_gpu_smoke.py')
print(json.dumps({'archive':str(archive),'sha256':hashlib.sha256(archive.read_bytes()).hexdigest()}))
