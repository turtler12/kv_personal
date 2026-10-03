import hashlib,json,pathlib,os,signal,subprocess,time
rows=[{'bytes': 2596, 'path': '/home/ubuntu/model-mesh-20260926/phi-granite-natural-pilot-v1/retry-v2/memory-lifetime-probe-v1/code-v1/PLAN.md', 'sha256': '8b6987b221c0cc152c7829fa96e2e82e833d8918261fdcec244175391ed36e66'}, {'bytes': 3957, 'path': '/home/ubuntu/model-mesh-20260926/phi-granite-natural-pilot-v1/retry-v2/memory-lifetime-probe-v1/code-v1/memory-protocol-v1.json', 'sha256': '0dc6fff4942ac7f6db94a2c860a27b65f06ae83e03264f00712bcf0a7fdeae2d'}, {'bytes': 28737, 'path': '/home/ubuntu/model-mesh-20260926/phi-granite-natural-pilot-v1/retry-v2/memory-lifetime-probe-v1/code-v1/memory_probe.py', 'sha256': 'f4aa0bc46a3544869e676eed080fbe33be3e3e1985f9fe02a76f3e63bc80f1c8'}]
for row in rows:
 p=pathlib.Path(row['path'])
 assert p.parent==pathlib.Path('/home/ubuntu/model-mesh-20260926/phi-granite-natural-pilot-v1/retry-v2/memory-lifetime-probe-v1/code-v1') and p.is_file() and not p.is_symlink()
 assert p.stat().st_size==row['bytes'] and hashlib.sha256(p.read_bytes()).hexdigest()==row['sha256']
command=['/home/ubuntu/model-mesh-20260926/runtime/bin/python', '-u', '/home/ubuntu/model-mesh-20260926/phi-granite-natural-pilot-v1/retry-v2/memory-lifetime-probe-v1/code-v1/memory_probe.py', '--protocol', '/home/ubuntu/model-mesh-20260926/phi-granite-natural-pilot-v1/retry-v2/memory-lifetime-probe-v1/code-v1/memory-protocol-v1.json', '--protocol-sha256', '0dc6fff4942ac7f6db94a2c860a27b65f06ae83e03264f00712bcf0a7fdeae2d']
command.append('--validate-only');os.execv(command[0],command)
