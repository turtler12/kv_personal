from pathlib import Path
import subprocess,json,time,hashlib
r=Path('/home/ubuntu/cross-family-scale72-20261003');source=r/'kv-hybrid-cpu-audit-src-v2'
started=time.time();cmd=[str(r/'runtime-v2/bin/python'),'-u',str(source/'audit_neighbor_kv_hybrids_decode_v2.py')]
code=subprocess.run(cmd,check=False).returncode
out={'command':cmd,'exit_code':code,'started':started,'finished':time.time()}
p=r/'neighbor-kv-hybrid-v1/audits-v2/cpu-decode-audit.json'
if p.exists():out['audit_sha256']=hashlib.sha256(p.read_bytes()).hexdigest()
with (r/'neighbor-kv-hybrid-v1-cpu-audit-v2-exit.json').open('x') as f:
 json.dump(out,f,indent=2,sort_keys=True);f.write(chr(10))
raise SystemExit(code)
