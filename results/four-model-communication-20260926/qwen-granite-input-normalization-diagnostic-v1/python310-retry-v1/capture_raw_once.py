"""Capture completed metadata for offline repair; never accepts scientific results."""

from pathlib import Path
import json
import hashlib
import time
import types
import subprocess

ROOT = Path(__file__).resolve().parent
SCRIPT = r"""import pathlib,json,hashlib,types,sys
root=pathlib.Path(sys.argv[1]);cp=pathlib.Path(sys.argv[2]);cs=sys.argv[3]
p=root.parent/'code-v1/collect_normalization.py'
raw=p.read_bytes();assert hashlib.sha256(raw).hexdigest()=='d53dd24f11b7612a58ccc08cfbf9ad2feec4771e4ba183a94d87ec0d13ad4a76'
m=types.ModuleType('frozen_collector_primitives');m.__file__=str(p);exec(compile(raw,str(p),'exec'),m.__dict__)
cr=m._read_regular(cp);assert hashlib.sha256(cr).hexdigest()==cs;c=json.loads(cr);m._validate_config(c,root)
sr=m._read_regular(pathlib.Path(c['selection']['path']));sm=m._read_regular(pathlib.Path(c['normalization_summary']['path']))
contexts=[m._context_snapshot('selection',sr,c['selection']),m._context_snapshot('normalization_summary',sm,c['normalization_summary'])]
_,records,_=m._selection_context(sr)
expected={*(root/n for n in m.TRANSPORT_FILES),*(root/'run-v1'/n for n in m.PRODUCER_FILES)}
assert {p for p in root.rglob('*') if p.is_file()}==expected
payloads={n:m._read_regular(root/n) for n in m.TRANSPORT_FILES}
payloads.update({'run-v1/'+n:m._read_regular(root/'run-v1'/n) for n in m.PRODUCER_FILES})
assert sum(len(x) for x in payloads.values())<=10*1024*1024
ex=json.loads(payloads['exit.json']);assert ex['returncode']==0 and ex['child_reaped'] and not ex['timed_out'] and ex['config_sha256']==cs
lock=pathlib.Path(c['lock']['path']);st=lock.lstat();assert not lock.is_symlink() and st.st_dev==c['lock']['device'] and st.st_ino==c['lock']['inode']
closure=m._remote_closure(c,payloads)
stats=[r['stat_identity'] for r in records];assert all(m._current_stat(r)==r for r in stats+[c['common_checkpoint_stat']])
assert m._remote_closure(c,payloads)==closure
physical={'schema':'qwen-granite-input-normalization-diagnostic-physical-closure/v1','verdict':'PASS_INPUT_NORMALIZATION_DIAGNOSTIC_PHYSICAL_CLOSURE','config':m._binding(cr,str(cp)),'selection':c['selection'],'normalization_summary':c['normalization_summary'],'source_stat_identities':stats,'checkpoint_stat_identities':[c['common_checkpoint_stat']],'historical_tensor_files_statted':65,'historical_tensor_files_hashed':0,'new_tensor_files_written':0,'contains_tensors':False,**closure,**m.FLAGS}
metadata={'schema':'qwen-granite-input-normalization-diagnostic-collected-metadata/v1','config':physical['config'],'accepted_context':contexts,'files':[m._snapshot(n,payloads[n]) for n in sorted(payloads)],'metadata_files':21,'tensor_files':0,**m.FLAGS}
print(json.dumps({'raw_capture_only':True,'scientific_validation_pending':True,'metadata':metadata,'physical':physical},sort_keys=True,separators=(',',':')))
"""


def main():
    op_path = ROOT / "operate_normalization.py"
    raw = op_path.read_bytes()
    assert (
        hashlib.sha256(raw).hexdigest()
        == "48206b8973ae8bf61670999ed47e70d504b53d7b35ef93ce523f10ee312846e2"
    )
    op = types.ModuleType("operator")
    op.__file__ = str(op_path)
    exec(compile(raw, str(op_path), "exec"), op.__dict__)
    d = op.accepted_operator()
    t = d.transport()
    cr = (ROOT / "protocol-gh200-v1.json").read_bytes()
    cs = hashlib.sha256(cr).hexdigest()
    assert cs == "9f706b792b6d7dc897dbfaaf2a3831ac3ecafbd06b99f7017d90bcfb64bf40ee"
    c = json.loads(cr)
    assert (ROOT / "collection-v1.stdout").stat().st_size == 0
    d.durable(
        ROOT / "raw-capture-v1.claim",
        d.canonical(
            {
                "unix": time.time(),
                "scientific_validation_pending": True,
                "config_sha256": cs,
            }
        ),
    )
    try:
        r = t.remote(
            SCRIPT, c["output_root"], op.REMOTE + "/code-v1/protocol-gh200-v1.json", cs
        )
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as e:
        d.durable(ROOT / "raw-capture-v1.stdout", e.stdout or b"")
        d.durable(ROOT / "raw-capture-v1.stderr", e.stderr or b"")
        raise
    binding = d.durable(ROOT / "raw-capture-v1.stdout", r.stdout)
    d.durable(ROOT / "raw-capture-v1.stderr", r.stderr)
    x = json.loads(r.stdout)
    assert x["raw_capture_only"] and x["scientific_validation_pending"]
    print(
        json.dumps(
            {
                "raw_response": binding,
                "scientific_validation_pending": True,
                "metadata_files": x["metadata"]["metadata_files"],
            }
        )
    )


if __name__ == "__main__":
    main()
