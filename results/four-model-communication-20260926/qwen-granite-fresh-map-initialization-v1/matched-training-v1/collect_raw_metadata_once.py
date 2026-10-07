"""Recover one durable metadata snapshot after the closed collector failure.

The frozen collector already verified physical closure, then failed semantic
replay before printing. This only snapshots metadata and restats tensor paths;
independent offline replay is still mandatory before accepting the run.
"""

import hashlib
import json
from pathlib import Path
import subprocess
import time
import types

ROOT = Path(__file__).resolve().parent
WRAPPER_SHA = "8aa5228d64e3596ed428926d55ebe0b80e3675599adddee9d3b21bb6c92d600a"
COLLECTOR_SHA = "e12429c43ab23fe7a97d9fb927e4ecdf9a0c80e0b776fc4fa00f209d28cb3edf"
CONFIG_SHA = "62416e5c5823a69e5ce930b113be9414baa682a68c5a4413b88d4ffd5d5f8e3a"

REMOTE = r"""
import hashlib,json,os,stat,sys,types
from pathlib import Path
def read(path,limit=268435456):
    p=Path(path);fd=os.open(p,os.O_RDONLY|os.O_NOFOLLOW)
    try:
        before=os.fstat(fd)
        assert stat.S_ISREG(before.st_mode) and before.st_size<=limit
        with os.fdopen(fd,'rb',closefd=False) as stream:raw=stream.read(limit+1)
        after=os.fstat(fd);current=p.lstat()
        identity=lambda s:(s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_mode)
        assert identity(before)==identity(after)==identity(current)
        assert len(raw)==before.st_size
        return raw
    finally:os.close(fd)
cp,config_sha,collector_path,collector_sha=sys.argv[1:]
config_raw=read(cp);assert hashlib.sha256(config_raw).hexdigest()==config_sha
config=json.loads(config_raw);raw=read(collector_path)
assert hashlib.sha256(raw).hexdigest()==collector_sha==config['code']['collector']['sha256']
c=types.ModuleType('bound_training_metadata_helpers');c.__file__=collector_path
exec(compile(raw,collector_path,'exec'),c.__dict__)
c._validate_config(config)
root=Path(config['output_root'])
assert str(root)==c.REMOTE_ROOT+'/attempt-v1'
exit_row=json.loads(read(root/'exit.json'))
assert exit_row['returncode']==0 and exit_row['child_reaped'] is True and exit_row['timed_out'] is False
assert exit_row['config_sha256']==config_sha
assert not (root/'run-v1/FAILED.json').exists()
assert (root/'run-v1/WORK-COMPLETE.json').is_file()
names=c.expected_metadata_inventory();assert len(names)==39
tensors={c._endpoint_name(arm) for arm in c.ARMS};assert len(tensors)==2
actual={str(p.relative_to(root)) for p in root.rglob('*') if p.is_file() or p.is_symlink()}
assert actual==names|tensors
payloads={name:read(root/name) for name in sorted(names)}
assert sum(map(len,payloads.values()))<=268435456
expected_context=c._binding_context(config)
raw_context={name:read(binding['path']) for name,binding in expected_context.items()}
contexts=[c._context_snapshot(name,raw_context[name],expected_context[name]) for name in sorted(expected_context)]
historical=c._historical_stats(raw_context);assert len(historical)==992
assert [c._current_stat(row) for row in historical]==historical
endpoints=[]
for arm in c.ARMS:
    meta=json.loads(payloads[f'run-v1/{arm}/adapter-endpoint-{arm}-00960.json'])
    row=c._endpoint_stat(root/c._endpoint_name(arm),expected_bytes=meta['checkpoint']['bytes'])
    c._validate_endpoint_identity(meta['checkpoint_stat_identity'],row)
    endpoints.append(row)
closure=c._remote_closure(config,payloads)
binding=c._binding(config_raw,cp)
physical=dict(schema='qwen-granite-fresh-map-initialization-paired-training-physical-closure/v1',
    verdict='PASS_FRESH_MAP_INITIALIZATION_PAIRED_TRAINING_PHYSICAL_CLOSURE',
    config=binding,historical_stat_identities=historical,endpoint_stat_identities=endpoints,
    historical_tensor_files_statted=992,historical_tensor_files_hashed=0,
    new_endpoint_files_statted=2,new_endpoint_files_hashed_by_collector=0,
    producer_endpoint_hash_receipts=2,tensor_files_transported=0,contains_tensors=False,
    **closure,**c.FLAGS)
metadata=dict(schema='qwen-granite-fresh-map-initialization-paired-training-collected-metadata/v1',
    config=binding,accepted_context=contexts,
    files=[c._snapshot(name,payloads[name]) for name in sorted(payloads)],
    metadata_files=39,tensor_files=0,**c.FLAGS)
assert read(cp)==config_raw and read(collector_path)==raw
assert all(read(root/name)==value for name,value in payloads.items())
assert all(read(expected_context[name]['path'])==value for name,value in raw_context.items())
assert [c._current_stat(row) for row in historical]==historical
assert [c._endpoint_stat(Path(row['path']),expected_bytes=row['bytes']) for row in endpoints]==endpoints
assert c._remote_closure(config,payloads)==closure
print(json.dumps(dict(metadata=metadata,physical=physical),sort_keys=True,separators=(',',':'),allow_nan=False))
"""


def main():
    # Reuse the immutable wrapper's same-FD operator loader and transport.
    path = ROOT / "collect_once.py"
    raw = path.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == WRAPPER_SHA
    wrapper = types.ModuleType("approved_training_collection_wrapper")
    wrapper.__file__ = str(path)
    exec(compile(raw, str(path), "exec"), wrapper.__dict__)
    op = wrapper._load_operator()
    d = op.accepted_operator()
    t = d.transport()
    snap = t.Snapshots()
    bundle, config = op.load_bundle(d, snap)
    assert bundle["config"]["sha256"] == CONFIG_SHA
    assert config["code"]["collector"]["sha256"] == COLLECTOR_SHA
    failed_raw, _ = snap.get(ROOT / "collection-v1.stdout")
    failed_stderr, _ = snap.get(ROOT / "collection-v1.stderr")
    assert failed_raw == b""
    assert b"endpoint receipt changed" in failed_stderr
    status_raw, _ = snap.get(ROOT / "root-status-v4.json")
    status = json.loads(status_raw)
    assert status["exit.json"]["returncode"] == 0
    assert status["exit.json"]["child_reaped"] is True
    assert status["exit.json"]["timed_out"] is False
    assert all(status[arm]["updates"] == 960 for arm in config["training"]["arms"])
    snap.revalidate()
    d.durable(
        ROOT / "raw-metadata-collection-v1.claim",
        d.canonical(
            {
                "config_sha256": CONFIG_SHA,
                "unix": time.time(),
                "semantic_validation_pending": True,
                **wrapper.FLAGS,
            }
        ),
    )
    try:
        result = t.remote(
            REMOTE,
            op.REMOTE + "/code-v1/protocol-gh200-v1.json",
            CONFIG_SHA,
            config["code"]["collector"]["path"],
            COLLECTOR_SHA,
            timeout=120,
        )
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
        d.durable(ROOT / "raw-metadata-collection-v1.stdout", error.stdout or b"")
        d.durable(ROOT / "raw-metadata-collection-v1.stderr", error.stderr or b"")
        raise
    binding = d.durable(ROOT / "raw-metadata-collection-v1.stdout", result.stdout)
    d.durable(ROOT / "raw-metadata-collection-v1.stderr", result.stderr)
    snap.revalidate()
    data = json.loads(result.stdout)
    assert data["metadata"]["metadata_files"] == 39
    assert data["metadata"]["tensor_files"] == 0
    print(
        json.dumps(
            {
                "raw_response": binding,
                "semantic_validation_pending": True,
                **wrapper.FLAGS,
            }
        )
    )


if __name__ == "__main__":
    main()
