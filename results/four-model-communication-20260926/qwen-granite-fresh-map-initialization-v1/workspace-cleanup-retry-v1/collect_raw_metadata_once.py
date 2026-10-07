"""Snapshot completed metadata for offline validation; never rerun the GPU job."""

import hashlib
import json
from pathlib import Path
import subprocess
import time
import types

ROOT = Path(__file__).resolve().parent
OPERATOR_SHA = "187bc0ff394a77b5b0c1af1927db3d53036af5f7c26e2b9d03c957270e0f5954"
COLLECTOR_SHA = "3c986ddd94d1ba13018e091136e5251434ca78bfec778e89a82c958563a21607"
CONFIG_SHA = "b991b32a5e352fbf91d80a1e3eaa3fc3f5cf28bd9329e41eed32bc0f1e88022d"

# The deployed collector's helpers preserve bytes, bindings, and physical closure.
# Semantic validation occurs separately, from the durable local snapshot.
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
c=types.ModuleType('bound_metadata_snapshot_helpers');c.__file__=collector_path
exec(compile(raw,collector_path,'exec'),c.__dict__)
root=Path(config['output_root'])
assert str(root)==c.REMOTE_ROOT+'/attempt-v1'
assert config['flags']==c.FLAGS
exit_row=json.loads(read(root/'exit.json'))
assert exit_row['returncode']==0 and exit_row['child_reaped'] is True and exit_row['timed_out'] is False
assert exit_row['config_sha256']==config_sha
assert not (root/'run-v1/FAILED.json').exists()
expected={*c.TRANSPORT_FILES,*(f'run-v1/{name}' for name in c.PRODUCER_FILES)}
assert len(expected)==24
actual={str(p.relative_to(root)) for p in root.rglob('*') if p.is_file() or p.is_symlink()}
assert actual==expected
payloads={name:read(root/name) for name in sorted(expected)}
assert sum(map(len,payloads.values()))<=c.METADATA_BYTES_MAXIMUM
assert len(payloads['run-v1/measurements.jsonl'].splitlines())==32
context_keys=('measurement_selection','screen_summary','normalization_summary','exact_map_initializer','initialization_capture_stats')
raw_context={name:read(config[name]['path']) for name in context_keys}
contexts=[c._context_snapshot(name,raw_context[name],config[name]) for name in context_keys]
selection,_,_=c._selection_context(raw_context['measurement_selection'])
init_stats=json.loads(raw_context['initialization_capture_stats'])['files']
measurement_stats=[r['stat_identity'] for r in selection['measurement']['records']]
assert len(init_stats)==32 and len(measurement_stats)==32
closure=c._remote_closure(config,payloads)
assert all(c._current_stat(row)==row for row in [*init_stats,*measurement_stats])
assert c._remote_closure(config,payloads)==closure
config_binding=c._binding(config_raw,cp)
physical=dict(schema='qwen-granite-fresh-map-initialization-screen-physical-closure/v1',
    verdict='PASS_FRESH_MAP_INITIALIZATION_SCREEN_PHYSICAL_CLOSURE',
    config=config_binding,measurement_selection=config['measurement_selection'],
    screen_summary=config['screen_summary'],normalization_summary=config['normalization_summary'],
    exact_map_initializer=config['exact_map_initializer'],initialization_capture_stats=config['initialization_capture_stats'],
    initialization_capture_stat_identities=init_stats,measurement_source_stat_identities=measurement_stats,
    historical_tensor_files_statted=97,experiment_tensor_files_statted=64,
    historical_tensor_files_hashed=0,new_tensor_files_written=0,contains_tensors=False,**closure,**c.FLAGS)
# The inherited 97-count describes preflight coverage; 64 identities are restatted above.
# Offline replay must join the producer's prerequisite evidence before acceptance.
metadata=dict(schema='qwen-granite-fresh-map-initialization-screen-collected-metadata/v1',
    config=config_binding,accepted_context=contexts,
    files=[c._snapshot(name,payloads[name]) for name in sorted(payloads)],
    metadata_files=24,tensor_files=0,**c.FLAGS)
assert read(cp)==config_raw and read(collector_path)==raw
assert all(read(root/name)==value for name,value in payloads.items())
assert all(read(config[name]['path'])==value for name,value in raw_context.items())
assert c._remote_closure(config,payloads)==closure
print(json.dumps(dict(metadata=metadata,physical=physical),sort_keys=True,separators=(',',':'),allow_nan=False))
"""


def main():
    path = ROOT / "operate_screen.py"
    raw = path.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == OPERATOR_SHA
    op = types.ModuleType("approved_screen_operator")
    op.__file__ = str(path)
    exec(compile(raw, str(path), "exec"), op.__dict__)
    d = op.accepted_operator()
    t = d.transport()
    snap = t.Snapshots()
    config_raw, cb = snap.get(ROOT / "protocol-gh200-v1.json")
    assert cb["sha256"] == CONFIG_SHA
    config = json.loads(config_raw)
    assert config["code"]["collector"]["sha256"] == COLLECTOR_SHA
    failed_raw, _ = snap.get(ROOT / "collection-v1.stdout")
    failed_stderr, _ = snap.get(ROOT / "collection-v1.stderr")
    assert failed_raw == b""
    assert b"config collection contract changed" in failed_stderr
    status_raw, _ = snap.get(ROOT / "root-status-v2.json")
    status = json.loads(status_raw)
    assert status["exit.json"]["returncode"] == 0
    assert status["exit.json"]["child_reaped"] is True
    assert status["measurements"] == 32
    snap.revalidate()
    d.durable(
        ROOT / "raw-metadata-collection-v1.claim",
        d.canonical(
            dict(
                config_sha256=CONFIG_SHA,
                unix=time.time(),
                semantic_validation_pending=True,
            )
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
    assert data["metadata"]["metadata_files"] == 24
    assert data["metadata"]["tensor_files"] == 0
    print(
        json.dumps(
            dict(
                raw_response=binding,
                semantic_validation_pending=True,
                quality_certified=False,
            )
        )
    )


if __name__ == "__main__":
    main()
