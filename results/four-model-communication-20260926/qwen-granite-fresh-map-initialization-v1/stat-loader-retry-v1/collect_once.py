"""One metadata-only collection after clean child exit; preserve raw bytes first."""

from pathlib import Path
import hashlib
import json
import subprocess
import time
import types

ROOT = Path(__file__).resolve().parent


def main():
    path = ROOT / "operate_screen.py"
    raw = path.read_bytes()
    assert (
        hashlib.sha256(raw).hexdigest()
        == "155c73c670d437dd612db4c0197ad25ebe129962024512eb91e1f711fecba7a4"
    )
    op = types.ModuleType("reviewed_fresh_initialization_retry_operator")
    op.__file__ = str(path)
    exec(compile(raw, str(path), "exec"), op.__dict__)
    d = op.accepted_operator()
    t = d.transport()
    snap = t.Snapshots()
    config_raw, cb = snap.get(ROOT / "protocol-gh200-v1.json")
    config = json.loads(config_raw)
    assert (
        cb["sha256"]
        == "09cddd3d2253cb3fb514e6b18ee05d22982a369dbec0e9c3234b961040e498f3"
    )
    collector_raw, collector_binding = snap.get(ROOT / "collect_screen.py")
    assert (
        collector_binding["sha256"]
        == config["code"]["collector"]["sha256"]
        == "6c4d0a4c77f3e85e5d73dad2e9eefe5c1e14452050f814f490bb798d562ae238"
    )
    guard = """import pathlib,json,sys
root=pathlib.Path(sys.argv[1]);x=json.loads((root/'exit.json').read_text())
assert x['returncode']==0 and x['child_reaped'] is True and x['timed_out'] is False
assert x['config_sha256']==sys.argv[2]
for key in ['pid','monitor_pid']:assert not pathlib.Path('/proc',str(x[key])).exists()
assert not (root/'run-v1/FAILED.json').exists()
assert (root/'run-v1/WORK-COMPLETE.json').is_file()
print(json.dumps(x,sort_keys=True))
"""
    check = t.remote(guard, config["output_root"], cb["sha256"])
    d.durable(ROOT / "precollection-guard-v1.json", check.stdout)
    snap.revalidate()
    d.durable(
        ROOT / "collection-v1.claim",
        d.canonical({"config_sha256": cb["sha256"], "unix": time.time()}),
    )
    code = config["code"]["collector"]
    try:
        r = t.remote(
            t.CHILD,
            "120",
            t.PYTHON,
            "-c",
            d.RUN_BOUND,
            code["path"],
            code["sha256"],
            "--config",
            op.REMOTE + "/code-v1/protocol-gh200-v1.json",
            "--config-sha256",
            cb["sha256"],
            "--root",
            config["output_root"],
            timeout=150,
        )
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        d.durable(ROOT / "collection-v1.stdout", exc.stdout or b"")
        d.durable(ROOT / "collection-v1.stderr", exc.stderr or b"")
        raise
    rb = d.durable(ROOT / "collection-v1.stdout", r.stdout)
    d.durable(ROOT / "collection-v1.stderr", r.stderr)
    result = json.loads(r.stdout)
    collector = types.ModuleType("frozen_fresh_initialization_collector")
    collector.__file__ = str(ROOT / "collect_screen.py")
    exec(compile(collector_raw, collector.__file__, "exec"), collector.__dict__)
    collector.validate_collected(result["metadata"], result["physical"], config=config)
    snap.revalidate()
    proof = dict(
        schema="fresh_initialization-collection-root-replay/v1",
        passed=True,
        raw_response=rb,
        config=cb,
        collector=collector_binding,
        metadata_files=result["metadata"]["metadata_files"],
        physical=result["physical"],
        quality_certified=False,
    )
    d.durable(ROOT / "root-collection-replay-v1.json", d.canonical(proof))
    print(
        json.dumps(
            {
                "passed": True,
                "raw_response": rb,
                "metadata_files": result["metadata"]["metadata_files"],
                "historical_tensor_hashes": result["physical"][
                    "historical_tensor_files_hashed"
                ],
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
