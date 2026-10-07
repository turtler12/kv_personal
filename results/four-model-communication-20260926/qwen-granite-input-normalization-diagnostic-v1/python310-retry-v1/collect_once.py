"""One metadata-only collection after clean child exit; preserve raw bytes first."""

from pathlib import Path
import hashlib
import json
import subprocess
import time
import types

ROOT = Path(__file__).resolve().parent


def main():
    path = ROOT / "operate_normalization.py"
    raw = path.read_bytes()
    assert (
        hashlib.sha256(raw).hexdigest()
        == "48206b8973ae8bf61670999ed47e70d504b53d7b35ef93ce523f10ee312846e2"
    )
    op = types.ModuleType("reviewed_normalization_retry_operator")
    op.__file__ = str(path)
    exec(compile(raw, str(path), "exec"), op.__dict__)
    d = op.accepted_operator()
    t = d.transport()
    snap = t.Snapshots()
    config_raw, cb = snap.get(ROOT / "protocol-gh200-v1.json")
    config = json.loads(config_raw)
    assert (
        cb["sha256"]
        == "9f706b792b6d7dc897dbfaaf2a3831ac3ecafbd06b99f7017d90bcfb64bf40ee"
    )
    collector_raw, collector_binding = snap.get(ROOT / "collect_normalization.py")
    assert (
        collector_binding["sha256"]
        == config["code"]["collector"]["sha256"]
        == "d53dd24f11b7612a58ccc08cfbf9ad2feec4771e4ba183a94d87ec0d13ad4a76"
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
    collector = types.ModuleType("frozen_normalization_collector")
    collector.__file__ = str(ROOT / "collect_normalization.py")
    exec(compile(collector_raw, collector.__file__, "exec"), collector.__dict__)
    collector.validate_collected(result["metadata"], result["physical"], config=config)
    snap.revalidate()
    proof = dict(
        schema="normalization-collection-root-replay/v1",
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
