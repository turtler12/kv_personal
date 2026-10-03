"""Recover only the missing log, preserving its carriage returns byte-for-byte."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import collect_parity


def main() -> None:
    root = Path(__file__).resolve().parent
    destination = root / "retrieved-v1"
    expected = {
        "exit.json", "launch.json", "run-v1/WORK-COMPLETE.json",
        "run-v1/cleanup.json", "run-v1/diagnostic-report.json",
    }
    observed = {str(p.relative_to(destination)) for p in destination.rglob("*") if p.is_file()}
    if observed != expected:
        raise ValueError("partial metadata inventory changed")
    script = collect_parity.SCRIPT.replace(
        "files[name]=path.read_text(); bindings[name]=bind(path)",
        "bindings[name]=bind(path)\n        if name=='run.log': files[name]=path.read_bytes().decode('utf-8')",
    ).replace(
        "if len(files)!=6 or sum(len(v.encode()) for v in files.values())>2*1024*1024:",
        "if len(bindings)!=6 or sum(v['bytes'] for v in bindings.values())>2*1024*1024:",
    )
    names = ("PLAN.md", "parity_diagnostic.py", "launch_parity_v2.py")
    installed = {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in names}
    result = collect_parity.operate._remote_python(
        "gh200", script,
        [str(collect_parity.operate.REMOTE_ROOT / "parity-diagnostic-v1"), json.dumps(installed)],
        timeout=120,
    )
    payload = json.loads(result.stdout)
    if set(payload["files"]) != {"run.log"}:
        raise ValueError("recovery transferred unexpected files")
    for name in expected:
        data = (destination / name).read_bytes()
        bound = payload["closure"]["files"][name]
        if len(data) != bound["bytes"] or hashlib.sha256(data).hexdigest() != bound["sha256"]:
            raise ValueError("prior preserved metadata changed")
    data = payload["files"]["run.log"].encode()
    bound = payload["closure"]["files"]["run.log"]
    if len(data) != bound["bytes"] or hashlib.sha256(data).hexdigest() != bound["sha256"]:
        raise ValueError("raw log transport changed")
    with (destination / "run.log").open("xb") as stream:
        stream.write(data)
    receipt = payload["closure"]
    receipt["recovery"] = {
        "reason": "Original Path.read_text normalized log carriage returns; five JSON files were already preserved exactly.",
        "metadata_files_transferred_this_recovery": ["run.log"],
        "previous_json_files_reused_without_retransfer": sorted(expected),
        "collector_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    with (root / "physical-closure-v1.json").open("x") as stream:
        json.dump(receipt, stream, indent=2, sort_keys=True)
        stream.write("\n")
    print(json.dumps({"verdict": receipt["verdict"], "files": len(receipt["files"]),
                      "bytes": sum(v["bytes"] for v in receipt["files"].values())}))


if __name__ == "__main__":
    main()
