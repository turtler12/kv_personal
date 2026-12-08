"""Match all 64 routed requests to isolated, optimized native Small on original prompt IDs."""

import argparse
import fcntl
import gzip
import hashlib
import json
import subprocess as sp
import tarfile
import time
from pathlib import Path

from scripts import inkling_vllm_native_timing as native
from scripts.inkling_compact_timing_runner import gpu_idle, save


def collect(root, plan):
    assert plan["plan_sha256"] == "2837f7b788336c5244f3113b097747cf2c71b2e71f6d9478e879561689875d93"
    assert len({j["uid"] for j in plan["items"]}) == len(plan["items"]) == 64
    report = []
    for j in plan["items"]:
        b = j["boundary"]
        ids = b["input_ids"]
        uid = j["uid"]
        assert native.sha(native.canonical(ids)) == b["input_ids_sha256"]
        key = native.sha(native.canonical(uid))
        with (root / (key + ".intent.json")).open("x") as f:
            json.dump(dict(uid=uid, original_sha256=b["input_ids_sha256"]), f)
        before = native.fetch("/metrics")
        native.native(native.metrics(before))
        row = native.stream_request(
            dict(input_ids=ids, id=uid, prompt_sha256=b["prompt_sha256"]), return_token_ids=True
        )
        deadline = time.monotonic() + 20
        while True:
            after = native.fetch("/metrics")
            e = native.metric_evidence(native.metrics(before), native.metrics(after), len(ids))
            if e["verified"] or time.monotonic() >= deadline:
                break
            time.sleep(0.25)
        row["metrics"] = e
        row["first_token_ids"] = [
            t for frame in row["frames"] for c in frame.get("choices", []) for t in (c.get("token_ids") or [])
        ]
        for name, txt in [("before", before), ("after", after)]:
            with gzip.open(root / (key + "." + name + ".metrics.gz"), "wt") as f:
                f.write(txt)
        save(root / (key + ".json"), row)
        if row["status"] != "ok" or len(row["first_token_ids"]) != 1:
            raise RuntimeError("failed native stream: " + uid + " " + str(row.get("error")))
        report.append(
            dict(
                uid=uid,
                original_sha256=b["input_ids_sha256"],
                tokens=len(ids),
                ttft_ms=row["ttft_ms"],
                server_prefill_ms=e["engine_prefill_ms"],
                server_prefill_verified=e["verified"],
                first_token=row["first_token_ids"][0],
            )
        )
    save(
        root / "summary.json",
        dict(
            n=len(report),
            scope="optimized standalone Small TP8, same 64 original inputs",
            plan_sha256=plan["plan_sha256"],
            rows=report,
            total_ttft_ms=sum(r["ttft_ms"] for r in report),
        ),
    )


def run(root):
    base = root.parent
    target = base / "lexical-panel-timing"
    root.mkdir(exist_ok=True)
    lease = (base / "postqa-gpu.lock").open("a")
    save(root / "status.json", dict(stage="waiting_for_first_lexical_panel"))
    while not (target / "profiles/32768/outcome.json").exists():
        time.sleep(10)
    while True:
        try:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            time.sleep(10)
            continue
        if gpu_idle():
            break
        fcntl.flock(lease, fcntl.LOCK_UN)
        time.sleep(10)
    native.configure_profile("small")
    native.CONTAINER = "inkling-standalone-panel-small"
    native.URL = "http://127.0.0.1:18866"
    with (root / "intent.json").open("x") as f:
        json.dump(dict(n=64, planned="cold native Small, stock compiled vLLM"), f)
    cid = sp.check_output(
        [
            "sudo",
            "-n",
            "docker",
            "run",
            "-d",
            "--name",
            native.CONTAINER,
            "--gpus",
            "all",
            "--ipc=host",
            "-p",
            "127.0.0.1:18866:8000",
            "-v",
            str(base / "models/Small") + ":/models/Small:ro",
            native.IMAGE,
            "/models/Small",
            "--served-model-name",
            native.MODEL,
            "--tensor-parallel-size",
            "8",
            "--max-model-len",
            "262145",
            "--gpu-memory-utilization",
            "0.96",
            "--max-num-seqs",
            "1",
            "--no-enable-prefix-caching",
            "--enable-chunked-prefill",
            "--reasoning-parser",
            "inkling",
            "--language-model-only",
        ],
        text=True,
    ).strip()
    try:
        save(root / "status.json", dict(stage="loading_isolated_small", cid=cid))
        deadline = time.monotonic() + 1800
        while time.monotonic() < deadline:
            assert (
                sp.check_output(
                    ["sudo", "-n", "docker", "inspect", cid, "--format", "{{.State.Running}}"], text=True
                ).strip()
                == "true"
            )
            try:
                if native.fetch("/health") is not None:
                    break
            except OSError:
                time.sleep(5)
        else:
            raise TimeoutError("standalone server startup")
        save(root / "deployment.json", native.deployment())
        save(root / "status.json", dict(stage="timing64", cid=cid))
        collect(root, json.loads((target / "inputs.json").read_text())["plan"])
    finally:
        sp.run(["sudo", "-n", "docker", "stop", "-t", "20", cid], check=True, stdout=sp.DEVNULL)
        with (root / "server.log").open("w") as f:
            sp.run(["sudo", "-n", "docker", "logs", cid], stdout=f, stderr=sp.STDOUT, check=True)
        fcntl.flock(lease, fcntl.LOCK_UN)
    pkg = root / "standalone-panel.tar.gz"
    with tarfile.open(pkg, "w:gz") as tf:
        for p in sorted(root.iterdir()):
            if p != pkg and p.is_file():
                tf.add(p, arcname=p.name)
    dest = "r2:onetriangle-research/inkling-2/mini-to-small/day2-20261208/latency/standalone-panel64/standalone-panel.tar.gz"
    sp.run(["rclone", "copyto", "--immutable", str(pkg), dest], check=True)
    rb = sp.check_output(["rclone", "cat", dest])
    d = hashlib.sha256(rb).hexdigest()
    assert d == hashlib.sha256(pkg.read_bytes()).hexdigest()
    save(
        root / "verified.json",
        dict(
            readback_verified=True,
            bytes=len(rb),
            sha256=d,
            archive=dest,
            summary_sha256=hashlib.sha256((root / "summary.json").read_bytes()).hexdigest(),
        ),
    )
    save(root / "status.json", dict(stage="complete", n=64))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    a = p.parse_args()
    try:
        run(a.root)
    except Exception as e:
        save(a.root / "status.json", dict(stage="error", error=repr(e)))
        raise
