"""Offline, provenance-preserving Inkling timing reduction; never calls a model.

Config contains native [{name, path (glob), arm}], online_root and optional
sync [{remote, local}] entries. Sync copies only native attempts/config JSON from
R2. --watch-seconds runs a bounded CPU-only publisher; each generation is hashed
and its manifest uploaded last. Successful raw samples are never synthesized.
"""
from __future__ import annotations

import argparse
import csv
import fcntl
import glob
import hashlib
import io
import json
import math
import os
import statistics
import subprocess
import tarfile
import time
from pathlib import Path

DAY = (1024, 4096, 8192, 16384, 32768, 65536, 131072, 262144)
NIGHT = (524288, 1048575)
METRICS = {
    "client_ttft_ms": "client clock through first emitted SSE token; includes transport",
    "engine_prefill_ms": "isolated native vLLM prefill counter delta, verified exactly one cold request",
    "native_server_ttft_ms": "isolated native vLLM server TTFT counter delta",
    "server_elapsed_to_first_token_ms": "online handler entry to pre-SSE emit; includes pipeline and audit IO",
    "prefill_to_logits_ms": "receiver monotonic start before pipeline to synchronized terminal logits before sampling",
}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def number(value):
    return value if type(value) in (int, float) and math.isfinite(value) and value >= 0 else None


def normalize(raw, *, run, arm, deployment, source, native=False):
    metrics = raw.get("metrics", {})
    terminal = raw.get("receipt", {}).get("terminal", {})
    row = {"run": run, "arm": arm, "id": raw.get("item_id", raw.get("uid")),
           "context_tokens": raw.get("context_tokens", raw.get("prompt_tokens")),
           "input_ids_sha256": raw.get("input_ids_sha256"), "prompt_sha256": raw.get("prompt_sha256"),
           "status": raw.get("status"), "error": raw.get("error"), "source": source,
           "source_record_sha256": digest(raw), "deployment_ref": deployment,
           "prefill_basis": terminal.get("prefill_timing", {}).get("basis"),
           "prefill_missing_reason": terminal.get("prefill_timing", {}).get("reason"),
           "client_ttft_ms": number(raw.get("ttft_ms") if native else raw.get("client_ttft_ms")),
           "engine_prefill_ms": number(metrics.get("engine_prefill_ms")) if native and metrics.get("verified") is True else None,
           "native_server_ttft_ms": number(metrics.get("server_ttft_ms")) if native and metrics.get("verified") is True else None,
           "server_elapsed_to_first_token_ms": None if native else number(raw.get("server_elapsed_to_first_token_ms")),
           "prefill_to_logits_ms": None if native else number(raw.get("prefill_to_logits_ms")),
           "native_counter_verified": metrics.get("verified") is True if native else None}
    if not row["id"] or not row["input_ids_sha256"] or type(row["context_tokens"]) is not int:
        raise ValueError(f"Missing sample identity: {source}")
    if not native and row["status"] == "ok":
        receipt = raw.get("receipt", {})
        if receipt.get("deployment_sha256") != deployment or receipt.get("input_ids_sha256") != row["input_ids_sha256"]:
            raise ValueError(f"Receipt identity mismatch: {source}")
    return row


def collect(config):
    rows, deployments, expected, artifacts, events = [], {}, [], {}, []
    for spec in config.get("native", []):
        for directory in sorted(glob.glob(spec["path"], recursive=True)):
            root = Path(directory)
            if not (root / "config.json").exists():
                continue
            cfg = read(root / "config.json")
            dep = digest(cfg)
            deployments[dep] = cfg
            run = spec["name"] + ":" + str(root)
            artifacts[str(root / "config.json")] = sha(root / "config.json")
            for uid in cfg.get("schedule_ids", []):
                expected.append({"run": run, "arm": spec["arm"], "id": uid,
                                 "context_tokens": int(uid.rsplit("-", 1)[1])})
            path = root / "attempts.jsonl"
            if path.exists():
                # A writer may be midway through the final JSONL record.
                data = path.read_bytes()
                artifacts[str(path)] = hashlib.sha256(data).hexdigest()
                for line in data.splitlines(keepends=True):
                    if not line.endswith(b"\n"):
                        continue
                    rows.append(normalize(json.loads(line), run=run, arm=spec["arm"], deployment=dep,
                                          source=str(path), native=True))
    root = Path(config["online_root"])
    for n in DAY + NIGHT:
        window = "daytime" if n in DAY else "overnight"
        profile = f"{window}-{n}"
        for stream in range(3):
            expected.append({"run": profile, "arm": "mapped", "id": f"realtext-{stream}-{n}", "context_tokens": n})
        outcome = root / f"{profile}-outcome.json"
        if outcome.exists():
            events.append({"profile": profile, "source": str(outcome), "sha256": sha(outcome), "outcome": read(outcome)})
    for profile in config.get("paired_profiles", []):
        path = root / "plans" / (profile + ".json")
        if path.exists():
            job = read(path)["items"][0]
            expected.append({"run": profile, "arm": "native-small", "id": job["uid"],
                             "context_tokens": len(job["boundary"]["input_ids"])})
            artifacts[str(path)] = sha(path)
    for directory in sorted((root / "profiles").glob("*/*-results")):
        if not (directory / "deployment.json").exists():
            continue
        dep = read(directory / "deployment.json")
        key = dep["deployment_sha256"]
        deployments[key] = dep
        artifacts[str(directory / "deployment.json")] = sha(directory / "deployment.json")
        plan = read(directory / "plan.json")
        artifacts[str(directory / "plan.json")] = sha(directory / "plan.json")
        jobs = {job["uid"]: job for job in plan["items"]}
        if directory.name == "paired-results":
            for uid, job in jobs.items():
                expected.append({"run": directory.parent.name, "arm": "native-small", "id": uid,
                                 "context_tokens": len(job["boundary"]["input_ids"])})
        for path in sorted(directory.glob("*.json")):
            if path.name in {"plan.json", "deployment.json", "summary.json"} or path.name.startswith("._"):
                continue
            raw = read(path)
            if "uid" not in raw:
                continue
            job = jobs[raw["uid"]]
            if digest(job["boundary"]["input_ids"]) != raw["input_ids_sha256"]:
                raise ValueError(f"Frozen plan token hash mismatch: {path}")
            artifacts[str(path)] = sha(path)
            rows.append(normalize(raw, run=directory.parent.name, arm=raw["arm"], deployment=key, source=str(path)))
    for pattern in config.get("outcomes", []):
        for path in sorted(glob.glob(pattern, recursive=True)):
            events.append({"source": path, "sha256": sha(path), "outcome": read(path)})
    # Keep infrastructure attempts separately; never count them as public samples.
    infrastructure = []
    for path in sorted((root / "profiles").glob("*/nonpublic-smoke/summary.json")):
        infrastructure.append({"source": str(path), "sha256": sha(path), "summary": read(path)})
    return rows, deployments, expected, artifacts, events, infrastructure


def reduce(rows, deployments, expected, artifacts=None, events=None, infrastructure=None):
    seen = set()
    for row in rows:
        key = (row["run"], row["arm"], row["id"])
        if key in seen:
            raise ValueError(f"Duplicate public sample (not independent): {key}")
        seen.add(key)
    summaries = []
    keys = {(r["run"], r["arm"], r["context_tokens"]) for r in rows + expected}
    for run, arm, length in sorted(keys):
        subset = [r for r in rows if (r["run"], r["arm"], r["context_tokens"]) == (run, arm, length)]
        wanted = {r["id"] for r in expected if (r["run"], r["arm"], r["context_tokens"]) == (run, arm, length)}
        actual = {r["id"] for r in subset}
        if wanted and actual - wanted:
            raise ValueError(f"Unexpected public IDs: {actual - wanted}")
        result = {"run": run, "arm": arm, "context_tokens": length,
                  "window": "daytime" if length <= 262144 else "overnight", "expected": len(wanted),
                  "attempts": len(subset), "independent_ids": len(actual),
                  "successful": sum(r["status"] == "ok" for r in subset),
                  "failed": sum(r["status"] != "ok" for r in subset),
                  "unattempted": len(wanted - actual), "unattempted_ids": sorted(wanted - actual)}
        for metric in METRICS:
            values = [r[metric] for r in subset if r["status"] == "ok" and r[metric] is not None]
            result[metric + "_count"] = len(values)
            result[metric + "_median"] = statistics.median(values) if values else None
        summaries.append(result)
    comparisons = []
    for mapped in (r for r in rows if r["arm"] == "mapped" and r["status"] == "ok"):
        for native in (r for r in rows if r["arm"] in {"native-small", "small-native"} and r["status"] == "ok"
                       and r["id"] == mapped["id"]):
            same = native["deployment_ref"] == mapped["deployment_ref"]
            reason = None
            if native["input_ids_sha256"] != mapped["input_ids_sha256"] or native["context_tokens"] != mapped["context_tokens"]:
                reason = "input identity differs"
            elif not same:
                reason = "different deployment; descriptive external reference only"
            for metric in ("client_ttft_ms", "prefill_to_logits_ms"):
                why = reason
                if native[metric] is None or not mapped[metric]:
                    why = why or "metric missing"
                if metric == "prefill_to_logits_ms" and (not mapped["prefill_basis"] or native["prefill_basis"] != mapped["prefill_basis"]):
                    why = why or "prefill measurement basis differs or missing"
                comparisons.append({"id": mapped["id"], "context_tokens": mapped["context_tokens"], "metric": metric,
                                    "native_run": native["run"], "mapped_run": mapped["run"],
                                    "input_ids_sha256": mapped["input_ids_sha256"],
                                    "native_ms": native[metric], "mapped_ms": mapped[metric],
                                    "native_over_mapped": native[metric] / mapped[metric] if why is None else None,
                                    "reason": why, "same_deployment": same})
    ratios = []
    for key in sorted({(r["mapped_run"], r["context_tokens"], r["metric"]) for r in comparisons if r["native_over_mapped"] is not None}):
        pairs = [r for r in comparisons if (r["mapped_run"], r["context_tokens"], r["metric"]) == key and r["native_over_mapped"] is not None]
        ratios.append({"run": key[0], "context_tokens": key[1], "metric": key[2], "paired_ids": [r["id"] for r in pairs],
                       "pairs": len(pairs), "median_paired_native_over_mapped": statistics.median(r["native_over_mapped"] for r in pairs)})
    coverage = []
    for arm in ("small-native", "mini-native", "mapped"):
        for length in DAY + NIGHT:
            wanted = {f"realtext-{i}-{length}" for i in range(3)}
            subset = [r for r in rows if r["arm"] == arm and r["context_tokens"] == length]
            attempted = {r["id"] for r in subset}
            succeeded = {r["id"] for r in subset if r["status"] == "ok"}
            coverage.append({"arm": arm, "context_tokens": length, "expected_ids": sorted(wanted),
                             "attempted_ids": sorted(attempted), "successful_ids": sorted(succeeded),
                             "failed_ids": sorted(attempted - succeeded), "unattempted_ids": sorted(wanted - attempted)})
    return {"format": "inkling-timing-comparison-v1", "fixed_public_coverage": coverage, "preliminary": True, "metric_definitions": METRICS,
            "limits": "No ratios across deployments or timing scopes. No sum of independent phases. N=3 or fewer per length. Failed initialization is separate from public request failures.",
            "samples": rows, "per_length": summaries, "paired_ratios": ratios, "comparisons": comparisons,
            "deployments": deployments, "source_sha256": artifacts or {}, "profile_outcomes": events or [],
            "profile_initialization_or_execution_errors": sum(bool(e.get("outcome", {}).get("error")) for e in events or [] if "profile" in e),
            "infrastructure_smokes": infrastructure or []}


def atomic(path, data):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def write_report(report, output):
    output.mkdir(parents=True, exist_ok=True)
    atomic(output / "report.json", (json.dumps(report, indent=2, allow_nan=False) + "\n").encode())
    for name, rows in (("samples", report["samples"]), ("per-length", report["per_length"]), ("ratios", report["paired_ratios"])):
        stream = io.StringIO()
        if rows:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        atomic(output / (name + ".csv"), stream.getvalue().encode())
    manifest = {"report_sha256": sha(output / "report.json"), "files": {p.name: sha(p) for p in sorted(output.iterdir())
                if p.name in {"report.json", "samples.csv", "per-length.csv", "ratios.csv"}}}
    atomic(output / "manifest.json", (json.dumps(manifest, indent=2) + "\n").encode())
    return manifest


def publish(output, remote, manifest):
    # Immutable snapshots prevent partially updated public generations.
    target = remote.rstrip("/") + "/snapshots/" + manifest["report_sha256"]
    for name in [*manifest["files"], "manifest.json"]:
        subprocess.run(["rclone", "copyto", str(output / name), target + "/" + name], check=True, timeout=120)
        body = subprocess.check_output(["rclone", "cat", target + "/" + name], timeout=120)
        if hashlib.sha256(body).hexdigest() != sha(output / name):
            raise ValueError(f"R2 readback mismatch: {name}")
    latest = {"snapshot": target, **manifest}
    atomic(output / "latest.json", (json.dumps(latest, indent=2) + "\n").encode())
    subprocess.run(["rclone", "copyto", str(output / "latest.json"), remote.rstrip("/") + "/latest.json"], check=True, timeout=120)


def extract_native_archive(archive, output):
    """Read selected regular JSON members only; never trust archive paths/links."""
    with tarfile.open(archive, "r:gz") as bundle:
        for member in bundle:
            name = Path(member.name)
            if not member.isfile() or name.is_absolute() or ".." in name.parts:
                continue
            if name.name not in {"config.json", "attempts.jsonl", "status.json"} and not name.name.endswith(".outcome.json"):
                continue
            target = output / name
            target.parent.mkdir(parents=True, exist_ok=True)
            with bundle.extractfile(member) as stream:
                atomic(target, stream.read())


def sync_sources(config):
    for sync in config.get("sync", []):
        subprocess.run(["rclone", "copy", sync["remote"], sync["local"], "--include", "attempts.jsonl", "--include", "config.json",
                        "--include", "status.json", "--include", "*.outcome.json", "--include", "**/attempts.jsonl",
                        "--include", "**/config.json", "--include", "**/*.outcome.json", "--include", "**/status.json"],
                       check=True, timeout=180)
    for spec in config.get("archives", []):
        dest = Path(spec["local"])
        marker = dest / "archive.sha256"
        if marker.exists():
            continue
        parent, name = spec["remote"].rsplit("/", 1)
        available = subprocess.check_output(["rclone", "lsf", parent + "/"], text=True, timeout=60).splitlines()
        if name not in available:
            continue
        dest.mkdir(parents=True, exist_ok=True)
        archive = dest / "source.tar.gz"
        subprocess.run(["rclone", "copyto", spec["remote"], str(archive)], check=True, timeout=600)
        extract_native_archive(archive, dest)
        atomic(marker, (sha(archive) + "\n").encode())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--publish-r2")
    parser.add_argument("--watch-seconds", type=int, default=0)
    parser.add_argument("--interval", type=int, default=60)
    args = parser.parse_args()
    if args.watch_seconds < 0 or args.interval < 1:
        parser.error("nonnegative duration and positive interval required")
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "publisher.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        end = time.monotonic() + args.watch_seconds
        previous = None
        while True:
            try:
                config = read(args.config)
                sync_sources(config)
                report = reduce(*collect(config))
                report["reducer_sha256"] = sha(__file__)
                report["source_config_sha256"] = sha(args.config)
                report["archive_sha256"] = {spec["remote"]: (Path(spec["local"]) / "archive.sha256").read_text().strip()
                    for spec in config.get("archives", []) if (Path(spec["local"]) / "archive.sha256").exists()}
                manifest = write_report(report, args.output)
                if args.publish_r2 and previous != manifest["report_sha256"]:
                    publish(args.output, args.publish_r2, manifest)
                previous = manifest["report_sha256"]
                status = {"state": "published" if args.publish_r2 else "reduced", "pid": os.getpid(),
                          "report_sha256": previous, "samples": len(report["samples"]), "updated_unix": time.time()}
            except Exception as exc:
                status = {"state": "error", "pid": os.getpid(), "error": repr(exc), "updated_unix": time.time()}
                if not args.watch_seconds:
                    raise
            atomic(args.output / "status.json", (json.dumps(status) + "\n").encode())
            print(json.dumps(status), flush=True)
            if time.monotonic() >= end:
                break
            time.sleep(min(args.interval, max(0, end - time.monotonic())))


if __name__ == "__main__":
    main()
