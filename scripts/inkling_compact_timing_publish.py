"""CPU-only completed-profile export and immutable R2 timing publication.

Export explicitly selects timing JSON/logs/config, never tensor stores or SSH
credentials. The secondary pulls only the approved results subtree. Completed
profiles are immutable, SHA-verified on pull, uploaded with --immutable, then
fully downloaded and SHA-verified before the completion receipt is published.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import shutil
import statistics
import subprocess
import time
import uuid
from pathlib import Path


def sha(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    tmp.write_text(json.dumps(value, sort_keys=True, indent=2) + "\n")
    tmp.replace(path)


def export_completed(config):
    destination = Path(config["export"])
    destination.mkdir(parents=True, exist_ok=True)
    completed = []
    for backend, root_string in config["runs"].items():
        if backend not in {"file-staged", "gpu-pooled"}:
            raise ValueError("unknown timing backend")
        root = Path(root_string)
        for outcome in sorted((root / "profiles").glob("*/outcome.json")):
            profile = outcome.parent
            if not profile.name.isdigit():
                raise ValueError("invalid profile length")
            output = destination / backend / profile.name
            if (output / "complete.json").is_file():
                if json.loads((output / "complete.json").read_text())["source_outcome_sha256"] != sha(outcome):
                    raise ValueError("completed source outcome changed")
                completed.append(str(output))
                continue
            files = {"config.json": root / "config.json"}
            for path in [*profile.glob("*.json"), *profile.glob("*.log"), *profile.glob("measurements/*.json")]:
                if path.is_symlink() or not path.is_file():
                    raise ValueError("timing evidence must be regular files")
                files["profile/" + str(path.relative_to(profile))] = path
            before = sha(outcome)
            temporary = destination / (".incoming-" + uuid.uuid4().hex)
            temporary.mkdir()
            entries = {}
            for relative, source in sorted(files.items()):
                target = temporary / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, target)
                entries[relative] = dict(sha256=sha(target), bytes=target.stat().st_size)
            if sha(outcome) != before:
                raise ValueError("source outcome changed during export")
            save(temporary / "complete.json", dict(format="inkling-compact-timing-export-v1", backend=backend,
                 length=int(profile.name), source_outcome_sha256=before, files=entries,
                 excluded="tensor storage, credentials; only explicit timing config/JSON/log files"))
            output.parent.mkdir(parents=True, exist_ok=True)
            temporary.rename(output)
            completed.append(str(output))
    return completed


def verify_export(root):
    manifest = json.loads((root / "complete.json").read_text())
    if manifest.get("format") != "inkling-compact-timing-export-v1":
        raise ValueError("unknown timing export")
    for relative, item in manifest["files"].items():
        path = Path(relative)
        if path.is_absolute() or ".." in path.parts:
            raise ValueError("export path traversal")
        value = root / path
        if value.is_symlink() or not value.is_file() or value.stat().st_size != item["bytes"] or sha(value) != item["sha256"]:
            raise ValueError("timing export bytes differ")
    return manifest


def read_samples(root):
    samples = []
    for path in sorted((root / "profile/measurements").glob("*.json")):
        value = json.loads(path.read_text())
        if all(key in value for key in ("arm", "uid", "status", "nonce")):
            samples.append(value)
    return samples


def reduce_profiles(roots):
    profiles, samples, pairs, planned = [], [], [], {}
    by_length = {}
    for root in roots:
        root = Path(root)
        manifest = verify_export(root)
        outcome = json.loads((root / "profile/outcome.json").read_text())
        backend, length = manifest["backend"], manifest["length"]
        run_config = json.loads((root / "config.json").read_text())
        planned.setdefault(backend, set()).update(p["length"] for p in run_config.get("profiles", []))
        rows = read_samples(root)
        deployment_path = root / "profile/measurements/deployment.json"
        deployment = json.loads(deployment_path.read_text()) if deployment_path.exists() else None
        expected = [f"realtext-{i}-{length}" for i in range(3)]
        seen = set()
        for row in rows:
            key = (row["uid"], row["arm"])
            if key in seen or row["uid"] not in expected or row["arm"] not in {"native-small", "compact-wide"}:
                raise ValueError("unexpected/duplicate timing sample")
            seen.add(key)
            samples.append(dict(backend=backend, length=length, **row))
        arms = {}
        for arm in ("native-small", "compact-wide"):
            actual = [r for r in rows if r["arm"] == arm]
            good = [r for r in actual if r["status"] == "ok"]
            metrics = {}
            for field in ("client_ttft_ms", "prefill_to_logits_ms", "pure_engine_prefill_ms"):
                values = [r[field] for r in good if isinstance(r.get(field), (int, float))]
                metrics[field] = dict(samples=len(values), median=statistics.median(values) if values else None)
            arms[arm] = dict(attempted=len(actual), successful=len(good), failed=len(actual) - len(good),
                             unattempted_ids=[uid for uid in expected if (uid, arm) not in seen], metrics=metrics)
        profile = dict(backend=backend, length=length, outcome=outcome, arms=arms, deployment=deployment,
                       export_sha256=sha(root / "complete.json"))
        profiles.append(profile)
        by_length.setdefault(length, {})[backend] = (profile, rows)
        for uid in expected:
            match = {r["arm"]: r for r in rows if r["uid"] == uid and r["status"] == "ok"}
            if len(match) != 2:
                continue
            native, mapped = match["native-small"], match["compact-wide"]
            valid = (native["original_input_ids_sha256"] == mapped["original_input_ids_sha256"]
                     and native["deployment_sha256"] == mapped["deployment_sha256"])
            pairs.append(dict(backend=backend, length=length, uid=uid,
                original_input_ids_sha256=native["original_input_ids_sha256"],
                native_over_compact_client_ttft=native["client_ttft_ms"] / mapped["client_ttft_ms"] if valid else None,
                reason=None if valid else "prompt or resident deployment differs"))
    comparisons = []
    for length, backends in sorted(by_length.items()):
        for uid in [f"realtext-{i}-{length}" for i in range(3)]:
            found = {backend: next((r for r in rows if r["uid"] == uid and r["arm"] == "compact-wide" and r["status"] == "ok"), None)
                     for backend, (_, rows) in backends.items()}
            old, new = found.get("file-staged"), found.get("gpu-pooled")
            same = bool(old and new and old["original_input_ids_sha256"] == new["original_input_ids_sha256"]
                        and old["compact_input_ids_sha256"] == new["compact_input_ids_sha256"]
                        and all(old["memory"].get(k) == new["memory"].get(k) for k in ("bins", "native_evidence_spans", "native_suffix_tokens")))
            # Different engines/instances may have different placement. Report
            # observed raw values and semantic agreement, not an unearned ratio.
            comparisons.append(dict(length=length, uid=uid,
                file_staged_client_ttft_ms=old["client_ttft_ms"] if old else None,
                gpu_pooled_client_ttft_ms=new["client_ttft_ms"] if new else None,
                exact_prompt_and_evidence_agree=same,
                first_token_agree=old["token_ids"] == new["token_ids"] if old and new else None,
                ratio=None, reason="cross-instance comparison is descriptive; use within-profile native paired ratios"
                      if old and new else "matching successful baseline or pooled sample unavailable"))
    return dict(format="inkling-compact-timing-comparison-v1", profiles=profiles, samples=samples, paired=pairs,
                backend_comparison=comparisons,
                uncompleted_profiles=[dict(backend=b, length=n, status="no completed profile artifact yet")
                    for b, lengths in sorted(planned.items()) for n in sorted(lengths)
                    if not any(p["backend"] == b and p["length"] == n for p in profiles)],
                metrics="client TTFT and receiver prefill-to-logits remain separate; pure engine prefill unavailable unless measured",
                semantics="compact virtual memory plus verbatim evidence; cold native opening charged per compact request")


def copy_and_verify(source, remote):
    subprocess.run(["rclone", "copyto", "--immutable", str(source), remote], check=True)
    process = subprocess.Popen(["rclone", "cat", remote], stdout=subprocess.PIPE)
    value = hashlib.sha256()
    for chunk in iter(lambda: process.stdout.read(1024 * 1024), b""):
        value.update(chunk)
    if process.wait() != 0 or value.hexdigest() != sha(source):
        raise ValueError("R2 full readback differs")


def publish_once(config):
    cache = Path(config["cache"])
    cache.mkdir(parents=True, exist_ok=True)
    # Caller supplies the project-scoped read-only forced-rsync SSH command;
    # the primary destination is fixed to the approved results subdirectory.
    subprocess.run(["rsync", "-rt", "--partial", "--delay-updates", "-e", config["rsync_ssh"],
                    config["primary"] + ":compact-timing-export/", str(cache) + "/"], check=True)
    roots = sorted(path.parent for path in cache.glob("*/*/complete.json"))
    for root in roots:
        manifest = verify_export(root)
        key = manifest["backend"] + "/" + str(manifest["length"])
        marker = Path(config["receipts"]) / (key.replace("/", "-") + ".json")
        current_sha = sha(root / "complete.json")
        if marker.exists():
            if json.loads(marker.read_text())["export_sha256"] != current_sha:
                raise ValueError("published profile changed")
            continue
        prefix = config["r2"].rstrip("/") + "/profiles/" + key
        for relative in sorted(manifest["files"]):
            copy_and_verify(root / relative, prefix + "/" + relative)
        copy_and_verify(root / "complete.json", prefix + "/complete.json")
        save(marker, dict(export_sha256=current_sha, remote=prefix, full_readback_verified=True))
    if roots:
        report = reduce_profiles(roots)
        content = json.dumps(report, sort_keys=True, indent=2) + "\n"
        report_sha = hashlib.sha256(content.encode()).hexdigest()
        directory = Path(config["receipts"]) / "reports" / report_sha
        if not (directory / "published.json").exists():
            directory.mkdir(parents=True, exist_ok=True)
            (directory / "report.json").write_text(content)
            out = io.StringIO()
            writer = csv.DictWriter(out, fieldnames=["backend", "length", "uid", "arm", "status", "client_ttft_ms", "prefill_to_logits_ms", "pure_engine_prefill_ms"])
            writer.writeheader()
            writer.writerows({key: row.get(key) for key in writer.fieldnames} for row in report["samples"])
            (directory / "samples.csv").write_text(out.getvalue())
            prefix = config["r2"].rstrip("/") + "/reports/" + report_sha
            for name in ("report.json", "samples.csv"):
                copy_and_verify(directory / name, prefix + "/" + name)
            receipt = dict(report_sha256=report_sha, remote=prefix, full_readback_verified=True,
                           files={name: sha(directory / name) for name in ("report.json", "samples.csv")})
            save(directory / "verified.json", receipt)
            copy_and_verify(directory / "verified.json", prefix + "/verified.json")
            save(directory / "published.json", receipt)
            save(Path(config["receipts"]) / "latest.json", receipt)
    return len(roots)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["export", "publish"])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--duration-seconds", type=int, default=172800)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    status = Path(config["status"])
    started = time.monotonic()
    while time.monotonic() - started < args.duration_seconds:
        try:
            count = export_completed(config) if args.mode == "export" else publish_once(config)
            save(status, dict(stage="watching", completed=count, pid=os.getpid(), updated_unix=time.time()))
        except Exception as exc:
            save(status, dict(stage="error_retrying", error=repr(exc), pid=os.getpid(), updated_unix=time.time()))
        time.sleep(30)
    save(status, dict(stage="bounded_monitor_finished", pid=os.getpid()))


if __name__ == "__main__":
    main()
