"""CPU-only explicit timing export and receipt-last immutable R2 readback.

The secondary uses the existing restricted results-only rsync route. No model
requests, tensor stores, SSH material, or nonselected host files are exported.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import subprocess as sp
import tarfile
import time
from pathlib import Path


def sha(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def save(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def export(root, destination, *, length=32768, require_run_terminal=True):
    status = root / "status.json"
    profile = root / "profiles" / str(length)
    outcome = profile / "outcome.json"
    if (
        not status.is_file()
        or not outcome.is_file()
        or (require_run_terminal and json.loads(status.read_text()).get("stage") != "terminal")
    ):
        return False
    destination.mkdir(parents=True, exist_ok=True)
    receipt = destination / "complete.json"
    if receipt.exists():
        old = json.loads(receipt.read_text())
        if old["source_outcome_sha256"] != sha(outcome):
            raise ValueError("published source outcome changed")
        return True
    optional = [root / name for name in ("seed32-gate.json", "capacity-provenance.json", "selection-optimization-audit.json") if (root / name).exists()]
    files = {
        str(p.relative_to(root)): p
        for p in [
            root / "config.json",
            status,
            root / "quality-gate.json",
            root / "quality-audit.log",
            *optional,
            *sorted(profile.glob("*.json")),
            *sorted(profile.glob("*.log")),
            *sorted((profile / "measurements").glob("*.json")),
        ]
    }
    # The staged immutable git archive supplies exact executable source.
    files["source-code.tar.gz"] = root / "code.tar.gz"
    for path in files.values():
        if path.is_symlink() or not path.is_file():
            raise ValueError("missing/nonregular selected evidence file")
    temporary = destination / "evidence.tar.tmp"
    entries = {}
    before = sha(outcome)
    with tarfile.open(temporary, "w") as archive:
        for name, source in sorted(files.items()):
            data = source.read_bytes()
            info = tarfile.TarInfo(name)
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
            entries[name] = dict(sha256=hashlib.sha256(data).hexdigest(), bytes=len(data))
    if sha(outcome) != before:
        raise ValueError("source outcome changed during export")
    temporary.replace(destination / "evidence.tar")
    save(
        receipt,
        dict(
            format="inkling-selective32k-export-v1" if length == 32768 else "inkling-selective-sweep-export-v1",
            profile_length=length,
            archive_sha256=sha(destination / "evidence.tar"),
            archive_bytes=(destination / "evidence.tar").stat().st_size,
            source_outcome_sha256=sha(outcome),
            files=entries,
            scope=f"three original{length} native/bounded-service pairs; <1024 context is native pre-donor fallback; no sealed release",
            excluded="tensor stores, secrets, SSH keys",
        ),
    )
    return True


def copy_readback(source, remote):
    sp.run(["rclone", "copyto", "--immutable", "--checksum", str(source), remote], check=True)
    value = hashlib.sha256()
    process = sp.Popen(["rclone", "cat", remote], stdout=sp.PIPE)
    for block in iter(lambda: process.stdout.read(1024 * 1024), b""):
        value.update(block)
    if process.wait() != 0 or value.hexdigest() != sha(source):
        raise ValueError("R2 full readback mismatch")


def comparison(root, config):
    """Compare matching client TTFT only, preserving deployment differences."""
    samples = []
    with tarfile.open(root / "evidence.tar") as archive:
        for member in archive.getmembers():
            if "/measurements/" in member.name and member.name.endswith(".json"):
                value = json.load(archive.extractfile(member))
                if all(k in value for k in ("uid", "arm", "nonce", "status")):
                    samples.append(value)
    seen = [(r["uid"], r["arm"]) for r in samples]
    if len(seen) != len(set(seen)):
        raise ValueError("duplicate timing samples")
    reference_path = Path(config["standalone_reference"]) if config.get("standalone_reference") else None
    reference = []
    if reference_path is not None and reference_path.exists():
        if sha(reference_path) != config["standalone_sha256"]:
            raise ValueError("archived standalone reference changed")
        reference = [json.loads(line) for line in reference_path.read_text().splitlines() if line.strip()]
    lookup = {(r["item_id"], r["input_ids_sha256"]): r for r in reference if r["status"] == "ok"}
    paired = []
    for uid in sorted({r["uid"] for r in samples}):
        good = {r["arm"]: r for r in samples if r["uid"] == uid and r["status"] == "ok"}
        native = good.get("native-small")
        candidates = [r for arm, r in good.items() if arm in {"selective-transfer", "native-fallback"}]
        if len(candidates) != 1:
            continue
        row = candidates[0]
        matched = bool(
            native
            and native["original_input_ids_sha256"] == row["original_input_ids_sha256"]
            and native["deployment_sha256"] == row["deployment_sha256"]
        )
        old = lookup.get((uid, row["original_input_ids_sha256"]))
        paired.append(
            dict(
                uid=uid,
                original_input_ids_sha256=row["original_input_ids_sha256"],
                candidate_arm=row["arm"],
                service_client_ttft_ms=row["client_ttft_ms"],
                same_deployment_native_client_ttft_ms=native["client_ttft_ms"] if matched else None,
                same_deployment_native_over_service=native["client_ttft_ms"] / row["client_ttft_ms"]
                if matched
                else None,
                historical_standalone_native_client_ttft_ms=old["ttft_ms"] if old else None,
                historical_standalone_over_service=old["ttft_ms"] / row["client_ttft_ms"] if old else None,
                original_raw32k_repeated=False,
            )
        )
    return dict(
        format="inkling-selective-sweep-comparison-v1",
        samples=samples,
        paired=paired,
        historical_standalone_sha256=sha(reference_path) if reference else None,
        historical_standalone_configuration=json.loads(Path(config["standalone_config"]).read_text())
        if reference and config.get("standalone_config")
        else None,
        historical_comparison_scope="same exact original IDs/client first-token interval; different deployment, descriptive",
        metrics="full client TTFT separate from receiver prefill-to-logits; no inferred pure engine prefill",
        fallback_is_not_transfer=True,
        no_confirmation_release=True,
    )


def publish(config, *, pull=True):
    root = Path(config["cache"])
    root.mkdir(parents=True, exist_ok=True)
    if (root / "publication.json").exists():
        return True
    if pull:
        sp.run(
            [
                "rsync",
                "-rt",
                "--partial",
                "--delay-updates",
                "-e",
                config["rsync_ssh"],
                config["primary"] + ":" + config.get("source", "selective-timing-export") + "/",
                str(root) + "/",
            ],
            check=True,
        )
    if not (root / "complete.json").is_file():
        return False
    receipt = json.loads((root / "complete.json").read_text())
    archive = root / "evidence.tar"
    if (
        receipt["format"] not in {"inkling-selective32k-export-v1", "inkling-selective-sweep-export-v1"}
        or sha(archive) != receipt["archive_sha256"]
        or archive.stat().st_size != receipt["archive_bytes"]
    ):
        raise ValueError("transferred archive differs")
    with tarfile.open(archive) as tar:
        entries = tar.getmembers()
        if len(entries) != len(receipt["files"]) or {m.name for m in entries} != set(receipt["files"]):
            raise ValueError("archive members differ")
        for member in entries:
            if not member.isfile() or Path(member.name).is_absolute() or ".." in Path(member.name).parts:
                raise ValueError("unexpected archive path/type")
            item = receipt["files"][member.name]
            value = hashlib.sha256()
            with tar.extractfile(member) as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    value.update(block)
            if member.size != item["bytes"] or value.hexdigest() != item["sha256"]:
                raise ValueError("archive member hash mismatch")
    remote = config["r2"].rstrip("/")
    copy_readback(archive, remote + "/evidence.tar")
    copy_readback(root / "complete.json", remote + "/complete.json")
    comparison_sha = None
    if config.get("make_comparison"):
        save(root / "comparison.json", comparison(root, config))
        copy_readback(root / "comparison.json", remote + "/comparison.json")
        comparison_sha = sha(root / "comparison.json")
    result = dict(
        comparison_sha256=comparison_sha,
        remote=remote,
        archive_sha256=sha(archive),
        manifest_sha256=sha(root / "complete.json"),
        full_archive_and_member_readback_verified=True,
        receipt_last=True,
    )
    save(root / "verified.json", result)
    copy_readback(root / "verified.json", remote + "/verified.json")
    save(root / "publication.json", result)
    return True


def sweep(config, mode):
    if mode == "export-sweep":
        done = [
            export(Path(config["root"]), Path(config["export"]) / str(n), length=n, require_run_terminal=False)
            for n in config["lengths"]
        ]
    else:
        root = Path(config["cache"])
        root.mkdir(parents=True, exist_ok=True)
        sp.run(
            [
                "rsync",
                "-rt",
                "--partial",
                "--delay-updates",
                "-e",
                config["rsync_ssh"],
                config["primary"] + ":selective-sweep-export/",
                str(root) + "/",
            ],
            check=True,
        )
        done = [
            publish(dict(config, cache=str(root / str(n)), r2=config["r2"].rstrip("/") + "/" + str(n)), pull=False)
            for n in config["lengths"]
        ]
    return all(done)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["export", "publish", "export-sweep", "publish-sweep"])
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    status = Path(config["status"])
    status.parent.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + 172800
    while time.monotonic() < deadline:
        try:
            if args.mode.endswith("-sweep"):
                done = sweep(config, args.mode)
            else:
                done = (
                    export(Path(config["root"]), Path(config["export"])) if args.mode == "export" else publish(config)
                )
            save(status, dict(stage="complete" if done else "waiting", pid=os.getpid()))
            if done:
                return
        except (OSError, ValueError, sp.CalledProcessError) as error:
            save(status, dict(stage="waiting_or_failed", error=repr(error), pid=os.getpid()))
        time.sleep(30)
    save(status, dict(stage="expired", pid=os.getpid()))


if __name__ == "__main__":
    main()
