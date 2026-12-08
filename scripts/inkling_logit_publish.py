"""Audit actual top128+other terminals, then publish immutable nonpublic evidence."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import subprocess
import tarfile
import time
from pathlib import Path
from statistics import fmean

PLAN = "761573f2bd7fd674b79c9af86a160c7a302227b1a52838a9d4b1983b021b4be9"
PREFIX = "r2:onetriangle-research/inkling-2/mini-to-small/day2-20261208/adapters/logit-distillation-v1"
GATES = (0.0, 0.5, 1.0, 1.5)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode()).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_text())


def save(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, sort_keys=True, indent=2) + "\n")
    temporary.replace(path)


def require(value, message):
    if not value:
        raise ValueError(message)


def partition(logs):
    require(len(logs) == 128 and all(math.isfinite(x) and x <= 0 for x in logs), "invalid support logprobs")
    mass = math.fsum(math.exp(x) for x in logs)
    require(mass <= 1 + 2e-6, "invalid probability mass")
    other = max(1 - mass, 1e-12)
    normalization = mass + other
    return [x - math.log(normalization) for x in logs] + [math.log(other / normalization)]


def kl(teacher, student):
    p, q = partition(teacher), partition(student)
    return max(0.0, math.fsum(math.exp(a) * (a - b) for a, b in zip(p, q, strict=True)))


def audit(root, expected_plan=PLAN):
    plan, report, adapter = (read(root / x) for x in ("plan.json", "report.json", "adapter.json"))
    require(
        plan["plan_sha256"] == expected_plan == digest({k: v for k, v in plan.items() if k != "plan_sha256"}),
        "changed plan",
    )
    require(report["plan_sha256"] == adapter["plan_sha256"] == expected_plan, "result plan mismatch")
    jobs = {j["uid"]: j for j in plan["items"]}
    require(len(jobs) == 30, "require 30 independent documents")
    teachers, students = {}, {}
    for role, records in (("teacher", teachers), ("student", students)):
        for path in sorted((root / "logits" / role).glob("*.json")):
            row = read(path)
            job = jobs[row["uid"]]
            b = row["boundary"]
            require(b in (0, 1) and row["status"] == "ok" and row["terminal_count"] == 1, "incomplete terminal")
            require(row["plan_sha256"] == expected_plan and row["role"] == role, "foreign terminal")
            require(
                row["document_input_ids_sha256"] == job["distillation"]["document_input_ids_sha256"],
                "document mismatch",
            )
            ids = (
                job["distillation"]["teacher_ids"][: 4096 + 64 * b]
                if role == "teacher"
                else job["boundary"]["input_ids"] + (job["distillation"]["continuation_extension"] if b else [])
            )
            require(
                row["actual_input_ids"] == ids and row["actual_input_ids_sha256"] == digest(ids),
                "terminal content mismatch",
            )
            require(
                row["original_terminal_offset"] == job["distillation"]["boundaries"][b], "terminal position mismatch"
            )
            require(len(row["token_ids"]) == len(set(row["token_ids"])) == 128, "invalid support")
            partition(row["logprobs"])
            key = (row["uid"], b) if role == "teacher" else (row["uid"], b, row["alpha"])
            require(key not in records, "duplicate terminal")
            records[key] = row
    require(set(teachers) == {(u, b) for u in jobs for b in (0, 1)}, "missing teachers")
    for (uid, b, _), row in students.items():
        teacher = teachers[uid, b]
        require(
            row["token_ids"] == row["requested_logprob_token_ids"] == teacher["token_ids"], "student support differs"
        )
        require({r["rank"] for r in row["load_receipts"]} == set(range(8)), "missing target rank receipts")
        job = jobs[uid]
        n, length = job["prefix_length"], len(row["actual_input_ids"])
        for receipt in row["load_receipts"]:
            require(
                receipt["prefill_complete"]
                and receipt["prefix_length"] == n
                and receipt["prompt_length"] == length
                and receipt["prefix_sha256"] == digest(row["actual_input_ids"][:n])
                and receipt["native_tokens_expected"]
                == receipt["native_tokens_scheduled"]
                == receipt["native_tokens_observed"]
                == length - n,
                "invalid suffix receipt",
            )
        require(
            math.isclose(row["kl"], kl(teacher["logprobs"], row["logprobs"]), abs_tol=1e-9, rel_tol=1e-9), "KL differs"
        )
    expected_students = set()
    means = {}
    selected = report["alpha"]
    for split, count in (("fit", 18), ("tune", 6), ("excluded", 6)):
        uids = [u for u, j in jobs.items() if j["distillation"]["split"] == split]
        require(len(uids) == count and set(uids) == set(plan["declaration"]["split"][split]), "split mismatch")
        alphas = (
            GATES
            if split == "fit"
            else tuple(dict.fromkeys([1.0, selected]))
            if split == "tune" or report["tune_accepted"]
            else (1.0,)
        )
        means[split] = {}
        docs = {r["uid"]: r["kl"] for r in report[split]["documents"]}
        require(set(docs) == set(uids), "score document mismatch")
        for a in alphas:
            values = []
            for uid in uids:
                keys = [(uid, b, a) for b in (0, 1)]
                expected_students.update(keys)
                require(all(k in students for k in keys), "missing student")
                value = fmean(students[k]["kl"] for k in keys)
                require(math.isclose(docs[uid][str(a)], value, abs_tol=1e-9), "document mean differs")
                values.append(value)
            means[split][str(a)] = fmean(values)
        require(means[split] == report[split]["means"], "split mean differs")
    require(set(students) == expected_students, "extra student requests")
    chosen = min(GATES, key=lambda a: (means["fit"][str(a)], abs(a - 1), a))
    accepted = chosen != 1 and means["tune"][str(chosen)] < means["tune"]["1.0"]
    improves = accepted and means["excluded"][str(chosen)] < means["excluded"]["1.0"]
    require(
        selected == chosen and report["tune_accepted"] == accepted and report["excluded_improves"] == improves,
        "invalid selection",
    )
    choice, decision = read(root / "frozen-fit-choice.json"), read(root / "frozen-tune-decision.json")
    require(
        choice["alpha"] == decision["alpha"] == chosen and decision["accepted"] == accepted, "frozen decisions differ"
    )
    require(
        adapter["alpha"] == chosen and adapter["eligible"] == (improves and chosen != 0), "invalid gate eligibility"
    )
    require(
        report["native_teacher_terminals"] == 60 and report["student_terminals"] == len(students),
        "terminal count mismatch",
    )
    return dict(
        plan_sha256=expected_plan,
        native_teacher_terminals=60,
        student_terminals=len(students),
        independent_documents=30,
        boundaries_per_document=2,
        alpha=chosen,
        tune_accepted=accepted,
        excluded_improves=improves,
        eligible=adapter["eligible"],
        means=means,
        objective="native top128 plus normalized other categorical KL; not full-vocabulary KL",
        public_requests=0,
        raw_probabilities_recomputed=True,
    )


def copy_verified(path, remote):
    subprocess.run(["rclone", "copyto", "--immutable", str(path), remote], check=True)
    process = subprocess.Popen(["rclone", "cat", remote], stdout=subprocess.PIPE)
    h = hashlib.sha256()
    for chunk in iter(lambda: process.stdout.read(1024 * 1024), b""):
        h.update(chunk)
    require(process.wait() == 0 and h.hexdigest() == sha(path), "R2 full readback mismatch")


def publish(run, output):
    output.mkdir(parents=True, exist_ok=True)
    with (output / "publisher.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        result = audit(run / "results")
        save(output / "audit.json", result)
        files = {
            str(p.relative_to(run)): p
            for p in sorted((run / "results").rglob("*.json"))
            if "incomplete-map-recovery" not in p.parts and not p.is_symlink()
        }
        for name in (
            "engine.json",
            "assets/manifest.json",
            "recovery-mirror24/deployment.json",
            "recovery-mirror24/prior/owned-container.json",
            "mirror24-recovery-code.tar.gz",
        ):
            path = run / name
            require(path.is_file(), "missing recovery provenance: " + name)
            files[name] = path
        archive = output / "evidence.tar.gz"
        if not archive.exists():
            with tarfile.open(archive.with_suffix(".tmp"), "w:gz") as tar:
                for name, path in files.items():
                    tar.add(path, arcname=name, recursive=False)
            archive.with_suffix(".tmp").replace(archive)
        manifest = dict(
            files={n: dict(sha256=sha(p), bytes=p.stat().st_size) for n, p in files.items()},
            archive_sha256=sha(archive),
            audit=result,
            tensor_files="retained on source; receipts and original ridge lineage archived",
        )
        # Check every archive member against current immutable inputs, also on resume.
        with tarfile.open(archive) as tar:
            require(set(tar.getnames()) == set(files), "archive member mismatch")
            for member in tar.getmembers():
                require(
                    member.isfile()
                    and hashlib.sha256(tar.extractfile(member).read()).hexdigest()
                    == manifest["files"][member.name]["sha256"],
                    "archive changed",
                )
        save(output / "manifest.json", manifest)
        for name, path in (
            ("evidence.tar.gz", archive),
            ("manifest.json", output / "manifest.json"),
            ("audit.json", output / "audit.json"),
            ("adapter.json", run / "results/adapter.json"),
            ("report.json", run / "results/report.json"),
        ):
            copy_verified(path, PREFIX + "/" + name)
        receipt = dict(
            status="verified",
            prefix=PREFIX,
            archive_sha256=sha(archive),
            manifest_sha256=sha(output / "manifest.json"),
            adapter_sha256=sha(run / "results/adapter.json"),
            report_sha256=sha(run / "results/report.json"),
            full_download_verified=True,
            audit=result,
        )
        save(output / "verified.json", receipt)
        copy_verified(output / "verified.json", PREFIX + "/verified.json")
        return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--wait-seconds", type=int, default=0)
    args = parser.parse_args()
    deadline = time.monotonic() + args.wait_seconds
    while not (args.run / "results/report.json").exists():
        if time.monotonic() >= deadline:
            raise TimeoutError("no completed distribution fit")
        time.sleep(30)
    print(json.dumps(publish(args.run, args.output)))


if __name__ == "__main__":
    main()
