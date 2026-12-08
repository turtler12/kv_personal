"""Private three-case post-hoc linked-evidence screen; immutable native controls.

The GPU runtime sees only the original plan and predicted input digests. Gold
and native answers enter the CPU verifier/scorer only, never source selection.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import shutil
import subprocess as sp
import tarfile
from pathlib import Path

from scripts.inkling_compact_timing_runner import save
from scripts.inkling_long_quality_runner import acquire
from scripts.inkling_selective_timing_runner import run_profile

PLAN = "9b61928fe8b607a06afca2efd1d12d077db15d881195fc6d15b3244daa69a29c"
BASELINE_RECEIPT = "3a6aa01d90dabed522fd6562d18f71564d3cf488035b1dc068a65349c63c5296"
CHECKPOINT = "485065f8099b4abf9582553f2a25f38e1f4af20c69e90f548d2d57f596ff4b80"
MODULE = "kvt_vllm.inkling_linked_runtime"
SCOPE = "linked-evidence-64k-repair-screen-v1"
WINDOW = 65536


FOLLOWUP_SHA = "f579eced9df5c0bb362c000bccfda233a1c7c29f84ebb3afcf6858b5e4e64ce3"


def verify_followup(root, bundle, window):
    manifest = root / "long6-freeze.json"
    if window not in {131072, 262144} or sha(manifest) != FOLLOWUP_SHA:
        raise ValueError("unregistered linked transfer window")
    frozen = {
        uid: {k: ref[k] for k in ("donor", "receiver", "control", "spans")}
        for uid, ref in read(manifest)["cases"].items()
        if ref["window"] == window
    }
    if len(frozen) != 3 or frozen != bundle["freeze"]:
        raise ValueError("candidate geometry differs from the predeclared long6 cases")


def scope_at(window):
    return SCOPE if window == WINDOW else "linked-evidence-long6-v1"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def jobs(plan, window=WINDOW):
    if plan["plan_sha256"] != PLAN or digest({k: v for k, v in plan.items() if k != "plan_sha256"}) != PLAN:
        raise ValueError("original long9 plan changed")
    chosen = [j for j in plan["items"] if j["declared_window"] == window]
    if (
        len(plan["items"]) != 9
        or len(chosen) != 3
        or {j["source_task"] for j in chosen} != {"niah_single_1", "vt", "fwe"}
    ):
        raise ValueError("not the unchanged canonical window triplet")
    return {j["uid"]: j for j in chosen}


def freeze_bundle(original, tokenizer, window=WINDOW):
    from kvt_vllm.inkling_linked_evidence import select

    plan = original["plan"]
    frozen = {}
    for uid, job in jobs(plan, window).items():
        actual = select(job, tokenizer)
        frozen[uid] = dict(
            donor=digest(actual["selective"]["donor_input_ids"]),
            receiver=digest(actual["boundary"]["input_ids"]),
            control=digest(actual["replay"]["compressed_input_ids"]),
            spans=actual["memory"]["native_evidence_spans"],
        )
    return dict(plan=plan, freeze=frozen, windows=[window])


def copy_baseline(preliminary, original, destination, receipt_sha=BASELINE_RECEIPT):
    """Copy only bytes pinned by the already published original64K receipt."""
    if sha(preliminary / "verified.json") != receipt_sha:
        raise ValueError("foreign preliminary native receipt")
    receipt = read(preliminary / "verified.json")
    if not receipt.get("readback_verified") or not receipt.get("preliminary"):
        raise ValueError("native controls lack verified publication")
    destination.mkdir(parents=True, exist_ok=True)
    for name, expected in receipt["files"].items():
        if Path(name).name != name or sha(preliminary / name) != expected:
            raise ValueError("preliminary native bytes changed")
        shutil.copy2(preliminary / name, destination / name)
    shutil.copy2(preliminary / "verified.json", destination / "verified.json")
    hashes = read(preliminary / "source-hashes.json")
    for name, expected in hashes.items():
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts or sha(original / relative) != expected:
            raise ValueError("original native evidence differs: " + name)
        target = destination / "source" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(original / relative, target)
    return hashes


def baseline_records(root, plan, window=WINDOW, receipt_sha=BASELINE_RECEIPT):
    from scripts.inkling_confirmation_length import verify_stock
    from scripts.inkling_confirmation_release import MINI_REVISION, SMALL_REVISION
    from scripts.inkling_long_quality_score import scored_answer, verify_mapped_answer

    receipt = read(root / "verified.json")
    if sha(root / "verified.json") != receipt_sha or not receipt["readback_verified"]:
        raise ValueError("baseline receipt changed")
    for name, expected in receipt["files"].items():
        if sha(root / name) != expected:
            raise ValueError("baseline publication changed")
    members = {}
    for name, expected in read(root / "source-hashes.json").items():
        p = root / "source" / name
        if sha(p) != expected:
            raise ValueError("baseline physical evidence changed")
        if name.endswith(".json"):
            members[name] = read(p)
        elif name.endswith(".metrics.gz"):
            members[name] = p.read_bytes()
    if members["runtime-only.json"]["plan"] != plan:
        raise ValueError("candidate and native original plans differ")
    selected = jobs(plan, window)
    rows = [json.loads(line) for line in (root / "paired.jsonl").read_text().splitlines() if line.strip()]
    if len(rows) != 3 or {r["uid"] for r in rows} != set(selected):
        raise ValueError("baseline triplet incomplete")
    deployment = members[f"profiles/{window}/measurements/deployment.json"]
    clocks, stock = verify_stock(members, selected, PLAN, window, deployment["small"]["hostname"])
    for row in rows:
        job = selected[row["uid"]]
        uid = job["uid"]
        if (
            row["original_input_ids_sha256"] != job["boundary"]["input_ids_sha256"]
            or row["source_task"] != job["source_task"]
        ):
            raise ValueError("native question mismatch")
        for arm, revision in (("mini", MINI_REVISION), ("small", SMALL_REVISION), ("routed", SMALL_REVISION)):
            answer = row["answers"][arm]
            raw = answer["raw_request"]
            if arm == "routed":
                source = f"profiles/{window}/measurements/" + digest([uid, "answer", "routed"]) + ".json"
                frozen = members["runtime-only.json"]["routes"]
                ids = verify_mapped_answer(raw, frozen["routes"][uid], digest([frozen["donor_policy"], CHECKPOINT]))
            else:
                source = (
                    f"standalone/{window}/{arm}/measurements/" + digest([uid, "answer", "standalone-" + arm]) + ".json"
                )
                ids = job["boundary"]["input_ids"]
            if raw != members[source]:
                raise ValueError("published answer is not the actual native record")
            rescored = scored_answer(
                raw, job, dict(references=row["references"]), arm, expected_ids=ids, revision=revision
            )
            if any(
                rescored[k] != answer[k]
                for k in ("score", "reference_metric_score", "raw_output_ids", "answer", "finish")
            ):
                raise ValueError("official baseline scoring differs")
        row["stock_client_ttft_ms"] = clocks[uid]
    return {r["uid"]: r for r in rows}, stock


def prepare(original, preliminary, tokenizer, output, window=WINDOW, receipt_sha=BASELINE_RECEIPT):
    from tokenizers import Tokenizer

    from kvt_vllm.inkling_linked_evidence import POLICY

    tok = Tokenizer.from_file(str(tokenizer))
    tok.no_padding()
    tok.no_truncation()
    bundle = freeze_bundle(read(original / "runtime-only.json"), tok, window)
    if window != WINDOW:
        verify_followup(output, bundle, window)
    path = output / "runtime-only.json"
    if path.exists() and read(path) != bundle:
        raise ValueError("prepared linked inputs changed")
    save(path, bundle)
    copy_baseline(preliminary, original, output / "baseline", receipt_sha)
    baseline_records(output / "baseline", bundle["plan"], window, receipt_sha)
    save(
        output / "quality-gate.json",
        dict(
            valid=True,
            scope=scope_at(window),
            original_plan_sha256=PLAN,
            runtime_file_sha256=sha(path),
            freeze_sha256=digest(bundle["freeze"]),
            policy=POLICY,
            checkpoint_sha256=CHECKPOINT,
            original_preliminary_receipt_sha256=receipt_sha,
            post_hoc_development_repair=window == WINDOW,
            sealed_access=False,
            confirmation_release_authority=False,
            new_native_controls=0,
            predicted_requests=dict(timing=3, mapped=3, evidence_only=3),
            generation=dict(max_tokens=128, temperature=0, seed=42),
        ),
    )


def receiver_proof_view(record, deployment, *, timing):
    """Bind raw timing loads directly; /generate has no answer-only metadata."""
    terminal = record["terminal"]
    small = deployment["small"]
    if timing:
        loads = terminal["load_receipts"]
        if sorted(p["rank"] for p in loads) != list(range(8)) or any(p["identity"] != small["identity"] for p in loads):
            raise ValueError("timing receiver load identity differs")
        # Only the proof validator receives this view. Persisted raw timing is
        # untouched; its identity evidence is the eight actual worker loads.
        return dict(record, terminal=dict(terminal, identity=small["identity"]))
    if terminal["identity"] != small["identity"] or terminal["deployment_sha256"] != small["deployment_sha256"]:
        raise ValueError("receiver deployment receipt differs")
    return record


def score(root, tokenizer):
    from tokenizers import Tokenizer

    from kvt_vllm.inkling_linked_evidence import POLICY, select
    from scripts.inkling_confirmation_release import SMALL_REVISION, verify_deployment
    from scripts.inkling_long_quality_score import scored_answer, verify_mapped_answer

    bundle = read(root / "runtime-only.json")
    gate = read(root / "quality-gate.json")
    window = bundle["windows"][0]
    if window != WINDOW:
        verify_followup(root, bundle, window)
    if (
        sha(root / "runtime-only.json") != gate["runtime_file_sha256"]
        or set(bundle) != {"plan", "freeze", "windows"}
        or bundle["windows"] != [window]
    ):
        raise ValueError("runtime-only freeze changed")
    selected = jobs(bundle["plan"], window)
    tok = Tokenizer.from_file(str(tokenizer))
    tok.no_padding()
    tok.no_truncation()
    if freeze_bundle(dict(plan=bundle["plan"]), tok, window) != bundle:
        raise ValueError("linked input regeneration differs")
    originals, stock = baseline_records(
        root / "baseline", bundle["plan"], window, gate["original_preliminary_receipt_sha256"]
    )
    directory = root / "profiles" / str(window) / "measurements"
    deployment, summary = read(directory / "deployment.json"), read(directory / "summary.json")
    adapter = digest([POLICY, CHECKPOINT])
    if (
        not summary["complete"]
        or summary["plan_sha256"] != PLAN
        or summary["scope"] != scope_at(window)
        or summary["policy"] != POLICY
    ):
        raise ValueError("incomplete or foreign linked screen")
    expected = {
        (uid, arm, digest([uid, arm]) + ".json") for uid in selected for arm in ("timing", "mapped", "evidence_only")
    }
    observed = [(r["uid"], r["arm"], r["file"]) for r in summary["records"]]
    if len(observed) != 9 or set(observed) != expected:
        raise ValueError("linked results repeat or omit a declared request")
    if (
        deployment["adapter_id"] != adapter
        or deployment["freeze_sha256"] != digest(bundle["freeze"])
        or deployment["plan_sha256"] != PLAN
    ):
        raise ValueError("linked adapter/input identity changed")
    identity = verify_deployment(dict(deployment, batch_size=1), dict(donor_policy=POLICY), mini_world=4)
    if deployment["small"]["hostname"] != stock["hostname"]:
        raise ValueError("historical stock comparison is on another host")
    paired = []
    for uid, job in selected.items():
        actual = select(job, tok)
        frozen = bundle["freeze"][uid]
        route = dict(
            bounded_donor_ids_sha256=frozen["donor"],
            bounded_donor_tokens=len(actual["selective"]["donor_input_ids"]),
            forced_receiver_ids_sha256=frozen["receiver"],
            forced_native_evidence_spans=frozen["spans"],
        )
        records = {
            arm: read(directory / (digest([uid, arm]) + ".json")) for arm in ("timing", "mapped", "evidence_only")
        }
        answers = dict(originals[uid]["answers"])
        for arm, record in records.items():
            if (
                record["uid"] != uid
                or record["arm"] != arm
                or record["scope"] != scope_at(window)
                or record["policy"] != POLICY
                or record["original_input_ids_sha256"] != job["boundary"]["input_ids_sha256"]
            ):
                raise ValueError("linked result belongs to another request")
            proof_record = receiver_proof_view(record, deployment, timing=arm == "timing")
            if arm != "evidence_only":
                target = verify_mapped_answer(proof_record, route, adapter)
                if (
                    record["deployment_sha256"] != identity
                    or record["native_head_amortized"]
                    or len(record["selective"]["donor_input_ids"]) > POLICY["donor_total_budget"]
                ):
                    raise ValueError("candidate omitted cold head/donor work or changed policy")
            else:
                target = actual["replay"]["compressed_input_ids"]
                if (
                    record["actual_target_input_ids"] != target
                    or digest(target) != frozen["control"]
                    or record["terminal"]["load_receipts"]
                ):
                    raise ValueError("evidence-only control differs or injected hidden state")
            if arm == "timing":
                if (
                    not math.isfinite(record["client_ttft_ms"])
                    or record["client_ttft_ms"] <= 0
                    or len(record["token_ids"]) != 1
                    or record["terminal"]["token_ids"] != record["token_ids"]
                ):
                    raise ValueError("candidate lacks actual streamed first-token timing")
            else:
                answers["linked_" + arm] = scored_answer(
                    record,
                    job,
                    dict(references=originals[uid]["references"]),
                    arm,
                    expected_ids=target,
                    revision=SMALL_REVISION,
                )
        mapped, control = answers["linked_mapped"], answers["linked_evidence_only"]
        native = answers["small"]
        flags = []
        if native["score"] == 1 and mapped["score"] < 1:
            flags.append("lost_native_full_credit")
        if mapped["score"] < control["score"]:
            flags.append("mapped_loses_same_evidence_control")
        if any(a["cap_reached"] for a in answers.values()):
            flags.append("generation_cap_reached")
        timing = records["timing"]
        paired.append(
            dict(
                uid=uid,
                source_task=job["source_task"],
                original_input_ids_sha256=job["boundary"]["input_ids_sha256"],
                actual_original_tokens=len(job["boundary"]["input_ids"]),
                question_messages=job["messages"],
                references=originals[uid]["references"],
                answers=answers,
                flags=flags,
                timing=timing,
                stock_client_ttft_ms=originals[uid]["stock_client_ttft_ms"],
                stock_over_linked_ttft=originals[uid]["stock_client_ttft_ms"] / timing["client_ttft_ms"],
            )
        )
    if window != WINDOW:
        for row in paired:
            audit = row["timing"]["original_router"]
            if audit["route"] != "transfer" or not (
                0 < audit["full_original_cpu_routing_ms"] <= row["timing"]["client_ttft_ms"]
            ):
                raise ValueError("full context dispatch was not charged inside the cold candidate measurement")
    out = root / "quality"
    out.mkdir(exist_ok=True)
    (out / "paired.jsonl").write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in paired))
    arms = list(paired[0]["answers"])
    save(
        out / "summary.json",
        dict(
            scope=scope_at(window),
            n=3,
            declared_window=window,
            post_hoc_development_repair=window == WINDOW,
            mean_score={a: sum(r["answers"][a]["score"] for r in paired) / 3 for a in arms},
            stock_total_ms=sum(r["stock_client_ttft_ms"] for r in paired),
            linked_total_ms=sum(r["timing"]["client_ttft_ms"] for r in paired),
            stock_over_linked_total=sum(r["stock_client_ttft_ms"] for r in paired)
            / sum(r["timing"]["client_ttft_ms"] for r in paired),
            lost_native_full_credit=sum("lost_native_full_credit" in r["flags"] for r in paired),
            comparison_scope="same frozen original IDs and host; historical stock compiled native controls, separately measured candidate",
            plan_sha256=PLAN,
            policy=POLICY,
            mapper_sha256=adapter,
            confirmation_release_authority=False,
            official_website_score_claim=False,
            source_files={
                str(p.relative_to(root)): sha(p)
                for p in root.rglob("*")
                if p.is_file() and (p.is_relative_to(directory) or p.is_relative_to(root / "baseline"))
            },
        ),
    )


def cpu_stage(config, name):
    root = Path(config["output"])
    command = [
        "sudo",
        "-n",
        "docker",
        "run",
        "--rm",
        "--runtime=runc",
        "--cpus=4",
        "--memory=16g",
        "-e",
        "NVIDIA_VISIBLE_DEVICES=void",
        "-e",
        "CUDA_VISIBLE_DEVICES=",
        "-e",
        "PYTHONPATH=/work",
        "-v",
        config["code"] + ":/work:ro",
        "-v",
        str(root) + ":/result",
        "-v",
        config["models"] + "/Mini/tokenizer.json:/tokenizer.json:ro",
        "-v",
        config["original"] + ":/original:ro",
        "-v",
        config["preliminary"] + ":/preliminary:ro",
        "--entrypoint",
        "python3",
        config["image"],
        "-m",
        "scripts.inkling_linked_screen",
        name,
        "--output",
        "/result",
        "--tokenizer",
        "/tokenizer.json",
    ]
    if name == "prepare":
        command += [
            "--original",
            "/original",
            "--preliminary",
            "/preliminary",
            "--window",
            str(config["profiles"][0]["length"]),
            "--receipt-sha",
            config.get("receipt_sha", BASELINE_RECEIPT),
        ]
    with (root / (name + ".log")).open("w") as log:
        sp.run(command, stdout=log, stderr=sp.STDOUT, check=True)


def publish(config, root):
    window = config["profiles"][0]["length"]
    archive = root / "linked-evidence.tar.gz"
    if not archive.exists():
        with tarfile.open(archive.with_suffix(".partial"), "w:gz") as tf:
            for p in sorted(root.rglob("*")):
                if (
                    p.is_file()
                    and not p.is_relative_to(root / "code")
                    and p.suffix in {".json", ".jsonl", ".log", ".gz"}
                    and p not in {archive, root / "verified.json"}
                ):
                    tf.add(p, arcname=p.relative_to(root))
        archive.with_suffix(".partial").replace(archive)
    dest = config["archive"].rstrip("/") + "/linked-evidence.tar.gz"
    sp.run(["rclone", "copyto", "--immutable", str(archive), dest], check=True)
    with sp.Popen(["rclone", "cat", dest], stdout=sp.PIPE) as process:
        h = hashlib.sha256()
        for block in iter(lambda: process.stdout.read(2**20), b""):
            h.update(block)
        if process.wait() or h.hexdigest() != sha(archive):
            raise ValueError("private R2 readback differs")
    save(
        root / "verified.json",
        dict(
            readback_verified=True,
            archive=dest,
            sha256=sha(archive),
            bytes=archive.stat().st_size,
            source_revision=config["source_revision"],
            scope=scope_at(window),
            confirmation_release_authority=False,
            quality_complete=(root / "quality/summary.json").exists(),
            files={
                str(p.relative_to(root)): sha(p)
                for p in root.rglob("*")
                if p.is_file()
                and not p.is_relative_to(root / "code")
                and p.suffix in {".json", ".jsonl", ".gz"}
                and p not in {root / "verified.json", root / "status.json", archive}
            },
        ),
    )
    sp.run(
        [
            "rclone",
            "copyto",
            "--immutable",
            str(root / "verified.json"),
            config["archive"].rstrip("/") + "/verified.json",
        ],
        check=True,
    )


def run(config):
    root = Path(config["output"])
    root.mkdir(parents=True, exist_ok=True)
    with (root / "supervisor.lock").open("a") as own:
        fcntl.flock(own, fcntl.LOCK_EX | fcntl.LOCK_NB)
        cpu_stage(config, "prepare")
        cfg = dict(
            config,
            inputs=str(root / "runtime-only.json"),
            backend_module=MODULE,
            separate_profile_stores=True,
            panel_intent=dict(
                planned_prompt_ids=list(read(root / "runtime-only.json")["freeze"]),
                planned_native_controls=0,
                planned_selective_requests=6,
                planned_evidence_only_requests=3,
                bounded_donor_forwards=6,
                additional_native_head_captures=6,
                planned_candidate_arm="linked-evidence-post-hoc-repair",
                source_full_original_prompt_forwards=0,
                max_donor_tokens=1024,
                confirmation_release_authority=False,
            ),
        )
        save(root / "status.json", dict(stage="queued_for_shared_gpu_lease", new_model_requests=0))
        with acquire(cfg, root):
            save(root / "status.json", dict(stage="running_three_case_screen"))
            run_profile(cfg, cfg["profiles"][0], root)
        outcome = read(root / "profiles" / str(cfg["profiles"][0]["length"]) / "outcome.json")
        if outcome["status"] != "complete":
            raise RuntimeError(outcome)
        save(root / "status.json", dict(stage="gpu_released_scoring"))
        cpu_stage(cfg, "score")
        publish(cfg, root)
        save(root / "status.json", dict(stage="complete", readback_verified=True, confirmation_release_authority=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["prepare", "score", "run"])
    p.add_argument("--config", type=Path)
    p.add_argument("--window", choices=[65536, 131072, 262144], default=WINDOW, type=int)
    p.add_argument("--receipt-sha", default=BASELINE_RECEIPT)
    p.add_argument("--original", type=Path)
    p.add_argument("--preliminary", type=Path)
    p.add_argument("--tokenizer", type=Path)
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    if a.mode == "prepare":
        prepare(a.original, a.preliminary, a.tokenizer, a.output, a.window, a.receipt_sha)
    elif a.mode == "score":
        score(a.output, a.tokenizer)
    else:
        c = read(a.config)
        try:
            run(c)
        except BaseException as error:
            root = Path(c["output"])
            save(root / "status.json", dict(stage="failed", error=repr(error), automatic_retry=False))
            try:
                publish(c, root)
            except Exception as archive_error:
                save(root / "archive-error.json", dict(error=repr(archive_error), original_error=repr(error)))
            raise
