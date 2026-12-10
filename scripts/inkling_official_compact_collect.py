"""Score and collect compact-prefix answers without relabeling receiver inputs.

Each answer retains the full original prompt identity AND the actual compressed
receiver identity. Full-native fallbacks and compressed-native controls are
reported separately from genuine Mini-derived compact transfer.
"""

from __future__ import annotations

import argparse
import copy
import json
import subprocess
import time
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

from kvt_vllm.inkling_compact_protocol import require
from kvt_vllm.inkling_compact_protocol import validate as validate_inputs
from kvt_vllm.inkling_transfer import digest
from scripts.inkling_official_collect import verify_answer_loads
from scripts.inkling_official_compact_queue import check_mapper
from scripts.inkling_official_inventory import TASKS, normalize_answer, read, save, sha
from scripts.inkling_official_scoring import finish_harness_rows


def frozen_job(root, part):
    root = Path(root)
    config, prepared = read(root / "config.json"), read(root / "prepared.json")
    require(sha(root / "config.json") == prepared["config_sha256"], "compact configuration changed")
    identity = {k: config[k] for k in ("mapper_policy", "route_policy", "model_revisions")}
    require(
        digest(identity) == config["candidate_digest"] and identity == prepared["candidate"],
        "compact candidate changed",
    )
    if prepared.get("projection_equivalence_sha256"):
        proof_path = root / "projection-equivalence.json"
        require(sha(proof_path) == prepared["projection_equivalence_sha256"], "staged projection equivalence changed")
        proof = read(proof_path)
        require(
            proof["exact_equal"] and proof["target_index_sha256"] == config["mapper_policy"]["train_weights_sha256"],
            "projection proof targets another mapper",
        )
    folder = root / part["directory"]
    require(
        all(sha(folder / name) == checksum for name, checksum in part["files"].items()), "compact staged inputs changed"
    )
    source, physical, mapping = (read(folder / name) for name in ("source-plan.json", "plan.json", "mapping.json"))
    audit = validate_inputs(source, physical, mapping, config["route_policy"])
    check_mapper(config, source, physical, mapping)
    require(read(folder / "input-audit.json") == audit, "compact input audit changed")
    return config, folder, source, physical, mapping, audit


def audit_answer(raw, entry, job, audit, option=None):
    if audit["route"] == "native_small":
        require(not raw.get("load_receipts") and not raw.get("mapping_receipt"), "native fallback injected a cache")
        require(raw.get("execution_route") == "native_small", "native fallback execution route missing")
        require(
            raw.get("actual_input_ids_sha256", raw.get("input_ids_sha256")) == audit["original_input_ids_sha256"],
            "native fallback omitted original input",
        )
    else:
        verify_answer_loads(raw, entry, job, option)
    if option is None:
        require(raw.get("compact_input_audit") == audit, "actual compact generation audit differs")
        require(raw.get("execution_route") == audit["route"], "actual compact generation route differs")


def score_queue(root):
    """Run inside the pinned scoring environment; never converts harness errors to zero."""
    from scripts.inkling_chart100_score import choice_rows
    from scripts.inkling_score_candidate import export_records

    root = Path(root)
    prepared = read(root / "prepared.json")
    for part in prepared["jobs"]:
        config, folder, source, physical, mapping, audit = frozen_job(root, part)
        complete = read(folder / "receiver-complete.json")
        prior = folder / "scored/summary.json"
        if prior.exists():
            saved = read(prior)
            require(
                saved["answers_sha256"] == sha(folder / "scored/answers.jsonl")
                and saved["receiver_completion_sha256"] == sha(folder / "receiver-complete.json"),
                "completed compact score changed",
            )
            continue
        require(
            all(sha(folder / name) == checksum for name, checksum in complete["answers"].items()),
            "actual compact outputs changed",
        )
        raw = {}
        for name in complete["answers"]:
            row = read(folder / name)
            require(row["uid"] not in raw, "duplicate compact output")
            raw[row["uid"]] = row
        jobs = {j["uid"]: j for j in physical["items"]}
        require(set(raw) == set(jobs), "incomplete compact output membership")
        options = read(folder / "options.json") if part["kind"] == "choice" else {}
        for uid, record in raw.items():
            audit_answer(record, mapping["items"][uid], jobs[uid], audit[uid], options.get(uid))
        if options:
            scored = choice_rows(physical, raw, options, "mapped")
        else:
            scored = []
            # Preserve each benchmark's harness population, including native rows
            # within a mixed DevEval batch. Export arm labels only control load checks.
            for native in (False, True):
                uids = [uid for uid in jobs if (audit[uid]["route"] == "native_small") == native]
                if uids:
                    scored.extend(
                        export_records(
                            physical, {u: raw[u] for u in uids}, "big" if native else "mapped", selection=uids
                        )
                    )
            by_task = defaultdict(list)
            for row in scored:
                by_task[row["benchmark"]].append(row)
            for group in by_task.values():
                finish_harness_rows(physical, group, config.get("scoring", {}))
        require(
            len(scored) == len(jobs) and all(r["score_status"] == "scored" for r in scored),
            "compact answers remain unscored",
        )
        by_uid = {r["uid"]: r for r in scored}
        destination = folder / "scored/answers.jsonl"
        destination.parent.mkdir(exist_ok=True)
        temporary = destination.with_suffix(".tmp")
        with temporary.open("w") as stream:
            for uid in jobs:
                stream.write(json.dumps(by_uid[uid]) + "\n")
        temporary.replace(destination)
        save(
            folder / "scored/summary.json",
            dict(
                n=len(scored),
                answers_sha256=sha(destination),
                original_plan_sha256=source["plan_sha256"],
                physical_plan_sha256=physical["plan_sha256"],
                candidate_digest=config["candidate_digest"],
                receiver_completion_sha256=sha(folder / "receiver-complete.json"),
            ),
        )


def archive_queue(root):
    """Back up all small provenance and actual answers, then verify remote bytes."""
    root = Path(root)
    config, prepared = read(root / "config.json"), read(root / "prepared.json")
    remote = config["archive_remote"].rstrip("/")
    rclone = config.get("rclone", "rclone")
    # Prepared config is the root of each per-job provenance chain.
    for name in ("config.json", "prepared.json", "route-manifest.json", "projection-equivalence.json"):
        path = root / name
        if path.exists():
            subprocess.run([rclone, "copyto", str(path), remote + "/" + name], check=True)
            actual = subprocess.check_output([rclone, "cat", remote + "/" + name])
            require(actual == path.read_bytes(), "compact remote root read-back differs")
    for part in prepared["jobs"]:
        config, folder, _, _, _, _ = frozen_job(root, part)
        score_path = folder / "scored/summary.json"
        if not score_path.exists():
            continue
        score = read(score_path)
        answers = folder / "scored/answers.jsonl"
        require(score["answers_sha256"] == sha(answers), "compact scores changed before archive")
        remote_job = remote + "/" + part["directory"]
        filters = ["--exclude", "**/*.pt", "--exclude", "*.log", "--exclude", "*.lock", "--exclude", "backed-up.json"]
        subprocess.run([rclone, "copy", str(folder), remote_job, *filters], check=True)
        subprocess.run([rclone, "check", str(folder), remote_job, "--download", *filters], check=True)
        receipt = dict(
            utc=time.time(),
            readback_verified=True,
            answers_sha256=sha(answers),
            prepared_sha256=sha(root / "prepared.json"),
            remote=remote_job,
            scope="actual answers and all small provenance; large evaluation caches remain bounded host temporaries",
        )
        save(folder / "backed-up.json", receipt)
        subprocess.run([rclone, "copyto", str(folder / "backed-up.json"), remote_job + "/backed-up.json"], check=True)


def normalize_compact(answer, expected, audit):
    # normalize_answer remains strict. Its expectation is the genuinely executed
    # receiver sequence; original logical benchmark identity is added separately.
    physical_expected = dict(expected, input_ids_sha256=audit["receiver_input_ids_sha256"])
    arm = "big" if audit["route"] == "native_small" else "mapped"
    normalized = normalize_answer(answer, physical_expected, arm)
    normalized.update(
        arm="mapped",
        role="compact system",
        execution_route=audit["route"],
        original_input_ids_sha256=audit["original_input_ids_sha256"],
        changed_receiver_input=audit["receiver_input_ids_sha256"] != audit["original_input_ids_sha256"],
        receiver_prompt_tokens=audit["receiver_prompt_tokens"],
        input_transformation=audit,
    )
    return normalized


def paired_row(native, mapped, expected, audit, candidate, provenance):
    require(native["uid"] == expected["uid"] if "uid" in expected else True, "native UID differs")
    require(
        native["original_input_ids_sha256"] == audit["original_input_ids_sha256"] == expected["input_ids_sha256"],
        "compact original input differs from controls",
    )
    require(
        all(
            native["answers"][arm]["input_ids_sha256"] == expected["input_ids_sha256"]
            and native["answers"][arm]["model_revision"] == expected["model_revisions"][arm]
            for arm in ("small", "big")
        ),
        "native controls differ",
    )
    answers = {arm: copy.deepcopy(native["answers"][arm]) for arm in ("small", "big")}
    answers["mapped"] = mapped
    flags = [f"route:{audit['route']}"]
    if mapped.get("finish") == "length":
        flags.append("mapped_output_truncated")
    if answers["big"]["score"] > mapped["score"]:
        flags.append("native_small_better")
    if answers["small"]["score"] > mapped["score"]:
        flags.append("native_mini_better")
    if mapped["score"] > answers["big"]["score"]:
        flags.append("mapped_better_than_native_small")
    nt, mt = answers["big"].get("gen_tokens"), mapped.get("gen_tokens")
    if nt and mt and mt > 2 * nt:
        flags.append("mapped_output_over_twice_native_small")
    return dict(
        candidate_id=candidate,
        dataset=expected["dataset"],
        source_dataset=expected["source_dataset"],
        uid=native["uid"],
        doc=native["doc"],
        question=native["question"],
        gold=native["gold"],
        partition=expected["partition"],
        original_input_ids_sha256=expected["input_ids_sha256"],
        prompt_tokens=expected["prompt_tokens"],
        expected_n=100,
        answers=answers,
        execution_route=audit["route"],
        input_transformation=audit,
        flags=flags,
        source=provenance,
    )


def reused_native_rows(root, config, prepared, membership, native, candidate):
    """Reuse only predeclared full-native routes with unchanged batch semantics."""
    if not config.get("reuse_native_uids"):
        return []
    manifest_path = root / "route-manifest.json"
    require(sha(manifest_path) == prepared["route_manifest_sha256"], "cached-native route registration changed")
    manifest = read(manifest_path)
    require(manifest["route_policy"] == config["route_policy"], "cached-native policy differs")
    selected = config["reuse_native_uids"]
    require(len(selected) == len(set(selected)), "duplicate native reuse selection")
    rows = []
    for uid in selected:
        route, expected, original = manifest["items"][uid], membership[uid], native[uid]
        require(
            route["route"] == "native_small"
            and route["original_older_document_tokens"] <= 56
            and route["original_input_ids_sha256"] == expected["input_ids_sha256"],
            "cached-native route is not full native",
        )
        require(expected["source_dataset"] != "deveval@off", "mixed DevEval must retain all fresh native batch peers")
        answer = original["answers"]["big"]
        if answer.get("mean_token_nll") is None:
            group = expected["historical_native_batch_uids"]
            require(
                all(manifest["items"][peer]["route"] == "native_small" for peer in group),
                "cached native reuse changes generation batch peers",
            )
        audit = dict(
            route="native_small",
            original_input_ids_sha256=expected["input_ids_sha256"],
            receiver_input_ids_sha256=expected["input_ids_sha256"],
            original_prompt_tokens=expected["prompt_tokens"],
            receiver_prompt_tokens=expected["prompt_tokens"],
            original_document_tokens=route["original_document_tokens"],
            original_older_document_tokens=route["original_older_document_tokens"],
            original_prefix_tokens=0,
            physical_prefix_tokens=0,
            native_tail_document_tokens=route["original_document_tokens"],
            fallback_reason=route["fallback_reason"],
        )
        mapped = copy.deepcopy(answer)
        mapped.update(
            arm="mapped",
            role="compact system",
            execution_route="native_small",
            changed_receiver_input=False,
            original_input_ids_sha256=expected["input_ids_sha256"],
            receiver_prompt_tokens=expected["prompt_tokens"],
            input_transformation=audit,
            reused_frozen_native_control=True,
        )
        require(not mapped.get("load_receipts"), "cached native control contains injected state")
        rows.append(
            paired_row(
                original,
                mapped,
                expected,
                audit,
                candidate,
                dict(
                    cached_native_control=True,
                    route_manifest_sha256=sha(manifest_path),
                    candidate_digest=config["candidate_digest"],
                ),
            )
        )
    return rows


def requested_population(membership, tasks=None):
    tasks = list(TASKS) if tasks is None else list(tasks)
    require(tasks and len(tasks) == len(set(tasks)) and set(tasks) <= set(TASKS), "invalid requested benchmark subset")
    expected = {uid for uid, row in membership.items() if row["dataset"] in tasks}
    require(all(sum(row["dataset"] == task for row in membership.values()) == 100 for task in tasks),
            "requested benchmark must retain its frozen 100 questions")
    return tasks, expected


def collect(roots, membership_path, native_path, output, candidate, requested_tasks=None):
    membership = read(membership_path)
    requested_tasks, expected_uids = requested_population(membership, requested_tasks)
    native = {r["uid"]: r for r in map(json.loads, Path(native_path).read_text().splitlines())}
    require(
        len(native) == len(membership) == 1300 and set(native) == set(membership), "need all frozen native controls"
    )
    output, seen, rows, identity = Path(output), set(), [], None
    for root in map(Path, roots):
        prepared = read(root / "prepared.json")
        config = read(root / "config.json")
        require(config["native_controls_sha256"] == sha(Path(native_path)), "frozen native controls changed")
        require(sha(root / "config.json") == prepared["config_sha256"], "compact configuration changed")
        this_identity = {k: config[k] for k in ("mapper_policy", "route_policy", "model_revisions")}
        require(
            digest(this_identity) == config["candidate_digest"] and this_identity == prepared["candidate"],
            "compact candidate identity changed",
        )
        identity = config["candidate_digest"] if identity is None else identity
        require(
            identity == config["candidate_digest"]
            and config["purpose"] == "official_evaluation"
            and config["membership_sha256"] == sha(Path(membership_path)),
            "foreign compact population or checkpoint",
        )
        cached = reused_native_rows(root, config, prepared, membership, native, candidate)
        require(not seen.intersection(r["uid"] for r in cached), "duplicate cached-native question")
        rows.extend(cached)
        seen.update(r["uid"] for r in cached)
        for part in prepared["jobs"]:
            folder = root / part["directory"]
            receipt_path = folder / "backed-up.json"
            if not receipt_path.exists():
                continue
            config, folder, source, physical, mapping, audit = frozen_job(root, part)
            require(
                config["purpose"] == "official_evaluation"
                and config["membership_sha256"] == sha(Path(membership_path)),
                "development or foreign membership cannot enter official report",
            )
            identity = config["candidate_digest"] if identity is None else identity
            require(identity == config["candidate_digest"], "mixed compact candidate checkpoints or policies")
            receipt = read(receipt_path)
            require(receipt.get("readback_verified") is True, "compact archive lacks read-back proof")
            path = folder / "scored/answers.jsonl"
            require(
                receipt["answers_sha256"] == sha(path) and receipt["prepared_sha256"] == sha(root / "prepared.json"),
                "archived compact data changed",
            )
            jobs = {j["uid"]: j for j in physical["items"]}
            options = read(folder / "options.json") if part["kind"] == "choice" else {}
            group = [json.loads(line) for line in path.read_text().splitlines()]
            require(
                len(group) == len(jobs) and {r["uid"] for r in group} == set(jobs), "archived compact job incomplete"
            )
            for line, row in enumerate(group, 1):
                uid = row["uid"]
                require(uid in membership and uid not in seen, "unexpected or duplicate compact answer")
                expected = membership[uid]
                require(
                    row["benchmark"] == expected["source_dataset"]
                    and jobs[uid]["generation"] == expected["generation"],
                    "compact benchmark or budget changed",
                )
                audit_answer(row["runtime_attempt"], mapping["items"][uid], jobs[uid], audit[uid], options.get(uid))
                mapped = normalize_compact(row, expected, audit[uid])
                rows.append(
                    paired_row(
                        native[uid],
                        mapped,
                        expected,
                        audit[uid],
                        candidate,
                        dict(path=str(path), sha256=sha(path), line=line, archive=receipt, candidate_digest=identity),
                    )
                )
                seen.add(uid)
    require({row["uid"] for row in rows} <= expected_uids, "answers outside declared benchmark subset")
    output.mkdir(parents=True, exist_ok=True)
    for name, subset in (("paired", rows), ("interesting", [r for r in rows if len(r["flags"]) > 1])):
        temporary = output / (name + ".tmp")
        temporary.write_text(
            "".join(json.dumps(row) + "\n" for row in sorted(subset, key=lambda r: (r["dataset"], r["uid"])))
        )
        temporary.replace(output / (name + ".jsonl"))
    by_route = {}
    for route in ("compact_transfer", "compact_native_control", "native_small"):
        group = [r for r in rows if r["execution_route"] == route]
        by_route[route] = dict(
            n=len(group),
            mean_score={
                a: mean(r["answers"][a]["score"] for r in group) if group else None for a in ("small", "big", "mapped")
            },
        )
    counts = Counter(r["dataset"] for r in rows)
    require(all(counts[t] <= 100 for t in TASKS), "compact sample exceeds frozen membership")
    summary = dict(
        candidate_id=candidate,
        candidate_digest=identity,
        actual_questions=len(rows),
        requested_questions=len(expected_uids),
        requested_tasks=requested_tasks,
        suite_questions=1300,
        complete={row["uid"] for row in rows} == expected_uids,
        by_route=by_route,
        benchmark_counts={t: counts[t] for t in TASKS},
        paired_sha256=sha(output / "paired.jsonl"),
        native_controls_sha256=sha(Path(native_path)),
        latency_scope="Quality replay only; requires separately measured matching compact serving path",
    )
    save(output / "summary.json", summary)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="mode", required=True)
    s = sub.add_parser("score")
    archive = sub.add_parser("archive")
    archive.add_argument("--root", type=Path, required=True)
    s.add_argument("--root", type=Path, required=True)
    c = sub.add_parser("collect")
    for key in ("run", "membership", "native", "output", "candidate"):
        c.add_argument("--" + key, required=True, **({"action": "append", "type": Path} if key == "run" else {}))
    c.add_argument("--requested-task", action="append", choices=TASKS)
    a = p.parse_args()
    if a.mode == "score":
        score_queue(a.root)
    elif a.mode == "archive":
        archive_queue(a.root)
    else:
        print(json.dumps(collect(a.run, a.membership, a.native, a.output, a.candidate, a.requested_task)))


if __name__ == "__main__":
    main()
