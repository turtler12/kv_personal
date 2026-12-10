"""Freeze benchmark definitions and normalize actual paired Inkling answers.

This CPU-only command never queries a model. Historical results remain labelled
as a reused regression panel; a missing task never silently leaves a denominator.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, median

from scripts.inkling_quality import digest, validate_manifest
from scripts.inkling_score_candidate import plan_digest

ROOT = Path(__file__).resolve().parents[1]
TASKS = {
    "arc_chat@off": "ARC-Challenge",
    "hellaswag@off": "HellaSwag",
    "piqa@off": "PIQA",
    "zebralogic@off": "ZebraLogic",
    "quality_chat@off": "QuALITY",
    "contractnli@off": "ContractNLI",
    "bamboo@off": "BAMBOO PaperQA",
    "longbench2_chat@off": "LongBench v2",
    "ruler@off": "RULER",
    "mrcr@off": "MRCR",
    "locomo@off": "LoCoMo",
    "math500@off": "MATH-500",
    "deveval@off": "DevEval",
}
ROLES = {"small": "native_mini", "big": "native_small", "mapped": "transfer"}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


def immutable_copy(source, target):
    source, target = Path(source), Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if sha(source) != sha(target):
            raise ValueError(f"frozen artifact changed: {target}")
    else:
        shutil.copy2(source, target)
    return sha(target)


def checked_plan(path):
    plan = read(path)
    if plan_digest({k: v for k, v in plan.items() if k != "plan_sha256"}) != plan["plan_sha256"]:
        raise ValueError(f"plan hash mismatch: {path}")
    validate_manifest(plan["quality"]["manifest"])
    ids = [j["uid"] for j in plan["items"]]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate frozen question")
    for job in plan["items"]:
        boundary = job["boundary"]
        if digest(boundary["input_ids"]) != boundary["input_ids_sha256"]:
            raise ValueError("frozen prompt hash differs")
    return plan


def definitions(plan_root, output):
    """Copy exact plans/options and expose sample/scorer/source provenance."""
    tasks, membership = {}, {}
    for path in sorted(Path(plan_root).glob("*/plan.json")):
        plan = checked_plan(path)
        manifest = plan["quality"]["manifest"]
        task = path.parent.name
        if task not in TASKS and task != "bamboo4k@off":
            continue
        if len(manifest["provenance"]["evals"]) != 1:
            raise ValueError("benchmark plan must declare one source definition")
        provenance = next(iter(manifest["provenance"]["evals"].values()))
        spec = provenance["spec"]
        frozen = Path(output) / "plans" / task
        files = {"plan.json": immutable_copy(path, frozen / "plan.json")}
        if (path.parent / "options.json").exists():
            files["options.json"] = immutable_copy(path.parent / "options.json", frozen / "options.json")
        selection_path = path.parent / "selection.json"
        selection = read(selection_path) if selection_path.exists() else {}
        partition = selection.get("partition", "historically_exposed_official_regression")
        items = {i["uid"]: i for i in manifest["items"]}
        lengths = []
        generation = set()
        for job_index, job in enumerate(plan["items"]):
            uid = job["uid"]
            if uid in membership:
                raise ValueError("question appears in multiple benchmark plans")
            item = items[uid]
            membership[uid] = dict(
                dataset="bamboo@off" if task == "bamboo4k@off" else task,
                source_dataset=task,
                historical_native_batch_uids=[
                    j["uid"] for j in plan["items"][job_index // 8 * 8 : job_index // 8 * 8 + 8]
                ],
                doc=item["doc"],
                context_sha256=item.get("context_sha256"),
                input_ids_sha256=job["boundary"]["input_ids_sha256"],
                original_input_ids_sha256=job["boundary"]["input_ids_sha256"],
                partition=partition,
                prompt_tokens=len(job["boundary"]["input_ids"]),
                generation=job["generation"],
                model_revisions={a: plan["quality"]["config"]["arms"][a]["revision"] for a in ("small", "big")},
            )
            lengths.append(len(job["boundary"]["input_ids"]))
            generation.add(json.dumps(job["generation"], sort_keys=True))
        scorer = spec.get("scorer")
        scorer_path = ROOT / "kvt/scoring" / f"{scorer}.py"
        tasks[task] = dict(
            n=len(plan["items"]),
            manifest_sha256=manifest["manifest_sha256"],
            plan_sha256=plan["plan_sha256"],
            selection_seed=manifest["seed"],
            selection=manifest.get("selection"),
            generation=[json.loads(v) for v in sorted(generation)],
            mode=spec["mode"],
            scorer=scorer or "frozen_option_mean_nll",
            scorer_source=str(scorer_path) if scorer_path.exists() else "scripts/inkling_chart100_score.py:choice_rows",
            scorer_sha256=sha(scorer_path) if scorer_path.exists() else sha(ROOT / "scripts/inkling_chart100_score.py"),
            spec=spec,
            source_provenance=provenance,
            prompt_tokens=dict(min=min(lengths), median=median(lengths), max=max(lengths)),
            documents=len({items[j["uid"]]["doc"] for j in plan["items"]}),
            files=files,
            partition=partition,
        )
    save(Path(output) / "definitions.json", dict(tasks=tasks, requested_tasks=TASKS, requested_n=100))
    save(Path(output) / "membership.json", membership)
    return tasks, membership


def normalize_answer(answer, expected, arm):
    """Keep complete text/tokens and exact scoring evidence without duplicate arrays."""
    if answer.get("status") != "ok" or answer.get("score_status") != "scored":
        raise ValueError("answer is unsuccessful or unscored")
    score = answer.get("score")
    if not isinstance(score, (int, float)) or not math.isfinite(score) or not 0 <= score <= 1:
        raise ValueError("invalid official score")
    runtime = answer.get("runtime_attempt", {})
    response = answer.get("raw_response", runtime.get("response", {}))
    prompt_hash = answer.get("input_ids_sha256", runtime.get("input_ids_sha256"))
    if prompt_hash != expected["input_ids_sha256"]:
        raise ValueError("paired original token IDs differ")
    if answer.get("changed_prompt", False):
        raise ValueError("selector/changed-prompt output cannot be a full-context transfer")
    identity = runtime.get("identity", {})
    revision = identity.get("model_revision", runtime.get("model_revision"))
    expected_revision = expected["model_revisions"]["small" if arm == "small" else "big"]
    if revision != expected_revision:
        raise ValueError("actual model revision differs from frozen model")
    generation = answer.get("generation", runtime.get("generation"))
    if generation is not None and generation != expected["generation"]:
        raise ValueError("generation budget/settings differ from frozen question")
    if "actual_input_ids" in answer and digest(answer["actual_input_ids"]) != prompt_hash:
        raise ValueError("actual prompt bytes disagree with provenance")
    output_ids = response.get("raw_output_ids", runtime.get("raw_generation", {}).get("token_ids", []))
    if response.get("gen_tokens") is not None and len(output_ids) != response["gen_tokens"]:
        raise ValueError("output token count differs from actual output")
    if arm == "mapped" and not runtime.get("load_receipts") and "choices" not in runtime:
        raise ValueError("mapped answer lacks receiver-load evidence")
    return dict(
        arm=arm,
        role=ROLES[arm],
        status="ok",
        score_status="scored",
        score=score,
        correct=answer.get("correct", score == 1),
        input_ids_sha256=prompt_hash,
        model_revision=revision,
        identity=identity,
        generation=generation,
        answer_raw=answer["answer_raw"],
        raw_output_text=response.get("raw_output_text"),
        raw_output_ids=output_ids,
        reasoning=response.get("reasoning"),
        finish=response.get("finish"),
        gen_tokens=response.get("gen_tokens"),
        options=answer.get("options"),
        mean_token_nll=answer.get("mean_token_nll"),
        prediction_index=answer.get("prediction_index"),
        score_detail=answer.get("score_detail"),
        scorer=answer.get("scorer", "frozen_option_mean_nll"),
        scorer_version=answer.get("scorer_version"),
        manifest_sha256=answer.get("manifest_sha256"),
        source_plan_sha256=runtime.get("plan_sha256"),
        mapped_receipt=runtime.get("mapping_receipt"),
        load_receipts=runtime.get("load_receipts"),
        choice_receipts=runtime.get("choices"),
        batch_wall_seconds=runtime.get("batch_wall_seconds"),
        batch_size=runtime.get("batch_size"),
        batch_uids=runtime.get("batch_uids"),
        native_batch_uids=runtime.get("native_batch_uids"),
        client_ttft_ms=runtime.get("client_ttft_ms"),
        timing_scope=runtime.get("scope"),
    )


def archive_baseline(source, output, membership):
    source, output = Path(source), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    source_pin = sha(source)
    seen, groups, batches = set(), defaultdict(list), defaultdict(dict)
    mapper_ids = set()
    with (output / "paired.jsonl").open("w") as paired, (output / "interesting.jsonl").open("w") as interesting:
        for line_number, line in enumerate(source.open(), 1):
            row = json.loads(line)
            uid = row["uid"]
            if uid in seen or uid not in membership:
                raise ValueError("duplicate or unexpected baseline question")
            seen.add(uid)
            expected = membership[uid]
            answers = {arm: normalize_answer(row["answers"][arm], expected, arm) for arm in ROLES}
            raw = row["answers"]["mapped"]["runtime_attempt"]
            translation = raw.get("mapping_receipt", {}).get("translation", {})
            mapper = translation.get("mapper_sha256", raw.get("mapper_sha256"))
            if not mapper:
                raise ValueError("missing actual mapped checkpoint identity")
            mapper_ids.add(mapper)
            normalized = dict(
                dataset=expected["dataset"],
                source_dataset=expected["source_dataset"],
                uid=uid,
                doc=row["doc"],
                question=row["question"],
                gold=row["gold"],
                partition="historically_exposed_official_regression",
                original_input_ids_sha256=expected["input_ids_sha256"],
                prompt_tokens=expected["prompt_tokens"],
                expected_n=100,
                mapper_digest=mapper,
                fixed_policy=dict(document_tail=1024, maximum_document_fraction=0.5, selector=False),
                answers=answers,
                flags=row["flags"],
                source=dict(path=str(source), sha256=source_pin, line=line_number),
            )
            encoded = json.dumps(normalized, ensure_ascii=False) + "\n"
            paired.write(encoded)
            if normalized["flags"]:
                interesting.write(encoded)
            groups[expected["dataset"]].append(normalized)
            for arm, answer in answers.items():
                wall = answer["batch_wall_seconds"]
                if wall is None:
                    continue
                # Writers record elapsed time separately after parsing each result.
                # The final row is the observed batch wall, not a sum over rows.
                uids = answer["batch_uids"] or expected["historical_native_batch_uids"]
                if len(uids) != answer["batch_size"] or uid not in uids:
                    raise ValueError("recorded batch membership differs from frozen batch-8 plan")
                key = tuple(uids)
                batches[expected["dataset"], arm][key] = max(wall, batches[expected["dataset"], arm].get(key, 0))
    if seen != set(membership):
        raise ValueError("baseline is incomplete for its frozen membership")
    metrics = {}
    for task, label in TASKS.items():
        rows = groups[task]
        metrics[task] = dict(
            label=label,
            expected_n=100,
            actual_n=len(rows),
            complete=len(rows) == 100,
            mean_score={arm: mean(r["answers"][arm]["score"] for r in rows) if rows else None for arm in ROLES},
            measured_generation_batch_seconds={arm: sum(batches[task, arm].values()) or None for arm in ROLES},
            generation_batch_count={arm: len(batches[task, arm]) for arm in ROLES},
            generated_tokens={arm: sum(r["answers"][arm]["gen_tokens"] or 0 for r in rows) for arm in ROLES},
            output_cap_count={arm: sum(r["answers"][arm]["finish"] == "length" for r in rows) for arm in ROLES},
            gap_reason=None if rows else "No frozen n=100 native/transfer baseline in the historical 11-task panel",
        )
    summary = dict(
        created_utc=datetime.now(timezone.utc).isoformat(),  # noqa: UP017 - host orchestrator is Python3.10.
        arm_roles=ROLES,
        requested_benchmarks=13,
        requested_questions=1300,
        actual_questions=len(seen),
        complete=False,
        mapper_digests=sorted(mapper_ids),
        partition="historically_exposed_official_regression",
        benchmarks=metrics,
        source_sha256=source_pin,
        paired_sha256=sha(output / "paired.jsonl"),
        timing_limitation="Recorded batch generation includes decode. It excludes capture, mapping, startup and archival work; it is not serving TTFT.",
        gaps=[task for task in TASKS if len(groups[task]) != 100],
    )
    save(output / "summary.json", summary)
    return summary


def audit_disjointness(suite, training_contract, synthetic_root):
    """Compare frozen identities/content hashes; never consume model answers."""
    suite, training_contract, synthetic_root = map(Path, (suite, training_contract, synthetic_root))
    membership = read(suite / "membership.json")
    uids = set(membership)
    inputs = {r["input_ids_sha256"] for r in membership.values()}
    training = read(training_contract)["documents"]
    train_ids = {r["uid"] for r in training}
    train_texts = {r["text_sha256"] for r in training}
    contexts, collision = set(), []
    for path in (suite / "plans").glob("*/plan.json"):
        plan = checked_plan(path)
        items = {r["uid"]: r for r in plan["quality"]["manifest"]["items"]}
        for job in plan["items"]:
            item, boundary = items[job["uid"]], job["boundary"]
            context = hashlib.sha256(item.get("context", "").encode()).hexdigest()
            contexts.add(context)
            probes = {context, boundary.get("prompt_sha256"), boundary.get("rendered_prompt_sha256")}
            if job["uid"] in train_ids or item["doc"] in train_ids or probes & train_texts:
                collision.append(job["uid"])
    if collision:
        raise ValueError("official sample overlaps declared capture documents")
    declared, splits = {}, {}
    for split in ("dev", "fit", "confirmation"):
        path = synthetic_root / f"{split}-tail64-plan.json"
        plan = read(path)
        if plan_digest({k: v for k, v in plan.items() if k != "plan_sha256"}) != plan["plan_sha256"]:
            raise ValueError("synthetic plan digest mismatch")
        source = path.with_name(f"{split}-tail64-gold.jsonl")
        # These are source contexts/labels, never generated confirmation answers.
        items = [json.loads(line) for line in source.open()]
        ids = {j["uid"] for j in plan["items"]}
        tokens = {j["boundary"]["input_ids_sha256"] for j in plan["items"]}
        docs = {hashlib.sha256(item["context"].encode()).hexdigest() for item in items}
        if ids != {item["uid"] for item in items} or len(ids) != len(items):
            raise ValueError("synthetic contexts disagree with plan membership")
        for job in plan["items"]:
            if plan_digest(job["boundary"]["input_ids"]) != job["boundary"]["input_ids_sha256"]:
                raise ValueError("synthetic token digest mismatch")
        overlap = dict(
            uids=sorted(ids & uids), input_hashes=sorted(tokens & inputs), raw_context_hashes=sorted(docs & contexts)
        )
        if any(overlap.values()):
            raise ValueError("synthetic split overlaps official questions")
        for previous in declared.values():
            if any(a & b for a, b in zip((ids, tokens, docs), previous, strict=True)):
                raise ValueError("synthetic fit/dev/confirmation overlap")
        declared[split] = (ids, tokens, docs)
        splits[split] = dict(
            path=str(path),
            file_sha256=sha(path),
            plan_sha256=plan["plan_sha256"],
            context_input_path=str(source),
            context_input_sha256=sha(source),
            n=len(ids),
            official_overlap=overlap,
        )
    result = dict(
        training_contract=str(training_contract),
        training_sha256=sha(training_contract),
        training_docs=len(train_ids),
        official_questions=len(membership),
        exact_uid_or_context_or_rendered_prompt_hash_collisions=collision,
        synthetic_splits=splits,
        synthetic_splits_mutually_exact_disjoint=True,
        limitation="Exact identity/hash audit; does not detect shared substrings or pretraining contamination. Historically exposed1100 remain regression, not untouched test.",
    )
    save(suite / "fit-disjointness.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plans", required=True, type=Path)
    parser.add_argument("--paired", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    _, membership = definitions(args.plans, args.output)
    result = archive_baseline(args.paired, args.output / "baseline", membership)
    print(json.dumps({"actual_questions": result["actual_questions"], "gaps": result["gaps"]}))


if __name__ == "__main__":
    main()
