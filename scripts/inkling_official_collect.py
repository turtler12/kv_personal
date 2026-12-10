"""Collect only completed, archived official chunks into one frozen candidate population."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

from scripts.inkling_official_inventory import ROLES, TASKS, normalize_answer, read, save, sha
from scripts.inkling_score_candidate import plan_digest


def policy(config, index):
    if config.get("adapter") or config.get("attention_adapter"):
        raise ValueError("official collector requires one folded checkpoint, not unpinned correction composition")
    depth = index.get("source_visit_limit", index["run"].get("source_visit_limit", 48))
    return dict(
        selector=False,
        document_tail=config["tail"],
        maximum_document_fraction=0.5,
        native_head_chat=12,
        native_head_choice=1,
        source_visit_limit=depth,
        map_dtype=config.get("map_dtype", "float32"),
        map_batch_rows=config.get("map_batch_rows", 512),
        donor_capture_tp=config.get("mini_tp", 1),
        receiver_tp=8,
        generation_batch=8,
        donor_capture_chunk=config.get("mini_batch_tokens", 1024),
        receiver_chunk=config.get("target_batch_tokens", 1024),
    )


def verify_mapping(entry, expected, fixed, mapper, index):
    t = entry["translation"]
    if t["mapper_sha256"] != mapper:
        raise ValueError("actual map checkpoint differs from candidate")
    if t["source_identity"]["world"] != fixed["donor_capture_tp"] or t["target_identity"]["world"] != 8:
        raise ValueError("actual capture/receiver TP differs from declared policy")
    if t.get("weight_dtype", "torch.float32") != "torch." + fixed["map_dtype"]:
        raise ValueError("actual mapping precision differs from candidate")
    if t.get("batch_rows", 512) != fixed["map_batch_rows"]:
        raise ValueError("actual map row chunk differs from candidate")
    if t.get("source_visit_limit", 48) != fixed["source_visit_limit"]:
        raise ValueError("actual source cutoff differs from candidate")
    pairs = {(m["target_visit"], m["state"]) for m in t["maps"]}
    states = {"cached_k", "cached_v", "conv_k", "conv_v", "conv_attn", "conv_mlp"}
    if pairs != {(i, s) for i in range(48) for s in states} or len(t["maps"]) != 288:
        raise ValueError("candidate lacks complete six-state, 48-visit map evidence")
    if any(any(v >= fixed["source_visit_limit"] or v < 0 for v in m["source_visits"]) for m in t["maps"]):
        raise ValueError("map used unavailable donor visits")
    if any(m["id"] not in index["maps"] or m["sha256"] != index["maps"][m["id"]]["sha256"] for m in t["maps"]):
        raise ValueError("actual map matrix hashes differ from checkpoint index")
    if (
        t["source_identity"]["model_revision"] != expected["model_revisions"]["small"]
        or t["target_identity"]["model_revision"] != expected["model_revisions"]["big"]
    ):
        raise ValueError("mapped model revisions differ from frozen suite")


def verify_answer_loads(raw, entry, job, option_spec=None):
    from scripts.inkling_chart100_score import check_loads, choice_suffix_lengths

    n, length = job["prefix_length"], len(job["boundary"]["input_ids"])
    refs = entry["rank_receipts"]
    if len(refs) != 8:
        raise ValueError("mapping lacks all eight receiver rank receipts")
    if option_spec is None:
        if raw.get("mapping_receipt") != entry:
            raise ValueError("generated answer references a different translated state")
        check_loads(raw["load_receipts"], refs, n, length - n)
        return
    lengths = choice_suffix_lengths(option_spec, raw["choices"])
    for extra, choice in zip(lengths, raw["choices"], strict=True):
        if choice.get("score_path") == "teacher_forced":
            for i, token in enumerate(choice["tokens"]):
                check_loads(token["load_receipts"], refs, n, length + i - n)
        else:
            check_loads(choice["load_receipts"], refs, n, length + extra - n)


def collect(roots, suite, index_path, output, candidate_id, aux_index_path=None, attention_metadata_path=None):
    suite, output = Path(suite), Path(output)
    membership = read(suite / "membership.json")
    index = read(index_path)
    index_sha = sha(index_path)
    mapper = plan_digest(index)
    seen = set()
    window_jobs = {}
    options = {}
    records = []
    runs = []
    fixed = None
    code = None
    for root in map(Path, roots):
        config, prepared = read(root / "config.json"), read(root / "prepared.json")
        if prepared["files"].get("config.json") != sha(root / "config.json"):
            raise ValueError("frozen run configuration changed")
        if prepared["checkpoint_pins"]["checkpoint"] != index_sha:
            raise ValueError("run prepared a different checkpoint file")
        this = policy(config, index)
        composition = prepared.get("composite_recipe")
        if config.get("aux_checkpoint"):
            if aux_index_path is None:
                raise ValueError("auxiliary collection requires its separately frozen index")
            auxiliary = read(aux_index_path)
            if (
                composition is None
                or composition["base_index_sha256"] != index_sha
                or composition["base_mapper_digest"] != mapper
                or composition["auxiliary_index_sha256"] != sha(aux_index_path)
                or composition["auxiliary_weight_sha256"] != auxiliary["selected"]["sha256"]
                or composition["recipe_digest"]
                != plan_digest({k: v for k, v in composition.items() if k != "recipe_digest"})
            ):
                raise ValueError("auxiliary recipe identity differs from checkpoints")
            this["auxiliary_recipe"] = composition
            has_attention = bool(composition.get("attention_weights_sha256"))
            if has_attention != bool(config.get("aux_attention")) or has_attention != (
                attention_metadata_path is not None
            ):
                raise ValueError("attention candidate metadata or runtime policy is missing")
            if has_attention:
                attention = read(attention_metadata_path)
                if (
                    sha(attention_metadata_path) != composition["attention_metadata_sha256"]
                    or attention["sha256"] != composition["attention_weights_sha256"]
                    or attention["recipe"] != composition["attention_training_recipe"]
                    or prepared["code_pins"].get("kvt_vllm/inkling_attention_aux_map.py")
                    != composition["attention_runtime_sha256"]
                    or prepared["code_pins"].get("scripts/inkling_attention_aux_fit.py")
                    != composition["attention_model_source_sha256"]
                ):
                    raise ValueError("attention candidate weights or source identity differs")
        elif composition is not None or aux_index_path is not None or attention_metadata_path is not None:
            raise ValueError("unexpected auxiliary checkpoint")
        if fixed is None:
            fixed, code = this, prepared["code_pins"]
        if this != fixed or prepared["code_pins"] != code:
            raise ValueError("candidate shards mix inference policies or runtime code")
        runs.append(
            dict(root=str(root), config_sha256=sha(root / "config.json"), prepared_sha256=sha(root / "prepared.json"))
        )
        for part in prepared["chunks"]:
            folder = root / part["directory"]
            receipt_path = folder / "backed-up.json"
            if not receipt_path.exists():
                continue
            source = folder / "scored/questions-and-answers.jsonl"
            source_sha = sha(source)
            if read(receipt_path)["qa_sha256"] != source_sha:
                raise ValueError("completed archived answers changed")
            plan = read(folder / "plan.json")
            jobs = {j["uid"]: j for j in plan["items"]}
            mapping = read(folder / "mapping.json")
            if (
                plan_digest({k: v for k, v in plan.items() if k != "plan_sha256"}) != plan["plan_sha256"]
                or mapping["plan_sha256"] != plan["plan_sha256"]
            ):
                raise ValueError("mapped chunk plan changed")
            chunk = []
            for line_number, line in enumerate(source.open(), 1):
                row = json.loads(line)
                uid = row["uid"]
                if uid in seen or uid not in membership or uid not in jobs:
                    raise ValueError("unexpected or duplicate official question")
                expected = membership[uid]
                job = jobs[uid]
                if (
                    row["benchmark"] != expected["source_dataset"]
                    or job["boundary"]["input_ids_sha256"] != expected["input_ids_sha256"]
                ):
                    raise ValueError("official question definition or prompt changed")
                task = expected["source_dataset"]
                if task not in window_jobs:
                    from scripts.inkling_window_repair import window_plan

                    original = read(suite / "plans" / task / "plan.json")
                    master = window_plan(original, window=fixed["document_tail"], fraction=0.5, per_eval=100)
                    window_jobs[task] = {j["uid"]: j for j in master["items"]}
                    option_path = suite / "plans" / task / "options.json"
                    options[task] = read(option_path) if option_path.exists() else {}
                if job != window_jobs[task][uid]:
                    raise ValueError("actual transfer boundary differs from frozen deterministic policy")
                entry = mapping["items"][uid]
                execution = mapping.get("artifact_identity_execution")
                if execution is not None:
                    from scripts.inkling_official_uid_artifacts import file_sha

                    if (execution.get("format") != "inkling-uid-artifact-identity-v1"
                            or execution.get("wrapper_sha256") != file_sha(
                                Path(__file__).with_name("inkling_official_uid_artifacts.py"))
                            or execution.get("frozen_base_sha256") != prepared["code_pins"][
                                "kvt_vllm/inkling_official_auxiliary.py"]
                            or entry["translation"].get("artifact_identity_execution") != execution):
                        raise ValueError("unverified artifact-name execution patch")
                    target_identity = read(folder / "small/engine.json")["identity"]
                    expected_artifact = "mapped-" + plan_digest([
                        composition["recipe_digest"],
                        job["boundary"]["input_ids"][:job["prefix_length"]],
                        target_identity, {"item_uid": uid},
                    ])
                    if entry["artifact"] != expected_artifact:
                        raise ValueError("per-question artifact identity differs")
                elif entry["translation"].get("artifact_identity_execution") is not None:
                    raise ValueError("missing chunk artifact-name execution provenance")
                verify_mapping(entry, expected, fixed, mapper, index)
                if composition:
                    from kvt_vllm.inkling_official_auxiliary import check_capture
                    from kvt_vllm.inkling_official_recipe import check_attention_receipt

                    overlay = entry["translation"]["auxiliary"]
                    check_attention_receipt(composition, overlay, job["prefix_length"])
                    if (
                        mapping.get("recipe") != composition
                        or entry.get("recipe") != composition
                        or entry["translation"].get("recipe_digest") != composition["recipe_digest"]
                        or overlay["checkpoint_index_sha256"] != composition["auxiliary_index_sha256"]
                        or overlay["exact_global_visit"] != composition["auxiliary_anchor_visit"]
                        or overlay["dtype"] != composition["auxiliary_weight_dtype"]
                    ):
                        raise ValueError("answer used a different auxiliary recipe")
                    expected_early = (
                        8 * 6 * composition["auxiliary_anchor_visit"] if composition["auxiliary_capture_early"] else 0
                    )
                    if overlay["exact_early_state_tensors"] != expected_early:
                        raise ValueError("auxiliary early-state policy differs")
                    check_capture(
                        entry["auxiliary_capture"],
                        job,
                        composition["auxiliary_anchor_visit"],
                        composition["auxiliary_capture_early"],
                    )
                answers = {arm: normalize_answer(row["answers"][arm], expected, arm) for arm in ROLES}
                raw = row["answers"]["mapped"]["runtime_attempt"]
                if raw.get("mapping_receipt") is not None and raw["mapping_receipt"] != entry:
                    raise ValueError("answer references a different physical translated state")
                if raw.get("mapper_sha256", mapper) != mapper:
                    raise ValueError("choice result references a different mapper")
                verify_answer_loads(raw, entry, job, options[task].get(uid))
                flags = list(row["flags"])
                nt, mt = answers["big"]["gen_tokens"], answers["mapped"]["gen_tokens"]
                if nt and mt and mt > 2 * nt:
                    flags.append("mapped_output_over_twice_native_small")
                normalized = dict(
                    candidate_id=candidate_id,
                    dataset=expected["dataset"],
                    source_dataset=expected["source_dataset"],
                    uid=uid,
                    doc=row["doc"],
                    question=row["question"],
                    gold=row["gold"],
                    partition=expected["partition"],
                    original_input_ids_sha256=expected["input_ids_sha256"],
                    prompt_tokens=expected["prompt_tokens"],
                    expected_n=100,
                    mapper_digest=mapper,
                    mapper_index_sha256=index_sha,
                    recipe_digest=composition["recipe_digest"] if composition else mapper,
                    fixed_policy=fixed,
                    answers=answers,
                    flags=sorted(set(flags)),
                    actual_native_head_tokens=job["boundary"]["native_head_tokens"],
                    actual_native_suffix_tokens=job["boundary"]["native_suffix_tokens"],
                    actual_translated_prefix_tokens=job["prefix_length"],
                    actual_auxiliary_prefix_tokens=job["prefix_length"] if composition else 0,
                    auxiliary_native_completed_blocks=composition["auxiliary_anchor_visit"] if composition else 0,
                    quality_implementation="disk-staged-full48-donor-capture-with-small-aux-batched8"
                    if composition
                    else "disk-staged-full48-donor-capture-batched8",
                    mapping_receipt=entry,
                    artifact_identity_execution=execution,
                    source=dict(path=str(source), sha256=source_sha, line=line_number, archive=read(receipt_path)),
                )
                chunk.append(normalized)
                seen.add(uid)
            if {r["uid"] for r in chunk} != set(jobs):
                raise ValueError("completed chunk has missing answers")
            records.extend(chunk)
    output.mkdir(parents=True, exist_ok=True)
    identity = dict(
        candidate_id=candidate_id,
        mapper_digest=mapper,
        mapper_index_sha256=index_sha,
        fixed_policy=fixed,
        suite_membership_sha256=sha(suite / "membership.json"),
        runtime_code_pins=code,
        recipe_digest=fixed.get("auxiliary_recipe", {}).get("recipe_digest", mapper) if fixed else mapper,
    )
    identity_path = output / "candidate.json"
    if identity_path.exists() and read(identity_path) != identity:
        raise ValueError("frozen candidate identity changed")
    save(identity_path, identity)
    for name, rows in [("paired", records), ("interesting", [r for r in records if r["flags"]])]:
        path = output / (name + ".jsonl")
        temp = path.with_suffix(".tmp")
        with temp.open("w") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        temp.replace(path)
    grouped = defaultdict(list)
    for row in records:
        grouped[row["dataset"]].append(row)
    metrics = {
        task: dict(
            label=label,
            n=len(grouped[task]),
            expected_n=100,
            mean_score={
                arm: mean(r["answers"][arm]["score"] for r in grouped[task]) if grouped[task] else None for arm in ROLES
            },
        )
        for task, label in TASKS.items()
    }
    if any(v["n"] > 100 for v in metrics.values()):
        raise ValueError("official task exceeds frozen sample")
    summary = dict(
        candidate_id=candidate_id,
        complete=all(v["n"] == 100 for v in metrics.values()),
        actual_questions=len(records),
        requested_questions=1300,
        benchmarks=metrics,
        mapper_digest=mapper,
        mapper_index_sha256=index_sha,
        paired_sha256=sha(output / "paired.jsonl"),
        candidate_sha256=sha(identity_path),
        arm_roles=ROLES,
        recipe_digest=fixed.get("auxiliary_recipe", {}).get("recipe_digest", mapper) if fixed else mapper,
        source_runs=runs,
        transfer_speed_claim="Requires separately verified serving-path state/output equivalence and actual latency measurements",
    )
    save(output / "summary.json", summary)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, action="append", required=True)
    p.add_argument("--suite", type=Path, required=True)
    p.add_argument("--index", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--candidate-id", required=True)
    p.add_argument("--aux-index", type=Path)
    p.add_argument("--attention-metadata", type=Path)
    a = p.parse_args()
    result = collect(a.run, a.suite, a.index, a.output, a.candidate_id, a.aux_index, a.attention_metadata)
    print(json.dumps(dict(complete=result["complete"], actual_questions=result["actual_questions"])))


if __name__ == "__main__":
    main()
