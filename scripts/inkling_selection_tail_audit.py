"""CPU-only audit of an already completed, nonpublic six-document tail repair.

No model loading or inference. Baseline reference is built from frozen original
plan/attempts; the repaired run may change only its native suffix boundary.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def plan_check(plan):
    require(plan["plan_sha256"] == digest({k: v for k, v in plan.items() if k != "plan_sha256"}), "plan hash differs")
    require(plan["kind"] == "selection" and len(plan["items"]) == 6, "six held-out selection documents required")
    require(len({j["uid"] for j in plan["items"]}) == 6, "duplicate IDs")


def score(record, job):
    case = job["selection_case"]
    require(record["status"] == "ok" and record["uid"] == job["uid"] and record["generation"] == job["generation"], "attempt identity differs")
    fields = ("id", "family", "input_ids_sha256", "target_token_id", "prefix_length")
    require(all(record["selection"][k] == case[k] for k in fields), "scoring boundary or gold differs")
    raw = record.get("raw_logprobs", record["raw_generation"].get("logprobs", [{}])[0])
    nll = -raw[str(case["target_token_id"])]
    require(math.isfinite(nll) and nll >= 0 and nll == record["selection"]["nll"], "raw gold logprob differs")
    return nll


def baseline_reference(root):
    plan = read(root / "selection-plan.json")
    plan_check(plan)
    stage = root / "selection"
    report = read(stage / "selection-report.json")
    require(report["plan_sha256"] == plan["plan_sha256"], "baseline report plan differs")
    rows = {}
    for job in plan["items"]:
        uid, ids, case = job["uid"], job["boundary"]["input_ids"], job["selection_case"]
        require(digest(ids + [case["target_token_id"]]) == case["input_ids_sha256"], "baseline document hash differs")
        require(job["prefix_length"] == len(ids) - 1 and job["boundary"]["native_suffix_tokens"] == 1, "baseline is not one-tail")
        row = {"case": case.copy(), "prompt_sha256": digest(ids), "generation": job["generation"], "scores": {}}
        row["case"].pop("prompt_ids")
        for arm in ("big", "mapped"):
            record = read(stage / "responses" / arm / (digest(uid) + ".json"))
            require(record["plan_sha256"] == plan["plan_sha256"] and record["identity"] == report["target_identity"], "baseline deployment differs")
            row["scores"][arm] = score(record, job)
            row[arm + "_generation_and_receipts_wall_seconds"] = record["native_generation_and_receipts_wall_seconds"]
            row[arm + "_attempt_sha256"] = digest(record)
        rows[uid] = row
    return {"plan_sha256": plan["plan_sha256"], "mapper_digest": report["mapper_digest"],
            "small_engine": read(stage / "small/engine.json"), "mini_engine": read(stage / "mini/engine.json"), "rows": rows}


def audit(root, baseline, tail=64):
    plan = read(root / "tail64.json")
    plan_check(plan)
    stage = root / "selection"
    require(read(stage / "plan.json") == plan, "bound plan differs")
    for role in ("mini", "small"):
        require(read(stage / role / "engine.json") == baseline[role + "_engine"], "model/layout differs: " + role)
    mapping = read(stage / "mapping.json")
    require(mapping["plan_sha256"] == plan["plan_sha256"] and mapping["mapper_digest"] == baseline["mapper_digest"], "checkpoint/plan differs")
    capture = read(stage / "mini/capture.json")
    require(capture["plan_sha256"] == plan["plan_sha256"], "capture plan differs")
    captures = {r["uid"]: r for r in capture["records"]}
    require(len(captures) == len(capture["records"]) == 6, "need six distinct fresh captures")
    require({j["uid"] for j in plan["items"]} == set(baseline["rows"]), "frozen six IDs differ")
    rows = []
    for job in plan["items"]:
        uid, ids, case = job["uid"], job["boundary"]["input_ids"], job["selection_case"]
        old = baseline["rows"][uid]
        n = len(ids) - tail
        require(digest(ids) == old["prompt_sha256"] and digest(ids + [case["target_token_id"]]) == old["case"]["input_ids_sha256"], "document/token order differs")
        require(all(case[k] == old["case"][k] for k in ("id", "family", "input_ids_sha256", "target_token_id")), "gold/document differs")
        require(job["generation"] == old["generation"] and job["prefix_length"] == case["prefix_length"] == n,
                "generation or earlier prefix differs")
        require(job["boundary"]["native_head_tokens"] == 0 and job["boundary"]["native_suffix_tokens"] == tail
                and job["boundary"]["mapped_context_tokens"] == n, "tail partition differs")
        cap = captures[uid]
        require(cap["prefix_length"] == n and cap["reused"] is False and cap["artifact"] == "mini-" + digest(ids[:n]),
                "must recapture earlier prefix, not crop retained convolution history")
        entry = mapping["items"][uid]
        translation = entry["translation"]
        require(translation["mapper_sha256"] == baseline["mapper_digest"] and translation["prefix_length"] == n
                and translation["source_input_ids_sha256"] == translation["target_input_ids_sha256"] == digest(ids[:n])
                and translation["embedding_positions"] == [0, n] and len(translation["maps"]) == 288, "translation provenance differs")
        record = read(stage / "responses/mapped" / (digest(uid) + ".json"))
        require(record["plan_sha256"] == plan["plan_sha256"] and record["identity"] == baseline["small_engine"]["identity"]
                and record["mapping_receipt"] == entry, "repair response/checkpoint differs")
        nll = score(record, job)
        loaded = record["load_receipts"]
        require(sorted(r["rank"] for r in loaded) == list(range(8)), "Small TP8 receipts required")
        for receipt in loaded:
            require(receipt["prefix_length"] == n and receipt["prefix_sha256"] == digest(ids[:n])
                    and receipt["native_prompt_start"] == n and receipt["native_prompt_stop"] == len(ids)
                    and receipt["native_tokens_expected"] == receipt["native_tokens_scheduled"] == receipt["native_tokens_observed"] == tail
                    and receipt["prefill_complete"] is True, "native tail not fully executed")
            pos = n
            for i, chunk in enumerate(receipt["native_prefill_chunks"]):
                require(chunk["start"] == pos and chunk["stop"] > pos and chunk["restored_prefix"] == (i == 0)
                        and chunk["scheduled"] == chunk["observed"] == chunk["stop"] - pos, "suffix has gaps/overlap")
                pos = chunk["stop"]
            require(pos == len(ids), "suffix does not reach final prompt token")
        rows.append({"id": uid, "family": case["family"], "input_ids_sha256": case["input_ids_sha256"],
                     "gold_token_id": case["target_token_id"], "prefix_length": n, "native_suffix_tokens": tail,
                     "native_nll": old["scores"]["big"], "one_tail_nll": old["scores"]["mapped"], "tail64_nll": nll,
                     "tail64_minus_native_nats": nll - old["scores"]["big"],
                     "capture_and_disk_wall_seconds": cap["capture_and_disk_wall_seconds"],
                     "map_and_disk_wall_seconds": entry["map_stage_wall_seconds"],
                     "generation_and_receipts_wall_seconds": record["native_generation_and_receipts_wall_seconds"],
                     "baseline_generation_and_receipts_wall_seconds": old["mapped_generation_and_receipts_wall_seconds"],
                     "attempt_sha256": digest(record), "capture_sha256": digest(cap)})
    phases = {name: read(root / (name + ".json")) for name in ("capture-mini", "capture-small", "map-", "generate-small")}
    require(all(v["returncode"] == 0 for v in phases.values()), "stage failed")
    return {"format": "inkling-nonpublic-tail64-audit-v1", "verified": True,
            "scope": "six frozen held-out boundary tokens, one document per family; no public quality claim",
            "baseline_plan_sha256": baseline["plan_sha256"], "tail64_plan_sha256": plan["plan_sha256"],
            "mapper_digest": baseline["mapper_digest"], "model_layouts": {k: baseline[k] for k in ("mini_engine", "small_engine")},
            "means": {k: fmean(r[k] for r in rows) for k in ("native_nll", "one_tail_nll", "tail64_nll")},
            "rows": rows, "stage_timings": phases,
            "timing_limit": "Separate disk-staged phase wall times; startup included in stage totals. Different host vs baseline. No sum claimed as live TTFT or isolated tail kernel cost."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-root", type=Path)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--repair-root", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.baseline_root:
        args.reference.write_text(json.dumps(baseline_reference(args.baseline_root), indent=2) + "\n")
    if args.repair_root:
        report = audit(args.repair_root, read(args.reference))
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps({"verified": report["verified"], "means": report["means"]}))


if __name__ == "__main__":
    main()
