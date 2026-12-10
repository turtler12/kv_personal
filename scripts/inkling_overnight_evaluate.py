"""Audit one frozen selector-free checkpoint across official answers and native/transfer TTFT.

A run/checkpoints/*.json registration supplies index, checkpoint_sha256, donor_visits,
fixed_policy, membership, paired, native_dirs, latency_dir and latency_plan. Paths may
be absolute or relative to the run. The evaluator reads the original per-request files.
"""

import argparse
import hashlib
import json
import math
import statistics
import sys
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

TASKS = (
    "arc_chat",
    "hellaswag",
    "piqa",
    "zebralogic",
    "quality_chat",
    "contractnli",
    "bamboo",
    "longbench2_chat",
    "ruler",
    "mrcr",
    "locomo",
    "math500",
    "deveval",
)
DEADLINE = "2026-12-10T17:44:00+00:00"
ARMS = ("small", "big", "mapped")


def expect(test, reason):
    if not test:
        raise ValueError(reason)


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def canonical(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode()).hexdigest()


def composite(run, entry):
    expected = entry["fixed_policy"].get("auxiliary_recipe")
    if expected:
        body = {k: v for k, v in expected.items() if k != "recipe_digest"}
        expect(
            expected["recipe_digest"] == canonical(body) == entry["recipe_digest"], "invalid composite recipe digest"
        )
        expect(
            expected["base_mapper_digest"] == entry["mapper_digest"]
            and expected["base_index_sha256"] == entry["checkpoint_sha256"],
            "composite base differs",
        )
        aux_file = run / entry["auxiliary_index"]
        aux = read(aux_file)
        expect(
            sha(aux_file) == expected["auxiliary_index_sha256"]
            and aux["selected"]["sha256"] == expected["auxiliary_weight_sha256"]
            and aux["exact_global_visit"] == expected["auxiliary_anchor_visit"],
            "composite auxiliary differs",
        )
        expect(
            expected["selector"] is False and expected["document_tail"] == entry["fixed_policy"]["document_tail"],
            "composite selector or fixed tail differs",
        )
    else:
        expect(entry.get("recipe_digest", entry["mapper_digest"]) == entry["mapper_digest"], "unregistered composition")
    return expected


def receipts(ranks):
    expect(len(ranks) == 8 and {r["rank"] for r in ranks} == set(range(8)), "incomplete TP8 load")
    for r in ranks:
        expect(
            r["prefill_complete"]
            and r["native_tokens_observed"] == r["native_tokens_expected"]
            and r["prefix_length"] > 0,
            "incomplete prefix restore",
        )


def scores(run, entry):
    composition = composite(run, entry)
    membership = read(run / entry["membership"])
    counts = Counter(x["dataset"] for x in membership.values())
    expect(counts == {t + "@off": 100 for t in TASKS}, "membership must contain 100 questions for all 13 tasks")
    rows, seen = defaultdict(list), set()
    with (run / entry["paired"]).open() as stream:
        for line in stream:
            r = json.loads(line)
            uid, task = r["uid"], r["dataset"]
            e = membership[uid]
            expect(uid not in seen and task == e["dataset"] and r["doc"] == e["doc"], "wrong question or duplicate")
            seen.add(uid)
            expect(
                r["mapper_digest"] == entry["mapper_digest"] and r["fixed_policy"] == entry["fixed_policy"],
                "different quality checkpoint or policy",
            )
            expect(r["original_input_ids_sha256"] == e["input_ids_sha256"], "original prompt changed")
            arms = r["answers"]
            expect(set(arms) == set(ARMS), "missing one of the three arms")
            for key, a in arms.items():
                expect(
                    a["status"] == "ok" and a["score_status"] == "scored" and 0 <= a["score"] <= 1,
                    "unscored or invalid score",
                )
                expect(
                    a["input_ids_sha256"] == e["input_ids_sha256"]
                    and a["model_revision"] == e["model_revisions"]["small" if key == "small" else "big"],
                    "different model revision or input",
                )
                if a.get("options"):
                    expect(
                        len(a["options"]) == len(a["mean_token_nll"]) and a["prediction_index"] is not None,
                        "missing option likelihoods",
                    )
                else:
                    expect(
                        a["generation"] == e["generation"]
                        and a["gen_tokens"] == len(a["raw_output_ids"])
                        and a["gen_tokens"] <= e["generation"]["max_tokens"],
                        "generation evidence disagrees",
                    )
            mapped = arms["mapped"]
            recipe_digest = entry.get("recipe_digest", entry["mapper_digest"])
            expect(r.get("recipe_digest", r["mapper_digest"]) == recipe_digest, "unmatched answer recipe")
            if composition:
                mr = r["mapping_receipt"]
                expect(
                    mr["recipe"] == composition
                    and mr["translation"]["recipe_digest"] == recipe_digest
                    and mr["translation"]["mapper_sha256"] == entry["mapper_digest"],
                    "unmatched physical answer composition",
                )
                expect(
                    r["actual_auxiliary_prefix_tokens"] == r["actual_translated_prefix_tokens"]
                    and r["auxiliary_native_completed_blocks"] == composition["auxiliary_anchor_visit"],
                    "unmatched actual auxiliary execution",
                )
            if mapped.get("options"):
                choices = mapped["choice_receipts"]
                expect(len(choices) == len(mapped["options"]), "missing choice receipts")
                for choice in choices:
                    tokens = choice.get("tokens") or [choice]
                    for token in tokens:
                        receipts(token["load_receipts"])
            else:
                receipts(mapped["load_receipts"])
                trans = mapped["mapped_receipt"]["translation"]
                expect(trans["mapper_sha256"] == entry["mapper_digest"], "unmatched mapped-answer weights")
            rows[task].append({k: (a["score"], a["gen_tokens"]) for k, a in arms.items()})
    result = {}
    for t, rs in rows.items():
        task = result[t] = {k: statistics.mean(r[k][0] for r in rs) for k in ARMS}
        diff = [r["mapped"][0] - r["big"][0] for r in rs]
        delta = statistics.mean(diff)
        half_width = 1.96 * statistics.stdev(diff) / math.sqrt(len(rs)) if len(rs) > 1 else None
        task.update(
            n=len(rs),
            paired_delta=delta,
            paired_question_ci95_normal=[delta - half_width, delta + half_width] if half_width is not None else None,
            mean_output_tokens={},
        )
        for k in ARMS:
            lengths = [r[k][1] for r in rs if r[k][1] is not None]
            task["mean_output_tokens"][k] = statistics.mean(lengths) if lengths else None
    complete = seen == set(membership)
    return dict(
        tasks=result,
        coverage={task: {"scored": len(rows[task]), "expected": counts[task]} for task in sorted(counts)},
        scored=len(seen),
        expected=len(membership),
        complete=complete,
        macro={k: statistics.mean(s[k] for s in result.values()) for k in ARMS} if complete else None,
    )


def timing_observations(run, entry, source):
    composition = composite(run, entry)
    root = run / source["latency_dir"]
    deploy = read(root / "deployment.json")
    expect(
        deploy["mapper_index_sha256"] == entry["checkpoint_sha256"]
        and deploy["allocation_included"]
        and deploy["startup_excluded"],
        "wrong timing checkpoint or clock boundary",
    )
    expect(deploy.get("composite_recipe") == composition, "profiling a different composite")
    verified_overlay = False
    if deploy.get("fast_overlay_proof_sha256"):
        proof = run / source["parity_proof"]
        expect(sha(proof) == deploy["fast_overlay_proof_sha256"], "different fast overlay proof")
        gate = read(proof)
        expect(
            composition
            and gate["complete"]
            and gate["recipe"] == composition
            and all(
                gate["deployments"][r]["deployment_sha256"] == deploy[r]["deployment_sha256"] for r in ("mini", "small")
            )
            and len({i["prefix_sha256"] for i in gate["items"]}) >= 2
            and all(
                i["all_target_tensors_equal"] == 8 * 48 * 6
                and i["equal_target_bytes"] > 0
                and i["recipe_digest"] == composition["recipe_digest"]
                for i in gate["items"]
            ),
            "incomplete complete-cache parity proof",
        )
        verified_overlay = True
    rx = deploy["small"]
    expect(rx["settings"]["enable_prefix_caching"] is False, "receiver reused a prefix")
    plan = read(run / source["latency_plan"])
    expect(
        canonical({k: v for k, v in plan.items() if k != "plan_sha256"}) == plan["plan_sha256"], "timing plan changed"
    )
    jobs = {(j["uid"], len(j["boundary"]["input_ids"]) - j["prefix_length"]): j for j in plan["items"]}
    expect(len(jobs) == len(plan["items"]), "duplicate timing job at fixed suffix")
    declared = plan.get("repair_policy", {}).get("document_tail_tokens", plan.get("fixed_document_tail"))
    tails = declared if isinstance(declared, list) else [declared]
    tail = entry["fixed_policy"]["document_tail"]
    expect(tail in tails, "timing did not include declared tail")
    leave_final = plan.get("repair_policy", {}).get("original_last_token_native", False)
    by_length = defaultdict(dict)
    for r in read(root / "summary.json")["records"]:
        if r["arm"] != "mapped":
            continue
        j = jobs[r["uid"], r["native_tail_tokens"]]
        if len(tails) > 1 and r["native_tail_tokens"] != tail + int(leave_final):
            continue
        if leave_final:
            expect(r["native_tail_tokens"] == tail + 1, "timed suffix differs from policy")
        expect(not r.get("diagnostic_only"), "profiling run cannot establish speed")
        ids = j["boundary"]["input_ids"]
        h = j["boundary"]["input_ids_sha256"]
        n = len(ids)
        expect(
            r["status"] == "ok" and r["original_input_ids_sha256"] == h and r["prompt_tokens"] == n,
            "mismatched timing question",
        )
        term, tr = r["terminal"], r["translation"]
        expect(
            tr.get("positions_preserved")
            and not tr.get("unfitted_early_proxy")
            and (
                tr.get("all_six_state_groups")
                or (
                    verified_overlay
                    and tr.get("auxiliary_overlay_required_before_publish")
                    and tr.get("scope") == "auxiliary-retained-base-only"
                    and tr["recipe_digest"] == composition["recipe_digest"]
                )
            )
            and tr["donor_visits"] == entry["donor_visits"]
            and tr["native_head_tokens"] == j["boundary"]["native_head_tokens"]
            and term["injected_tokens"] == j["prefix_length"]
            and term["original_prompt_tokens"] == n
            and r["native_tail_tokens"] == n - j["prefix_length"],
            "timed different transfer boundary",
        )
        expect(
            len(r["donor_step_trace"]) == 8
            and all(
                sum(s["tokens"] for s in rank) == j["prefix_length"]
                and all(s["visits"] == entry["donor_visits"] for s in rank)
                for rank in r["donor_step_trace"]
            ),
            "donor did not execute declared depth",
        )
        if composition:
            from kvt_vllm.inkling_official_auxiliary import check_capture

            expect(r["recipe_digest"] == composition["recipe_digest"], "timing used a different composition")
            aux = tr["auxiliary"]
            expect(
                aux["checkpoint_index_sha256"] == composition["auxiliary_index_sha256"]
                and aux["exact_global_visit"] == composition["auxiliary_anchor_visit"]
                and aux["exact_early_state_tensors"]
                == (8 * 6 * composition["auxiliary_anchor_visit"] if composition["auxiliary_capture_early"] else 0)
                and aux["dtype"] == composition["auxiliary_weight_dtype"],
                "timed different auxiliary overlay",
            )
            check_capture(
                r["auxiliary_capture"], j, composition["auxiliary_anchor_visit"], composition["auxiliary_capture_early"]
            )
        receipts(term["load_receipts"])
        wall = r["client_ttft_ms"] / 1000
        expect(wall > 0 and len(r["token_ids"]) == 1, "missing end-to-end first token")
        by_length[n].setdefault(h, []).append(wall)
    return by_length, rx["identity"]["model_revision"]


def timing(run, entry):
    by_length = defaultdict(lambda: defaultdict(list))
    revision = None
    for source in entry.get("timings", [entry]):
        observed, seen_revision = timing_observations(run, entry, source)
        expect(revision in (None, seen_revision), "mixed receiver revisions")
        revision = seen_revision
        for n, data in observed.items():
            for h, values in data.items():
                by_length[n][h].extend(values)
    if revision is None:
        return {}
    controls = []
    for loc in entry["native_dirs"]:
        d = run / loc
        summary = read(d / "summary.json")
        identity = summary["identity"].get("identity", summary["identity"])
        expect(
            summary["role"] == "small"
            and summary["tp"] == 8
            and summary["prefix_caching"] is False
            and identity["model_revision"] == revision,
            "unmatched native control",
        )
        values = defaultdict(list)
        for f in d.glob("*.json"):
            v = read(f)
            if isinstance(v, dict) and "call_seconds" in v:
                expect(v["status"] == "ok" and len(v["output_ids"]) == 1, "failed native timing")
                values[(v["prompt_tokens"], v["input_ids_sha256"])].append(v["call_seconds"])
        controls.append((str(d), values))
    curve = {}
    for length, by_hash in sorted(by_length.items()):
        matched = [
            (name, statistics.median([statistics.median(v[(length, h)]) for h in by_hash]))
            for name, v in controls
            if all((length, h) in v for h in by_hash)
        ]
        expect(matched and len(by_hash) >= 3, f"need three distinct matched native prompts at {length}")
        fastest, native = min(matched, key=lambda m: m[1])
        mapped = statistics.median([statistics.median(x) for x in by_hash.values()])
        curve[length] = dict(
            n=len(by_hash),
            native_seconds=native,
            mapped_seconds=mapped,
            speedup=native / mapped,
            strongest_native=fastest,
        )
    return curve


def evaluate(run):
    result = {}
    for path in sorted((run / "checkpoints").glob("*.json")):
        item = result[path.stem] = dict(passed=False, errors={})
        try:
            entry = read(path)
            expect(sha(run / entry["index"]) == entry["checkpoint_sha256"], "index digest mismatch")
            index = read(run / entry["index"])
            expect(entry["mapper_digest"] == canonical(index), "canonical digest disagrees with index")
            composite(run, entry)
            expect(entry["fixed_policy"]["selector"] is False, "selector present")
        except (OSError, ValueError, KeyError, TypeError) as error:
            item["errors"]["registration"] = str(error)
            continue
        for name, fn in (("quality", scores), ("latency", timing)):
            try:
                item[name] = fn(run, entry)
                if name == "quality" and not item[name]["complete"]:
                    q = item[name]
                    item["errors"][name] = f"scored only {q['scored']}/{q['expected']} questions"
                if name == "latency":
                    curve = item[name]
                    if not (32768 in curve and 65536 in curve and max(curve, default=0) > 65536):
                        item["errors"][name] = (
                            "missing 32K/64K/long-context timing cells" if curve else "awaiting matched timing"
                        )
            except (OSError, ValueError, KeyError, TypeError) as error:
                item["errors"][name] = str(error)
        if not item["errors"]:
            macro = item["quality"]["macro"]
            item["passed"] = item["latency"][65536]["speedup"] >= 3 and macro["mapped"] >= macro["big"] - 0.02
    return dict(
        updated_utc=datetime.now(UTC).isoformat(),
        deadline_utc=DEADLINE,
        passed=any(c["passed"] for c in result.values()),
        candidates=result,
        status="evaluated" if result else "awaiting first frozen speed-and-quality registration",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    report = evaluate(args.run)
    out = args.run / "progress.json"
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, indent=2) + "\n")
    tmp.replace(out)
    print(json.dumps(report))
    raise SystemExit(0 if report["passed"] else 1)
