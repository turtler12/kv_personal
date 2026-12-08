"""CPU-only early-query evidence screen; no answer labels used in selection or metrics.

Mass is the existing native Q/K content-attention proxy: head-balanced
softmax(QK/sqrt(d)) conditional on document tokens. It does not include native
relative-position terms. Cached first24 probes support prefix-feature screens,
not measured6/12/18-visit runtime or downstream Small quality claims.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

from kvt_vllm.inkling_compact_memory import salience_spans
from kvt_vllm.inkling_evidence_replay import merge_ranges, select_spans
from kvt_vllm.inkling_pilot import check_plan
from kvt_vllm.inkling_selective_donor import lexical_evidence
from kvt_vllm.inkling_transfer import atomic_write, digest, file_digest
from kvt_vllm.inkling_worker import _require
from scripts.inkling_attention_coverage import coverage

EARLY_VISITS = [5, 11, 17, 23]
LATE_VISITS = [29, 35, 41, 47]
THRESHOLD = 0.65


def validate_probe(job, probe, visits, *, early=False):
    b = job["boundary"]
    head, end = b["native_head_tokens"], job["prefix_length"]
    ids = b["input_ids"]
    n = len(ids) - end
    positions = [end + i for i in sorted(set(range(min(32, n))) | set(range(max(0, n - 32), n)))]
    count = (end - head + 255) // 256
    _require(
        probe["original_ids_sha256"] == digest(ids)
        and probe["head"] == head
        and probe["end"] == end
        and probe["chunk"] == 256
        and probe["visits"] == visits
        and probe["q_positions"] == positions,
        "probe has foreign original IDs, positions, or visits: " + job["uid"],
    )
    _require(
        len(probe["mass"]) == len(visits)
        and all(
            len(row) == count and all(math.isfinite(x) and x >= 0 for x in row) and abs(sum(row) - 1) < 1e-4
            for row in probe["mass"]
        ),
        "invalid genuine probe probability mass",
    )
    if early:
        _require(
            sum(s["tokens"] for s in probe["actual_steps"]) == len(ids)
            and all(s["visits"] == 24 and s["tokens"] > 0 for s in probe["actual_steps"]),
            "early source did not cover original input at24visits",
        )


def choose(selection, masses, head, end):
    """Exact existing density-rank RRF, generalized only to one through four probes."""
    rows = selection["ranking"]
    count = len(rows)
    _require(1 <= len(masses) <= 4 and all(len(m) == count for m in masses), "unaligned prefix probes")

    def ranks(values):
        return {idx: rank for rank, idx in enumerate(sorted(range(count), key=lambda i: (-values[i], i)))}

    lexical = [r["score"] for r in rows]
    words = ranks(lexical)
    layers = [ranks([m[i] / (r["range"][1] - r["range"][0]) for i, r in enumerate(rows)]) for m in masses]
    score = [
        sum(1 / (5 + rank[i]) for rank in layers) / len(layers) + (1 / (5 + words[i]) if lexical[i] > 0 else 0)
        for i in range(count)
    ]
    budget = selection["budget_tokens"]
    opening = min(64, budget // 8)
    tail = min(256, budget // 8)
    spans = merge_ranges([[head, head + opening], [end - tail, end]])
    for i in sorted(range(count), key=lambda i: (-score[i], i)):
        proposed = merge_ranges([*spans, rows[i]["range"]])
        if sum(b - a for a, b in proposed) <= budget:
            spans = proposed
    return spans


def mass_in(spans, probe, rows=None):
    rows = probe["mass"] if rows is None else rows
    starts = list(range(probe["head"], probe["end"], probe["chunk"]))
    ends = [min(probe["end"], a + probe["chunk"]) for a in starts]
    average = [sum(values) / len(rows) for values in zip(*rows, strict=True)]
    return coverage(spans, starts, ends, average)


def overlap(a, b):
    a, b = merge_ranges(a), merge_ranges(b)
    intersection = sum(max(0, min(y, v) - max(x, u)) for x, y in a for u, v in b)
    na, nb = sum(y - x for x, y in a), sum(y - x for x, y in b)
    return dict(
        intersection_tokens=intersection,
        jaccard=intersection / (na + nb - intersection),
        reference_recall=intersection / nb,
        selected_precision=intersection / na,
    )


def summarize(rows):
    ref = [r["late_reference_branch"] for r in rows]
    predicted = [r["deployable_branch"] for r in rows]
    values = dict(
        n=len(rows),
        mean_retained_late_mass=mean(r["late_mass_on_selected_spans"] for r in rows),
        median_retained_late_mass=median(r["late_mass_on_selected_spans"] for r in rows),
        minimum_retained_late_mass=min(r["late_mass_on_selected_spans"] for r in rows),
        mean_relative_late_mass=mean(r["relative_to_late_reference_mass"] for r in rows),
        mean_span_jaccard=mean(r["overlap"]["jaccard"] for r in rows),
        mean_reference_span_recall=mean(r["overlap"]["reference_recall"] for r in rows),
        mean_native_evidence_tokens=mean(r["selected_tokens"] for r in rows),
        branch_agreement=sum(a == b for a, b in zip(ref, predicted, strict=True)) / len(rows),
        branch_confusion=dict(
            true_transfer=sum(a and b for a, b in zip(ref, predicted, strict=True)),
            true_fallback=sum(not a and not b for a, b in zip(ref, predicted, strict=True)),
            false_transfer=sum(not a and b for a, b in zip(ref, predicted, strict=True)),
            false_fallback=sum(a and not b for a, b in zip(ref, predicted, strict=True)),
        ),
        late_oracle_branch_agreement=sum(
            r["late_oracle_branch_on_selected_spans"] == r["late_reference_branch"] for r in rows
        )
        / len(rows),
        source_two_pass_visit_token_fraction_mean=mean(r["proposed_two_pass_visit_token_fraction"] for r in rows),
    )
    fixed = [r for r in rows if r["fixed_reference_spans_probe_mass"] is not None]
    values["fixed_span_branch_agreement"] = (
        sum((r["fixed_reference_spans_probe_mass"] >= THRESHOLD) == r["late_reference_branch"] for r in fixed)
        / len(fixed)
        if fixed
        else None
    )
    return values


def screen(native, late, early, wide_plans, tokenizer):
    check_plan(native)
    jobs = [j for j in native["items"] if j["boundary"]["mapped_context_tokens"] >= 1024]
    expected = {j["uid"] for j in jobs}
    _require(len(jobs) == 32 and len(expected) == 32, "require all32 frozen long development cases")
    for probes in [late, early]:
        _require(
            probes["plan_sha256"] == native["plan_sha256"]
            and probes["source_revision"] == "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"
            and set(probes["items"]) == expected,
            "incomplete or foreign genuine probe source",
        )
    _require(
        early["donor_policy"] == "first24-feature-only"
        and early["parity"]["max_attention_mass_error"] < 1e-5
        and set(early["parity"]["sampled_kv_sha256"]) == set(map(str, EARLY_VISITS)),
        "early native feature parity absent",
    )
    wide = {}
    for plan in wide_plans:
        check_plan(plan)
        _require(
            plan["source_plan_sha256"] == native["plan_sha256"] and plan["quality"] == native["quality"],
            "wide source provenance differs",
        )
        for job in plan["items"]:
            _require(job["uid"] not in wide, "duplicate wide case")
            wide[job["uid"]] = job
    _require(set(wide) == {j["uid"] for j in native["items"]}, "missing authentic wide evidence plans")
    rows = []
    for job in jobs:
        uid = job["uid"]
        b = job["boundary"]
        head, end = b["native_head_tokens"], job["prefix_length"]
        ids = b["input_ids"]
        ep, lp = early["items"][uid], late["items"][uid]
        validate_probe(job, ep, EARLY_VISITS, early=True)
        validate_probe(job, lp, LATE_VISITS)
        selection = select_spans(ids, head, end, tokenizer, budget=8192)
        selection["budget_tokens"] = min(8192, (end - head) // 2)
        reference = salience_spans(selection, lp, head, end)
        saved = wide[uid]
        _require(
            saved["replay"]["original_boundary"] == b
            and saved["memory"]["native_evidence_spans"] == reference
            and saved["memory"]["native_evidence_tokens"] == sum(z - a for a, z in reference),
            "recomputed late evidence differs from authentic wide spans: " + uid,
        )
        _require(choose(selection, lp["mass"], head, end) == reference, "generalized selector differs from original4")
        reference_mass = mass_in(reference, lp)
        variants = [("lexical_only", lexical_evidence(ids, head, end, tokenizer)["ranges"], None, 0)]
        variants += [
            (f"early{n}", choose(selection, ep["mass"][:n], head, end), ep["mass"][:n], EARLY_VISITS[n - 1] + 1)
            for n in range(1, 5)
        ]
        variants += [("late4", reference, lp["mass"], 48)]
        for variant, spans, selected_mass, depth in variants:
            late_mass = mass_in(spans, lp)
            selected_tokens = sum(z - a for a, z in spans)
            own = mass_in(spans, ep if variant.startswith("early") else lp, selected_mass) if selected_mass else None
            fixed = (
                mass_in(reference, ep if variant.startswith("early") else lp, selected_mass) if selected_mass else None
            )
            rows.append(
                dict(
                    uid=uid,
                    task=b["eval_id"],
                    variant=variant,
                    original_input_ids_sha256=digest(ids),
                    original_prompt_tokens=len(ids),
                    native_head_tokens=head,
                    evidence_budget_tokens=selection["budget_tokens"],
                    native_evidence_spans=spans,
                    selected_tokens=selected_tokens,
                    reference_native_evidence_spans=reference,
                    late_reference_mass=reference_mass,
                    late_mass_on_selected_spans=late_mass,
                    late_mass_per_visit=[mass_in(spans, lp, [m]) for m in lp["mass"]],
                    relative_to_late_reference_mass=late_mass / reference_mass,
                    overlap=overlap(spans, reference),
                    fixed_reference_spans_probe_mass=fixed,
                    selected_spans_probe_mass=own,
                    late_reference_branch=reference_mass >= THRESHOLD,
                    deployable_branch=own >= THRESHOLD if own is not None else True,
                    branch_source="own early/late contentQK proxy"
                    if own is not None
                    else "current bounded lexical length-only always-transfer long route",
                    late_oracle_branch_on_selected_spans=late_mass >= THRESHOLD,
                    skim_native_visits=depth,
                    actual_cached_early_capture_visits=24 if variant.startswith("early") else None,
                    proposed_two_pass_visit_token_fraction=(
                        depth * len(ids) + 48 * min(2048, len(ids) - selected_tokens)
                    )
                    / (48 * len(ids)),
                    no_answer_labels_used=True,
                )
            )
    groups = defaultdict(list)
    tasks = defaultdict(lambda: defaultdict(list))
    for row in rows:
        groups[row["variant"]].append(row)
        tasks[row["variant"]][row["task"]].append(row)
    return dict(
        format="inkling-early-selector-screen-v1",
        n=32,
        branch_threshold=THRESHOLD,
        native_plan_sha256=native["plan_sha256"],
        early_visits=EARLY_VISITS,
        late_visits=LATE_VISITS,
        original_wide_geometry_verified_cases=32,
        variants={k: summarize(v) for k, v in groups.items()},
        by_task={k: {t: summarize(r) for t, r in v.items()} for k, v in tasks.items()},
        rows=rows,
        early_native_parity=early["parity"],
        new_model_requests=0,
        answer_files_read=0,
        mass_definition="conditional document-only head-balanced nativeQK content softmax, excludes relative-position terms",
        cost_scope="visit-token estimate only; no measured6/12/18-visit runtime or Small quality result",
        branch_scope="reference late4 on saved wide spans; early own-selected and fixed-reference-spans decisions reported separately",
        diagnostic_late_oracle_not_available_to_early_runtime=True,
    )


def main():
    from tokenizers import Tokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    for key in ["native", "late", "early", "tokenizer", "output"]:
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--wide", type=Path, nargs="+", required=True)
    args = parser.parse_args()
    tok = Tokenizer.from_file(str(args.tokenizer))
    tok.no_padding()
    tok.no_truncation()
    result = screen(
        *[json.loads(p.read_text()) for p in [args.native, args.late, args.early]],
        [json.loads(p.read_text()) for p in args.wide],
        tok,
    )
    result["source_file_sha256"] = {
        str(p): file_digest(p) for p in [args.native, args.late, args.early, args.tokenizer, *args.wide]
    }
    result["implementation_sha256"] = file_digest(Path(__file__))
    args.output.mkdir(parents=True, exist_ok=True)
    atomic_write(args.output / "report.json", result)
    atomic_write(args.output / "summary.json", {k: v for k, v in result.items() if k != "rows"})
    print(json.dumps(result["variants"], indent=2))


if __name__ == "__main__":
    main()
