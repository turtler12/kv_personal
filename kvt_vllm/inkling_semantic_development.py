"""Frozen semantic long4 mapped/evidence-only diagnostic; baseline router unchanged."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from tokenizers import Tokenizer

from kvt_vllm import inkling_pilot as pilot
from kvt_vllm import inkling_selective_donor as bounded
from kvt_vllm.inkling_selective_development import compare_frozen_job, stage_heads
from kvt_vllm.inkling_semantic_selector import choose, design
from kvt_vllm.inkling_transfer import atomic_write, digest, file_digest
from kvt_vllm.inkling_worker import _require
from scripts.inkling_lexical_route import route

REPORT_SHA = "74477dbb84a62067a6655e74430843d72f336be26f062049e248df1d3d238893"
CHECKPOINT_SHA = "0fc0eae659f9e5f351c478c03cd734b9798a75475e261a77136626d534e5fee2"
NATIVE_PLAN_SHA = "2837f7b788336c5244f3113b097747cf2c71b2e71f6d9478e879561689875d93"
POLICY = {
    **bounded.POLICY,
    "name": "semantic64-loglinear-evidence-v1",
    "selector_sha256": CHECKPOINT_SHA,
    "fit_report_sha256": REPORT_SHA,
    "semantic_width": 64,
    "native_evidence_amount": "exact frozen lexical token count",
    "seed": "unchanged lexical quarter budget",
    "baseline_router_changed": False,
}


def select(job, tokenizer, state):
    b = job["boundary"]
    ids = b["input_ids"]
    head = b["native_head_tokens"]
    end = job["prefix_length"]
    row = design(ids, head, end, tokenizer, state["table"], state["idf"])
    score = ((row["features"] - state["center"]) / state["scale"]).clamp(-6, 6) @ state["weight"]
    spans = choose(row, score, state["strength"])
    _require(
        sum(z - a for a, z in spans) == sum(z - a for a, z in row["baseline_spans"]),
        "native evidence token amount changed",
    )
    selection = dict(
        row["selection"], ranges=spans, budget_tokens=row["budget"], selected_tokens=sum(z - a for a, z in spans)
    )
    actual = bounded.selected_job(job, tokenizer, selection, policy=POLICY)
    baseline_route = route(selection["ranking"], row["baseline_spans"], head, end)
    actual["semantic_selector"] = dict(
        policy=POLICY,
        original_input_ids_sha256=digest(ids),
        baseline_spans=row["baseline_spans"],
        selected_spans=spans,
        frozen_baseline_route={k: baseline_route[k] for k in ("route", "reason")},
        route_scope="unchanged baseline decision recorded; this diagnostic forces mapped/control arms for all four, not a service score",
        scored_before_any_model_forward=True,
        no_answer_labels=True,
    )
    return actual


def prepare(native, tokenizer, selector):
    pilot.check_plan(native)
    _require(native["plan_sha256"] == NATIVE_PLAN_SHA, "different frozen developer population")
    _require(
        file_digest(selector / "report.json") == REPORT_SHA and file_digest(selector / "selector.pt") == CHECKPOINT_SHA,
        "unfrozen semantic fit",
    )
    report = json.loads((selector / "report.json").read_text())
    _require(
        report["both_gates_improve"]
        and report["selection"] == dict(epoch=29, strength=1.0, tune_coverage=report["selection"]["tune_coverage"]),
        "semantic proxy release gate differs",
    )
    state = torch.load(selector / "selector.pt", map_location="cpu", weights_only=True, mmap=True)
    _require(
        state["table"].shape[1] == 64 and state["weight"].numel() == 132 and state["strength"] == 1.0,
        "wrong compact selector",
    )
    recorded = {r["uid"]: r for r in report["long32_mini_content_proxy"]["cases"]}
    seen, items = set(), []
    for job in native["items"]:
        task = job["boundary"]["eval_id"]
        if task in seen:
            continue
        seen.add(task)
        if job["boundary"]["mapped_context_tokens"] < 1024:
            continue
        actual = select(job, tokenizer, state)
        _require(
            actual["semantic_selector"]["selected_spans"] == recorded[job["uid"]]["semantic_spans"]
            and actual["semantic_selector"]["baseline_spans"] == recorded[job["uid"]]["bm25_spans"],
            "independent deployed selection differs from frozen CPU screen",
        )
        items.append(actual)
    _require(len(items) == 4, "exact first original long case from four tasks required")
    return pilot.freeze_plan(
        dict(
            kind="quality",
            quality=native["quality"],
            items=items,
            source_plan_sha256=native["plan_sha256"],
            selective_policy=POLICY,
            diagnostic=dict(
                selection="first frozen long case per task before answers; no best-case selection",
                new_donor_requests=4,
                new_small_mapped_requests=4,
                new_small_evidence_only_requests=4,
                additional_native_baseline_requests=0,
                arms=["mapped_replay", "evidence_only"],
                baseline_router_changed=False,
                fit_report_sha256=REPORT_SHA,
                selector_sha256=CHECKPOINT_SHA,
                quality_claim="separate n4 diagnostic; not64-case service score",
                latency_claim=False,
            ),
        )
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["prepare", "verify", "capture", "map", "complete"])
    for key in ("native-plan", "selector", "directory", "tokenizer", "opening", "checkpoint", "engine-config"):
        p.add_argument("--" + key, type=Path)
    p.add_argument("--model")
    p.add_argument("--revision")
    p.add_argument("--tp", type=int, default=1)
    p.add_argument("--batch-tokens", type=int, default=1024)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    p.add_argument("--max-model-len", type=int)
    a = p.parse_args()
    if a.mode in {"prepare", "verify"}:
        tokenizer = Tokenizer.from_file(str(a.tokenizer))
        tokenizer.no_padding()
        tokenizer.no_truncation()
        plan = prepare(json.loads(a.native_plan.read_text()), tokenizer, a.selector)
        frozen_path = a.directory / "plan.json"
        if frozen_path.exists():
            frozen = json.loads(frozen_path.read_text())
            pilot.check_plan(frozen)
            _require(
                {k: v for k, v in frozen.items() if k not in {"items", "plan_sha256"}}
                == {k: v for k, v in plan.items() if k not in {"items", "plan_sha256"}},
                "plan metadata changed",
            )
            notes = []
            for left, right in zip(frozen["items"], plan["items"], strict=True):
                compare_frozen_job(left, right, uid=left["uid"], notes=notes)
            atomic_write(
                a.directory / "runtime-selection-audit.json",
                dict(verified=True, plan_sha256=frozen["plan_sha256"], bounded_bm25_ulps=notes),
            )
            plan = frozen
        else:
            _require(a.mode == "prepare", "missing frozen plan")
        if a.mode == "prepare":
            root = pilot.bind_root(a.directory, plan)
            stage_heads(plan, a.opening, root / "small", a.checkpoint)
        return
    plan = json.loads((a.directory / "plan.json").read_text())
    pilot.check_plan(plan)
    _require(plan["selective_policy"] == POLICY and len(plan["items"]) == 4, "unfrozen semantic diagnostic")
    root = pilot.bind_root(a.directory, plan)
    if a.mode == "capture":
        bounded.capture(a, plan, root)
    elif a.mode == "map":
        bounded.map_memory(a, plan, root, policy=POLICY)
    else:
        receipts = []
        for arm in ("mapped_replay", "evidence_only"):
            for j in plan["items"]:
                r = json.loads((root / "replay-responses" / arm / (digest(j["uid"]) + ".json")).read_text())
                ids = j["boundary"]["input_ids"] if arm == "mapped_replay" else j["replay"]["compressed_input_ids"]
                _require(
                    r["status"] == "ok"
                    and r["plan_sha256"] == plan["plan_sha256"]
                    and r["generation"] == j["generation"]
                    and r["actual_input_ids"] == ids
                    and r["actual_input_ids_sha256"] == digest(ids),
                    "semantic answer receipt differs",
                )
                if arm == "mapped_replay":
                    _require(
                        sorted(x["rank"] for x in r["load_receipts"]) == list(range(8))
                        and all(x["prefill_complete"] for x in r["load_receipts"]),
                        "missing actual native suffix rank receipts",
                    )
                receipts.append(dict(uid=j["uid"], arm=arm, actual_input_ids_sha256=digest(ids)))
        atomic_write(
            root / "complete.json",
            dict(plan_sha256=plan["plan_sha256"], records=receipts, baseline_router_changed=False),
        )


if __name__ == "__main__":
    main()
