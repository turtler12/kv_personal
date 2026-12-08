"""Freeze an input-only posthoc linked variant; audit coverage separately afterward."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from tokenizers import Tokenizer

from kvt_vllm import inkling_linked_anchors as candidate
from kvt_vllm import inkling_linked_evidence as baseline
from kvt_vllm import inkling_pilot as pilot
from kvt_vllm.inkling_transfer import atomic_write, digest, file_digest


def freeze(native, tokenizer, output):
    pilot.check_plan(native)
    originals = [j for j in native["items"] if j["boundary"]["mapped_context_tokens"] >= 1024]
    items, rows = [], []
    for job in originals:
        start = time.perf_counter()
        old = baseline.select(job, tokenizer)
        old_ms = 1000 * (time.perf_counter() - start)
        start = time.perf_counter()
        actual = candidate.select(job, tokenizer)
        elapsed = 1000 * (time.perf_counter() - start)
        assert actual["memory"]["native_evidence_tokens"] <= 3072
        assert len(actual["selective"]["donor_input_ids"]) <= 1024
        assert len(actual["memory"]["bins"]) == 32
        items.append(actual)
        rows.append(
            dict(
                uid=job["uid"],
                original_input_ids_sha256=job["boundary"]["input_ids_sha256"],
                original_tokens=len(job["boundary"]["input_ids"]),
                candidate_cpu_ms=elapsed,
                baseline_cpu_ms=old_ms,
                unchanged_evidence=old["memory"]["native_evidence_spans"] == actual["memory"]["native_evidence_spans"],
                anchors=actual["phrase_anchors"],
                baseline=dict(
                    spans=old["memory"]["native_evidence_spans"], donor_spans=old["selective"]["donor_original_spans"]
                ),
                candidate=dict(
                    spans=actual["memory"]["native_evidence_spans"],
                    donor_spans=actual["selective"]["donor_original_spans"],
                    evidence_tokens=actual["memory"]["native_evidence_tokens"],
                    donor_tokens=len(actual["selective"]["donor_input_ids"]),
                ),
            )
        )
    plan = pilot.freeze_plan(
        dict(
            kind="quality",
            items=items,
            quality=native.get("quality", {}),
            source_plan_sha256=native["plan_sha256"],
            selective_policy=candidate.POLICY,
            selector_sha256=file_digest(Path(candidate.__file__)),
            scope="posthoc input-only phrase-anchor development; not confirmation",
            predeclared_arms=["mapped_replay", "evidence_only"],
        )
    )
    output.mkdir(parents=True, exist_ok=False)
    atomic_write(output / "plan.json", plan)
    declaration = dict(
        plan_sha256=plan["plan_sha256"],
        policy=candidate.POLICY,
        selector_sha256=plan["selector_sha256"],
        source_plan_sha256=native["plan_sha256"],
        posthoc_development=True,
        sealed_access=False,
        labels_used_by_selector=False,
        promotion_requires_new_heldout=True,
        unchanged_router=True,
        maximum_new_mini_requests=len(items),
        maximum_new_small_answer_requests=2 * len(items),
        native_head_requests=0,
        native_baseline_requests=0,
    )
    atomic_write(output / "declaration.json", declaration)
    atomic_write(output / "dry-comparison.json", dict(declaration=declaration, rows=rows))
    return plan


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--native", type=Path, required=True)
    p.add_argument("--tokenizer", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    tok = Tokenizer.from_file(str(a.tokenizer))
    tok.no_padding()
    tok.no_truncation()
    plan = freeze(json.loads(a.native.read_text()), tok, a.output)
    print(json.dumps(dict(plan_sha256=plan["plan_sha256"], n=len(plan["items"]), input_digest=digest(plan["items"]))))


if __name__ == "__main__":
    main()
