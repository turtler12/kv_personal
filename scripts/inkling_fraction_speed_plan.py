"""Move a length-only fraction of a real-text timing prompt into Small's native suffix."""

import argparse
import copy
from pathlib import Path

from kvt_vllm.inkling_pilot import check_plan, freeze_plan
from kvt_vllm.inkling_transfer import digest
from scripts.inkling_official_inventory import read, save


def plan_for_fraction(original, denominator):
    check_plan(original)
    if original["kind"] != "latency" or denominator not in (2, 4):
        raise ValueError("expected the frozen real-text latency plan and a half or quarter tail")
    new = copy.deepcopy(original)
    del new["plan_sha256"]
    new["original_fixed_tail_plan_sha256"] = original["plan_sha256"]
    new["repair_policy"] = dict(
        native_tail_numerator=1,
        native_tail_denominator=denominator,
        minimum_original_document_tail=1024,
        final_prompt_token=1,
    )
    for j in new["items"]:
        b = j["boundary"]
        ids = b["input_ids"]
        h = b["native_head_tokens"]
        assert b["input_ids_sha256"] == digest(ids) and b["native_suffix_tokens"] == 1025
        assert len(ids) == j["prefix_length"] + 1025 and j["generation"]["max_tokens"] == 1
        doc = len(ids) - h - 1
        keep = max(1024, doc // denominator)
        n = len(ids) - 1 - keep
        assert h < n <= j["prefix_length"]
        j["source_artifact"] = "mini-" + digest(ids[:n])
        j["prefix_length"] = n
        b.update(mapped_context_tokens=n - h, native_suffix_tokens=keep + 1)
    return freeze_plan(new)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--denominator", type=int, required=True, choices=(2, 4))
    args = p.parse_args()
    save(args.output, plan_for_fraction(read(args.input), args.denominator))
