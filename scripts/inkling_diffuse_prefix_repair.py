"""For diffuse long prompts, bound the translated prefix to 64 tokens and preserve all original IDs."""

import argparse
import json
from pathlib import Path

from kvt_vllm.inkling_pilot import _job, bind_root, check_plan, freeze_plan
from kvt_vllm.inkling_transfer import atomic_write
from kvt_vllm.inkling_worker import _require

RULE = {"minimum_context_tokens": 1024, "minimum_wide_attention_mass": 0.65, "translated_context_tokens": 64}


def prepare(native, coverage, directory):
    check_plan(native)
    check_plan(coverage)
    _require(coverage["source_plan_sha256"] == native["plan_sha256"], "unexpected feature corpus")
    sources = {r["uid"]: r for r in coverage["items"]}
    jobs = []
    routes = {}
    for j in native["items"]:
        old = j["boundary"]
        row = sources[j["uid"]]
        length = old["mapped_context_tokens"]
        _require(
            row["replay"]["original_boundary"]["input_ids_sha256"] == old["input_ids_sha256"],
            "different original request",
        )
        mass = row.get("coverage", {}).get("before")
        if length < 1024:
            mode = "short"
        else:
            _require(mass is not None and 0 <= mass <= 1, "missing donor mass")
            mode = "mapped_prefix_64" if mass < 0.65 else "wide"
        routes[j["uid"]] = dict(route=mode, attention_mass=mass)
        if mode != "mapped_prefix_64":
            continue
        n = RULE["translated_context_tokens"]
        recompute = length - n
        boundary = dict(old, mapped_context_tokens=n, native_suffix_tokens=old["native_suffix_tokens"] + recompute)
        job = _job(j["uid"], boundary, j["generation"], item_id=j["item_id"], messages=j["messages"])
        h = old["native_head_tokens"]
        job["repair"] = dict(
            input_ids_unchanged=True,
            source_prefix_tokens=job["prefix_length"],
            native_recomputed_original_tokens=recompute,
            native_recomputed_document_fraction=recompute / length,
            translated_positions=[h, h + n],
            routing_full_donor_prompt_tokens=len(old["input_ids"]),
            native_head_tokens=h,
            original_context_tokens=length,
        )
        jobs.append(job)
    _require(len(jobs) == 9 and len(routes) == 64, "unexpected frozen cohort")
    p = freeze_plan(
        dict(
            kind="quality",
            quality=native["quality"],
            source_plan_sha256=native["plan_sha256"],
            coverage_plan_sha256=coverage["plan_sha256"],
            repair_policy=RULE,
            items=jobs,
        )
    )
    bind_root(directory, p)
    atomic_write(directory / "dispatch.json", dict(rule=RULE, routes=routes, plan_sha256=p["plan_sha256"]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for opt in ("native", "coverage", "output"):
        p.add_argument("--" + opt, type=Path, required=True)
    a = p.parse_args()
    prepare(json.loads(a.native.read_text()), json.loads(a.coverage.read_text()), a.output)
