"""Choose genuine full-position cache repair only for long prompts with diffuse Mini attention."""

import argparse
import json
from pathlib import Path

from kvt_vllm.inkling_pilot import bind_root, check_plan, freeze_plan
from kvt_vllm.inkling_worker import _require
from scripts.inkling_window_repair import window_plan


def diffuse(job, threshold=0.60):
    return job["memory"]["original_context_tokens"] >= 1024 and job["coverage"]["before"] < threshold


def prepare(native, coverage, root):
    check_plan(native)
    check_plan(coverage)
    _require(coverage["source_plan_sha256"] == native["plan_sha256"], "foreign coverage features")
    base = window_plan(native)
    cases = {j["uid"]: j for j in coverage["items"]}
    _require(set(cases) == {j["uid"] for j in native["items"]}, "incomplete confidence panel")
    chosen = [j for j in base["items"] if diffuse(cases[j["uid"]])]
    decisions = {j["uid"]: ("original_position_patch" if diffuse(j) else "wide_replay") for j in cases.values()}
    policy = dict(
        name="wide-or-original-position-repair-v1",
        minimum_length=1024,
        mass_threshold=0.60,
        coverage_plan_sha256=coverage["plan_sha256"],
        native_full_prompt_fallback=False,
    )
    p = freeze_plan(
        dict(
            kind="quality",
            quality=native["quality"],
            items=chosen,
            source_plan_sha256=native["plan_sha256"],
            repair_policy=base["repair_policy"],
            dispatch=policy,
        )
    )
    bind_root(root, p)
    (root / "dispatch.json").write_text(json.dumps(dict(policy=policy, by_uid=decisions), sort_keys=True) + "\n")


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    for k in ("native", "coverage", "output"):
        a.add_argument("--" + k, type=Path, required=True)
    v = a.parse_args()
    prepare(json.loads(v.native.read_text()), json.loads(v.coverage.read_text()), v.output)
