"""Native Mini generation for a verified finish=length subset at2048 tokens."""

import json
import os
from pathlib import Path

from kvt_vllm import inkling_long_quality_runtime as long
from kvt_vllm.inkling_natural_quality_runtime import validate_bundle
from kvt_vllm.inkling_transfer import atomic_write, digest, file_digest

BUDGET = 2048
SCOPE = "natural-native-output-budget2048-v1"


def implementation():
    return digest([long.implementation(), file_digest(Path(__file__)), BUDGET])


class Service(long.Service):
    answer_budget = BUDGET
    scope = SCOPE

    def implementation_digest(self):
        return implementation()


def measure(args):
    bundle = json.loads(args.inputs.read_text())
    originals, _ = validate_bundle(bundle["original"], args.length)
    originals = {j["uid"]: j for j in originals}
    plan = bundle["plan"]
    long.check_plan(plan)
    if os.environ.get("INKLING_LONG_PHASE") != "native-mini" or bundle["budget"] != BUDGET or not plan["items"]:
        raise ValueError("wrong budget-only native mode")
    for job in plan["items"]:
        old = originals[job["uid"]]
        if job != dict(old, generation=dict(old["generation"], max_tokens=BUDGET)):
            raise ValueError("native rerun changed more than completion budget")
    long.standalone(args, dict(plan=plan), plan["items"], "mini", scope=SCOPE, identity=implementation)
    summary = json.loads((args.output / "summary.json").read_text())
    summary.update(generation_budget=BUDGET, budget_request_manifest_sha256=file_digest(args.inputs))
    atomic_write(args.output / "summary.json", summary)


if __name__ == "__main__":
    long.base.main(service_class=Service, measure_fn=measure, description=__doc__)
