"""Budget-only reruns of previously capped linked3072/evidence natural answers."""

import json
from pathlib import Path

from kvt_vllm import inkling_linked_natural_runtime as linked
from kvt_vllm.inkling_transfer import atomic_write, digest, file_digest

BUDGET = 2048
SCOPE = "natural-linked3072-output-budget2048-v1"
WINDOWS = (65536, 131072, 262144)


def implementation():
    return digest([linked.implementation(), file_digest(Path(__file__)), BUDGET])


class Service(linked.Service):
    answer_budget = BUDGET
    scope = SCOPE

    def implementation_digest(self):
        return implementation()


def jobs_with_budget(bundle, length):
    jobs, routes = linked.validate_natural(bundle, length)
    return [dict(j, generation=dict(j["generation"], max_tokens=BUDGET)) for j in jobs], routes


def measure(args):
    bundle = json.loads(args.inputs.read_text())
    if bundle["budget"] != BUDGET:
        raise ValueError("wrong fixed completion budget")
    jobs, _ = jobs_with_budget(bundle["natural"], args.length)
    pending = bundle["requests"]
    requests = {(r["uid"], r["arm"]) for r in pending}
    allowed = {(j["uid"], a) for j in jobs for a in ("mapped", "evidence_only")}
    if not requests or len(requests) != len(pending) or not requests <= allowed:
        raise ValueError("invalid capped-only candidate subset")
    linked.measure(
        args,
        windows=WINDOWS,
        scope=SCOPE,
        identity=implementation,
        requests=requests,
        extra_bundle_keys=("requests", "budget"),
        bundle_validator=jobs_with_budget,
    )
    summary = json.loads((args.output / "summary.json").read_text())
    for row in summary["records"]:
        path = args.output / row["file"]
        record = json.loads(path.read_text())
        record["generation"] = dict(temperature=0, seed=42, max_tokens=BUDGET)
        record["budget_request_manifest_sha256"] = file_digest(args.inputs)
        atomic_write(path, record)
    summary.update(
        generation_budget=BUDGET,
        budget_request_manifest_sha256=file_digest(args.inputs),
        actual_new_answers=len(requests),
        actual_donor_forwards=sum(a == "mapped" for _, a in requests),
        forced_intervention_n=len({u for u, a in requests if a == "mapped"}),
        new_timing_requests=0,
    )
    atomic_write(args.output / "summary.json", summary)


if __name__ == "__main__":
    linked.base.main(service_class=Service, measure_fn=measure, description=__doc__)
