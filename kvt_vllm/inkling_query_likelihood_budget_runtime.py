"""Budget-only replay of frozen reranker selections; zero new likelihood queries."""

import json
from pathlib import Path

from kvt_vllm import inkling_query_likelihood_runtime as original
from kvt_vllm.inkling_query_likelihood import POLICY, selection
from kvt_vllm.inkling_transfer import atomic_write, digest, file_digest

BUDGET = 2048
SCOPE = "natural-query-likelihood-output-budget2048-v1"


def implementation():
    return digest([original.implementation(), file_digest(Path(__file__)), BUDGET])


class Service(original.Service):
    answer_budget = BUDGET
    scope = SCOPE

    def implementation_digest(self):
        return implementation()


def jobs_with_budget(bundle, length):
    jobs, routes = original.linked.validate_natural(bundle, length)
    return [dict(j, generation=dict(j["generation"], max_tokens=BUDGET)) for j in jobs], routes


def measure(args):
    bundle = json.loads(args.inputs.read_text())
    jobs, _ = jobs_with_budget(bundle["natural"], args.length)
    requests = {(r["uid"], r["arm"]) for r in bundle["requests"] if r["uid"] in {j["uid"] for j in jobs}}
    allowed = {(j["uid"], a) for j in jobs for a in ["mapped", "evidence_only"]}
    if (
        bundle["budget"] != BUDGET
        or not requests
        or not requests <= allowed
        or len(bundle["requests"]) != len({(r["uid"], r["arm"]) for r in bundle["requests"]})
    ):
        raise ValueError("invalid frozen capped-only replay set")

    def select(job, tokenizer):
        return selection(job, tokenizer, bundle["shortlists"][job["uid"]], bundle["rerank_receipts"][job["uid"]])

    original.linked.measure(
        args,
        windows=(65536, 131072, 262144),
        scope=SCOPE,
        identity=implementation,
        requests=requests,
        extra_bundle_keys=("policy", "shortlists", "rerank_receipts", "requests", "budget"),
        selector=select,
        policy=POLICY,
        bundle_validator=jobs_with_budget,
    )
    summary = json.loads((args.output / "summary.json").read_text())
    for row in summary["records"]:
        p = args.output / row["file"]
        r = json.loads(p.read_text())
        uid = row["uid"]
        r.update(
            generation=dict(max_tokens=BUDGET, temperature=0, seed=42),
            budget_request_manifest_sha256=file_digest(args.inputs),
            query_likelihood=dict(
                rerank_receipt_sha256=digest(bundle["rerank_receipts"][uid]),
                shortlist_sha256=digest(bundle["shortlists"][uid]),
                reused_frozen_selection=True,
                new_rerank_model_queries=0,
                original_rerank_wall_ms=bundle["rerank_receipts"][uid]["rerank_wall_ms"],
            ),
        )
        atomic_write(p, r)
    summary.update(
        generation_budget=BUDGET, new_rerank_model_queries=0, new_native_answers=0, actual_new_answers=len(requests)
    )
    atomic_write(args.output / "summary.json", summary)


if __name__ == "__main__":
    original.linked.base.main(service_class=Service, measure_fn=measure, description=__doc__)
