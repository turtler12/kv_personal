"""Genuine ridge QA using a frozen actual-Mini query-likelihood selection."""

import json
from pathlib import Path

from kvt_vllm import inkling_linked_natural_runtime as linked
from kvt_vllm.inkling_query_likelihood import POLICY, SCOPE, selection
from kvt_vllm.inkling_transfer import atomic_write, digest, file_digest


def implementation():
    return digest(
        [
            linked.implementation(),
            file_digest(Path(__file__)),
            file_digest(Path(selection.__code__.co_filename)),
            POLICY,
        ]
    )


class Service(linked.Service):
    scope = SCOPE

    def implementation_digest(self):
        return implementation()


def measure(args):
    bundle = json.loads(args.inputs.read_text())
    jobs, _ = linked.validate_natural(bundle["natural"], args.length)

    def select(job, tokenizer):
        return selection(job, tokenizer, bundle["shortlists"][job["uid"]], bundle["rerank_receipts"][job["uid"]])

    linked.measure(
        args,
        windows=(65536, 131072, 262144),
        scope=SCOPE,
        identity=implementation,
        requests={(j["uid"], a) for j in jobs for a in ["mapped", "evidence_only"]},
        extra_bundle_keys=("policy", "shortlists", "rerank_receipts"),
        selector=select,
        policy=POLICY,
    )
    summary = json.loads((args.output / "summary.json").read_text())
    for row in summary["records"]:
        path = args.output / row["file"]
        r = json.loads(path.read_text())
        uid = row["uid"]
        r["query_likelihood"] = dict(
            rerank_receipt_sha256=digest(bundle["rerank_receipts"][uid]),
            shortlist_sha256=digest(bundle["shortlists"][uid]),
            shared_selector_reused_between_matched_arms=True,
            rerank_wall_ms=bundle["rerank_receipts"][uid]["rerank_wall_ms"],
            shortlist_cpu_ms=bundle["shortlists"][uid]["shortlist_cpu_ms"],
            actual_rerank_forward_tokens=bundle["rerank_receipts"][uid]["actual_mini_forward_tokens"],
            no_serving_ttft_claim=True,
        )
        atomic_write(path, r)


if __name__ == "__main__":
    linked.base.main(service_class=Service, measure_fn=measure, description=__doc__)
