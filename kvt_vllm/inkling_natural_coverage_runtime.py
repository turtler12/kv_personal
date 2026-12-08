"""Missing linked natural answers only; never timing or promotion authority."""

import json
from pathlib import Path

from kvt_vllm import inkling_linked_natural_runtime as linked
from kvt_vllm.inkling_transfer import digest, file_digest

SCOPE = "natural-linked-six-coverage-diagnostic-v1"
WINDOWS = (65536, 131072, 262144)


def implementation():
    return digest([linked.implementation(), file_digest(Path(__file__))])


class Service(linked.Service):
    scope = SCOPE

    def implementation_digest(self):
        return implementation()


def measure(args):
    bundle = json.loads(args.inputs.read_text())
    pending = bundle["requests"]
    requests = {(r["uid"], r["arm"]) for r in pending}
    jobs, _ = linked.validate_natural(bundle["natural"], args.length)
    expected = {(j["uid"], arm) for j in jobs for arm in ("mapped", "evidence_only")}
    if not requests or len(requests) != len(pending) or not requests <= expected:
        raise ValueError("coverage requests include duplicates, foreign IDs or timings")
    return linked.measure(
        args, windows=WINDOWS, scope=SCOPE, identity=implementation, requests=requests, extra_bundle_keys=("requests",)
    )


if __name__ == "__main__":
    linked.base.main(service_class=Service, measure_fn=measure, description=__doc__)
