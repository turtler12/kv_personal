"""Frozen 8,192-token linked evidence, bounded genuine donor, six natural originals."""

import json
from pathlib import Path

from kvt_vllm import inkling_linked_natural_runtime as linked
from kvt_vllm.inkling_linked_large_evidence import POLICY, select
from kvt_vllm.inkling_transfer import digest, file_digest

SCOPE = "natural-linked-8192-six-diagnostic-v1"
WINDOWS = (65536, 131072, 262144)


def implementation():
    return digest(
        [
            linked.implementation(),
            file_digest(Path(__file__)),
            file_digest(Path(__file__).with_name("inkling_linked_large_evidence.py")),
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
    arms = ("mapped", "evidence_only") if args.length == 65536 else ("timing", "mapped", "evidence_only")
    requests = {(j["uid"], a) for j in jobs for a in arms}
    if len(jobs) != 2 or bundle["policy"] != POLICY:
        raise ValueError("large evidence frozen policy/population changed")
    return linked.measure(
        args,
        windows=WINDOWS,
        scope=SCOPE,
        identity=implementation,
        requests=requests,
        extra_bundle_keys=("policy",),
        selector=select,
        policy=POLICY,
    )


if __name__ == "__main__":
    linked.base.main(service_class=Service, measure_fn=measure, description=__doc__)
