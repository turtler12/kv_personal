"""Once-only mapped/passages validation with the unchanged frozen8192 selector."""

import json
from pathlib import Path

from kvt_vllm import inkling_linked_natural_runtime as linked
from kvt_vllm.inkling_large_validation_native import PLAN, ROUTES, validate
from kvt_vllm.inkling_linked_large_evidence import POLICY, select
from kvt_vllm.inkling_transfer import digest, file_digest

SCOPE = "prospective-natural8192-six-v1"
WINDOWS = (65536, 131072, 262144)


def implementation():
    return digest(
        [
            linked.implementation(),
            file_digest(Path(__file__)),
            file_digest(Path(__file__).with_name("inkling_linked_large_evidence.py")),
            POLICY,
            PLAN,
            ROUTES,
        ]
    )


class Service(linked.Service):
    scope = SCOPE

    def implementation_digest(self):
        return implementation()


def measure(args):
    bundle = json.loads(args.inputs.read_text())
    jobs, _ = validate(bundle["natural"], args.length)
    if bundle["policy"] != POLICY:
        raise ValueError("prospective selector changed")
    requests = {(j["uid"], arm) for j in jobs for arm in ("mapped", "evidence_only")}
    return linked.measure(
        args,
        windows=WINDOWS,
        scope=SCOPE,
        identity=implementation,
        requests=requests,
        extra_bundle_keys=("policy",),
        selector=select,
        policy=POLICY,
        bundle_validator=validate,
    )


if __name__ == "__main__":
    linked.base.main(service_class=Service, measure_fn=measure, description=__doc__)
