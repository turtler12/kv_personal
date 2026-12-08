"""Actual original-panel conditional-wide TTFT with charged packed-head overlap."""

from kvt_vllm import inkling_compact_parallel_timing as parallel
from kvt_vllm import inkling_compact_timing as base
from kvt_vllm import inkling_routed_timing as routed
from kvt_vllm.inkling_transfer import digest, file_digest

SCOPE = parallel.SCOPE + "-conditional-original-panel"


def implementation_sha():
    return digest([parallel.implementation_sha(), routed.implementation_sha(), file_digest(__file__)])


class Service(parallel.Service):
    scope = SCOPE

    def implementation_digest(self):
        return implementation_sha()


def measure(args):
    return routed.measure(args, measure_one_fn=parallel.measure_one, scope=SCOPE, implementation=implementation_sha)


if __name__ == "__main__":
    base.main(service_class=Service, measure_fn=measure, description=__doc__)
