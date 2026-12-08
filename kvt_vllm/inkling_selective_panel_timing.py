"""Same bounded policy on actual eight-panel contexts; no full-length synthetic averaging."""

from kvt_vllm import inkling_compact_timing as base
from kvt_vllm import inkling_routed_timing as routed
from kvt_vllm import inkling_selective_timing as selective
from kvt_vllm.inkling_transfer import digest, file_digest

SCOPE = selective.SCOPE + "-original-panel"
POLICY = {**selective.POLICY, "short_native_threshold": 1024, "panel": "first frozen original question per task"}


def implementation_sha():
    return digest([selective.implementation_sha(), routed.implementation_sha(), file_digest(__file__)])


class Service(selective.Service):
    scope = SCOPE

    def implementation_digest(self):
        return implementation_sha()


def measure_one(job, arm, mini, small, mapper, tokenizer, directory, **kwargs):
    # Generic panel wrapper supplies the existing wide routing callback; this
    # bounded policy intentionally uses no attention selection or wide route.
    actual_arm = "native-small" if arm == "native-small" else "selective-transfer"
    result = selective.measure_one(job, actual_arm, mini, small, mapper, tokenizer, directory)
    result.update(
        scope=SCOPE,
        route="native_control" if actual_arm == "native-small" else "transfer",
        donor_prefill_performed=actual_arm != "native-small",
    )
    return result


def measure(args):
    # Selective mapper preserves its actual bounded donor token provenance.
    return routed.measure(
        args,
        measure_one_fn=measure_one,
        scope=SCOPE,
        implementation=implementation_sha,
        policy=POLICY,
        mapper_class=selective.ResidentSelective,
    )


if __name__ == "__main__":
    base.main(service_class=Service, measure_fn=measure, description=__doc__)
