"""Native references for the separately frozen six disjoint natural documents."""

from pathlib import Path

from kvt_vllm import inkling_natural_quality_runtime as natural
from kvt_vllm.inkling_transfer import digest, file_digest

PLAN = "d9044672bae53b3fa8793c459e695d5b1b78a444231d73d468c60a595f4ce1bb"
ROUTES = "4bfff82060372dd0d3681de2e276df2cc93a50ecba2ecdf72fbc713f40c65236"
SCOPE = "prospective-natural8192-six-native-v1"


def validate(bundle, length):
    return natural.validate_bundle(bundle, length, expected_plan=PLAN, expected_routes=ROUTES)


def implementation():
    return digest([natural.implementation(), file_digest(Path(__file__)), PLAN, ROUTES])


class Service(natural.Service):
    scope = SCOPE

    def implementation_digest(self):
        return implementation()


def measure(args):
    return natural.common.measure(args, bundle_validator=validate, scope=SCOPE, identity=implementation)


if __name__ == "__main__":
    natural.common.base.main(service_class=Service, measure_fn=measure, description=__doc__)
