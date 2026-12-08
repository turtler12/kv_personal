"""Natural long-document diagnostic using the unchanged routed bounded service."""

from pathlib import Path

from kvt_vllm import inkling_long_quality_runtime as common
from kvt_vllm.inkling_transfer import digest, file_digest
from kvt_vllm.inkling_worker import _require
from scripts.inkling_longbench_natural import REVISION, SOURCE_SHA, WINDOWS

SCOPE = "natural-longbench6-lexical-and-forced-diagnostic-v1"
PLAN = "cee328332bc32351b3d693fd2bf0a0aa4e2417e0f9781755fab6e70e6906c03f"
ROUTES = "4b9ccb2de9bb9602ecec497bf724103e0fcc76454afcca9317548a5d0e9e3501"


def implementation():
    return digest([common.implementation(), file_digest(Path(__file__))])


def validate_bundle(bundle, length, *, expected_plan=PLAN, expected_routes=ROUTES):
    _require(set(bundle) == {"plan", "routes", "index", "predeclaration"}, "natural runtime must exclude gold")
    plan, frozen, index = (bundle[k] for k in ("plan", "routes", "index"))
    common.check_plan(plan)
    _require(
        plan["plan_sha256"] == index["plan_sha256"] == frozen["original_plan_sha256"] == expected_plan,
        "foreign natural plan",
    )
    _require(
        index["source_sha256"] == SOURCE_SHA and index["source_revision"] == REVISION, "wrong canonical natural source"
    )
    _require(
        plan["specification_sha256"] == digest(bundle["predeclaration"]) == index["predeclaration_sha256"],
        "natural predeclaration changed",
    )
    _require(
        digest({k: v for k, v in frozen.items() if k != "route_freeze_sha256"})
        == frozen["route_freeze_sha256"]
        == expected_routes,
        "natural route freeze differs",
    )
    _require(
        frozen["routing_policy"] == common.lexical.POLICY and frozen["checkpoint_sha256"] == common.CHECKPOINT,
        "wrong same-policy mapper",
    )
    _require(
        length in WINDOWS and len(plan["items"]) == 6 and len({j["original_doc_sha256"] for j in plan["items"]}) == 6,
        "natural documents overlap or wrong count",
    )
    for j in plan["items"]:
        ids = j["boundary"]["input_ids"]
        window = j["declared_window"]
        _require(
            window in WINDOWS
            and 0.75 * window <= len(ids) <= window - 128
            and j["generation"] == dict(temperature=0, seed=42, max_tokens=128),
            "changed natural length/budget",
        )
        _require(
            digest(ids) == j["boundary"]["input_ids_sha256"] == frozen["routes"][j["uid"]]["original_input_ids_sha256"],
            "changed original natural IDs",
        )
        _require(frozen["routes"][j["uid"]]["route"] == "native", "predeclared zero transfer coverage changed")
    jobs = [j for j in plan["items"] if j["declared_window"] == length]
    _require(len(jobs) == 2, "need both blind questions at selected length")
    return jobs, frozen


class Service(common.Service):
    scope = SCOPE

    def implementation_digest(self):
        return implementation()


def measure(args):
    return common.measure(args, bundle_validator=validate_bundle, scope=SCOPE, identity=implementation)


if __name__ == "__main__":
    common.base.main(service_class=Service, measure_fn=measure, description=__doc__)
