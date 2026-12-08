"""Frozen22 linked transfers/native42: actual matched native and service clocks."""

import json
from functools import partial
from pathlib import Path

from kvt_vllm import inkling_lexical_panel_timing as panel
from kvt_vllm import inkling_lexical_parallel_timing as packed
from kvt_vllm import inkling_selective_timing as selective
from kvt_vllm.inkling_linked_evidence import POLICY, select
from kvt_vllm.inkling_transfer import digest, file_digest

SCOPE = "linked-passage-fixed22-dev64-packed-cold-v1"
SELECTOR = "6cfc8e81fbab18a2df20b919f6f7add5eb0b208a675fb5b81dc552b0048711fe"


def implementation():
    return digest(
        [
            packed.implementation(),
            file_digest(Path(__file__)),
            file_digest(Path(__file__).with_name("inkling_linked_evidence.py")),
            POLICY,
        ]
    )


class Service(packed.Service):
    scope = SCOPE

    def implementation_digest(self):
        return implementation()


def measure(args):
    bundle = json.loads(args.inputs.read_text())
    if (
        bundle["linked_selector_sha256"] != SELECTOR
        or file_digest(Path(__file__).with_name("inkling_linked_evidence.py")) != SELECTOR
    ):
        raise ValueError("linked selector changed")
    if bundle["linked_policy"] != POLICY or len(bundle["linked_freeze"]) != 22:
        raise ValueError("wrong linked policy/coverage")
    return panel.measure(
        args,
        measurement=partial(selective.measure_one, parallel_head=True),
        scope=SCOPE,
        identity=implementation,
        prepare_job=select,
        donor_policy=POLICY,
        expected_selections=bundle["linked_freeze"],
        canonical_plan_sha="2837f7b788336c5244f3113b097747cf2c71b2e71f6d9478e879561689875d93",
    )


if __name__ == "__main__":
    panel.base.main(service_class=Service, measure_fn=measure, description=__doc__)
