"""PIQA: pick the more sensible of two solutions to a physical goal. 2 options, chance 0.5."""

from __future__ import annotations

from .spec import mc_benchmark, register

register(mc_benchmark(
    "piqa",
    dataset_id="nthngdy/piqa",
    revision="467437b6dc793b01c07946dd3e800b9bd3199993",
    question_key="goal",
    choices=lambda m: [" " + str(m["sol1"]), " " + str(m["sol2"])],
    label="label",
    metadata_keys=("sol1", "sol2", "label"),
    num_choices=2,
))
