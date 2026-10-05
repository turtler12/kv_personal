"""PIQA benchmark spec.

PIQA (Physical Interaction QA): pick the more sensible of two solutions to a goal.
- dataset: nthngdy/piqa @ 467437b6..., split=validation
- prompt  = the `goal` field
- choices = [" " + sol1, " " + sol2]  (2 choices)
- label   = 0 or 1
- chance floor = 0.50
- default examples = 500 (override with --examples)
Scoring: per-choice continuation NLL under the decode model; prediction = argmin NLL.
"""

from __future__ import annotations

from .spec import BenchmarkSpec

PIQA_SPEC = BenchmarkSpec(
    name="piqa",
    dataset_id="nthngdy/piqa",
    revision="467437b6dc793b01c07946dd3e800b9bd3199993",
    split="validation",
    text_key="goal",
    id_key=None,
    hf_name=None,
    metadata_keys=("sol1", "sol2", "label"),
    label_key="label",
    chance_floor=0.50,
    num_choices=2,
    default_examples=500,
    build_choices=lambda m: [" " + str(m["sol1"]), " " + str(m["sol2"])],
    namespace="qwen3-kv-transfer-piqa-v1",
)
