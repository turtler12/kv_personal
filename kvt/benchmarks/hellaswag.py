"""HellaSwag benchmark spec.

HellaSwag: pick the most plausible ending (of 4) for a context.
- dataset: Rowan/hellaswag @ 218ec52e..., split=validation
- prompt  = the `ctx` field
- choices = [" " + e for e in endings]  (4 choices)
- label   = 0..3
- chance floor = 0.25
- default examples = 500 (override with --examples)
Scoring: per-choice continuation NLL under the decode model; prediction = argmin NLL.
"""

from __future__ import annotations

from .spec import BenchmarkSpec

HELLASWAG_SPEC = BenchmarkSpec(
    name="hellaswag",
    dataset_id="Rowan/hellaswag",
    revision="218ec52e09a7e7462a5400043bb9a69a41d06b76",
    split="validation",
    text_key="ctx",
    id_key="ind",
    hf_name=None,
    metadata_keys=("endings", "label"),
    label_key="label",
    chance_floor=0.25,
    num_choices=4,
    default_examples=500,
    build_choices=lambda m: [" " + str(e) for e in m["endings"]],
    namespace="qwen3-kv-transfer-hellaswag-v1",
)
