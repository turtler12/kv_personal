"""HellaSwag: pick the most plausible ending (of 4) for a context. Chance 0.25."""

from __future__ import annotations

from .spec import mc_benchmark, register

register(mc_benchmark(
    "hellaswag",
    dataset_id="Rowan/hellaswag",
    revision="218ec52e09a7e7462a5400043bb9a69a41d06b76",
    question_key="ctx",
    id_key="ind",
    choices=lambda m: [" " + str(e) for e in m["endings"]],
    label="label",
    metadata_keys=("endings", "label"),
    num_choices=4,
))
