"""Contract checks for the frozen RULER recall pilot protocol."""

from __future__ import annotations

import json
from pathlib import Path


PROTOCOL = Path("configs/kv-transfer/ruler-recall-pilot-protocol.json")
EXPECTED_RULER_REVISION = "c3f5e3b4f87f97e048793bb510a3a6b19a46bf3a"
EXPECTED_TASKS = {
    "niah_single_2": 1,
    "niah_multikey_1": 1,
    "niah_multivalue": 4,
    "niah_multiquery": 4,
}


def load_protocol() -> dict[str, object]:
    return json.loads(PROTOCOL.read_text(encoding="utf-8"))


def test_ruler_recall_protocol_is_pinned_and_created_before_measurement() -> None:
    protocol = load_protocol()
    upstream = protocol["upstream"]

    assert protocol["schema_version"] == "kv-transfer-ruler-recall-protocol/v1"
    assert protocol["created_before_measurement"] is True
    assert isinstance(upstream, dict)
    assert upstream["revision"] == EXPECTED_RULER_REVISION
    assert upstream["license"] == "Apache-2.0"
    assert upstream["official_default_samples_per_task"] == 500


def test_ruler_recall_pilot_counts_are_internally_consistent() -> None:
    protocol = load_protocol()
    pilot = protocol["pilot"]

    assert isinstance(pilot, dict)
    tasks = pilot["tasks"]
    lengths = pilot["context_lengths_tokens"]
    samples_per_cell = pilot["samples_per_task_length_cell"]
    assert isinstance(tasks, list)
    assert isinstance(lengths, list)
    assert isinstance(samples_per_cell, int)

    task_atoms = {
        str(task["name"]): int(task["expected_answer_atoms"])
        for task in tasks
        if isinstance(task, dict)
    }
    assert task_atoms == EXPECTED_TASKS
    assert lengths == [4096, 8192, 16384]
    assert pilot["task_length_cells"] == len(tasks) * len(lengths)
    assert pilot["total_examples_per_variant"] == (
        len(tasks) * len(lengths) * samples_per_cell
    )
    assert pilot["random_seed"] == 42
    assert (
        pilot["sample_index_end_inclusive"] - pilot["sample_index_start"] + 1
        == samples_per_cell
    )


def test_ruler_recall_protocol_requires_precision_controls_and_same_item_kl() -> None:
    protocol = load_protocol()
    variants = protocol["variants"]
    scoring = protocol["scoring"]
    fidelity = protocol["fidelity_link"]
    gates = protocol["validity_gates"]

    assert isinstance(variants, dict)
    assert set(variants["required"]) == {
        "target_native",
        "direct",
        "mapped",
        "no_context",
        "shuffled_cache",
    }
    assert isinstance(scoring, dict)
    assert {
        "exact_set_match",
        "answer_atom_precision",
        "answer_atom_recall",
        "answer_atom_f1",
        "hallucinated_atom_count",
        "missing_atom_count",
    } <= set(scoring["per_example_metrics"])
    assert isinstance(fidelity, dict)
    assert "oracle-forced KL32(target_native || candidate)" in fidelity["same_item_metrics"]
    assert isinstance(gates, dict)
    assert gates["zero_missing_rows"] is True
    assert gates["zero_token_hash_mismatches"] is True
    assert gates["do_not_promote_on_aggregate_only"] is True
