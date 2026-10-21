"""kvt.migrate is retired (lead, 2026-10-21: the code starts afresh; reusable data is converted once by a standalone
script and the final clean round deletes kvt/migrate). The tests below read the pair-level legacy concepts that are
gone (legacy maps, legacy multi-provider backend sets, the legacy sail-research endpoint, pair-level eval selections
and arms, the fused eval ids before dataset x think), so they are skipped until kvt/migrate and these tests are
deleted."""

from __future__ import annotations

import pytest

RETIRED = {
    "test_migrate_answers.py::test_glm_contract_multi_provider",
    "test_migrate_controls.py::test_lora",
    "test_migrate_controls.py::test_lora_step0_and_mismatch",
    "test_migrate_controls.py::test_sft",
    "test_migrate_driver.py::test_apply_spot_and_read_back",
    "test_migrate_driver.py::test_stats_through_the_driver",
    "test_migrate_manifest.py::test_manifest_matches_configs",
    "test_migrate_maps.py::test_save_load_record_and_legacy_md",
    "test_migrate_results.py::test_openrouter_natives",
    "test_migrate_results.py::test_generated_rows_round_trip",      # old fused eval ids (quality_think, ...)
    "test_migrate_results.py::test_choice_rows_match_old_rowvals",
    "test_migrate_results.py::test_traces_retokenized",
    "test_migrate_results.py::test_bcb_style_scores",
    "test_migrate_results.py::test_letter_rescore",
}


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    for item in items:
        if f"{item.path.name}::{item.originalname}" in RETIRED:   # type: ignore[attr-defined]
            item.add_marker(pytest.mark.skip(reason="kvt.migrate is retired: pair-level legacy concepts removed"))
