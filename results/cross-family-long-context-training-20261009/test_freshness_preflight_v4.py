#!/usr/bin/env python3
"""CPU-only schema tests for hash-only v4 freshness preparation."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import freshness_preflight_candidates as candidates
import freshness_preflight_original_host as original_host
import prepare_campaign as campaign
import prepare_campaign_v4 as v4


def digest(index: int) -> str:
    return f"{index:064x}"


def rows() -> list[dict[str, object]]:
    value, result = 1, []
    for split, (_, _, count) in candidates.SPLITS.items():
        for candidate_index in range(count):
            result.append({"split": split, "candidate_index": candidate_index,
                           "base_id_sha256": digest(value), "original_identity_sha256": digest(value + 1),
                           "wrong_identity_sha256": digest(value + 2)})
            value += 3
    return result


class FreshnessPreflightTests(unittest.TestCase):
    def test_selection_filters_old_hashes_without_exporting_them(self) -> None:
        candidate_rows = rows()
        old = {str(candidate_rows[index][key]) for index in (0, 1, 16, 17, 528, 529, 1040, 1041)
               for key in ("original_identity_sha256", "wrong_identity_sha256")}
        selected, counts = original_host.select(candidate_rows, old)
        self.assertEqual(len(selected), 194)
        self.assertEqual({split: item["historical_rejected"] for split, item in counts.items()},
                         {"smoke": 2, "train": 2, "development": 2, "final": 2})
        self.assertNotIn("old", repr({"selected": selected, "counts": counts}))
        selected_ids = {row[key] for row in selected for key in ("original_identity_sha256", "wrong_identity_sha256")}
        self.assertFalse(selected_ids & old)

    def test_candidate_projection_has_only_hash_identity_rows(self) -> None:
        candidate_rows = rows()
        document = candidates.projection(candidate_rows, payload_sha256="a" * 64, source_sha256={"x.py": "b" * 64})
        validated = candidates.validate_projection(document)
        self.assertEqual(validated, candidate_rows)
        self.assertEqual(set(validated[0]), {"split", "candidate_index", "base_id_sha256", "original_identity_sha256", "wrong_identity_sha256"})

    def test_selection_reproduction_and_scoped_v3_injection(self) -> None:
        candidate_rows = rows()
        selected, _ = original_host.select(candidate_rows, set())
        selection = {"schema_version": v4.SELECTION_SCHEMA, "status": "selected", "selected": selected,
                     "selection_sha256": v4.hash_json(selected)}
        reproduced = {}
        for row in candidate_rows:
            key = (row["split"], row["candidate_index"])
            reproduced[key] = {"candidate_id": f"{row['split']}-candidate-{row['candidate_index']}",
                               "split": row["split"], "candidate_index": row["candidate_index"],
                               "original_identity": row["original_identity_sha256"], "wrong_identity": row["wrong_identity_sha256"],
                               "prefix": "unused", "wrong_prefix": "unused", "suffix": "unused", "empty": "unused",
                               "answer": "red", "wrong_answer": "blue"}
            row["base_id_sha256"] = hashlib.sha256(reproduced[key]["candidate_id"].encode()).hexdigest()
        # Selection is intentionally bound to the candidate-id hashes after the local payload is reconstructed.
        selected, _ = original_host.select(candidate_rows, set())
        selection["selected"], selection["selection_sha256"] = selected, v4.hash_json(selected)
        fixed = v4.chosen_bases(selection, reproduced)
        self.assertEqual(len(v4.expected_identity_rows(fixed)), 194)
        previous = campaign.fixed_bases
        with v4.injected_fixed_bases(fixed):
            self.assertEqual(campaign.fixed_bases(None, None, None), fixed)
        self.assertIs(campaign.fixed_bases, previous)

    def test_v4_source_manifest_pins_exact_new_inventory(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            bundle = Path(temporary) / "flat-bundle"
            bundle.mkdir()
            original_here = v4.HERE
            try:
                for name in v4.SOURCE_FILES:
                    source = (original_here / name if name != "cross_family_prefill.py"
                              else original_here.parents[1] / "research/router/research/real_kv_transfer" / name)
                    (bundle / name).write_bytes(source.read_bytes())
                v4.HERE = bundle
                files = {name: v4.sha(v4.source_path(name)) for name in v4.SOURCE_FILES}
                manifest = bundle / "source-manifest.json"
                manifest.write_text(json.dumps({"version": v4.SOURCE_VERSION, "files": files}, sort_keys=True))
                self.assertEqual(v4.verify_v4_source_manifest(manifest, v4.sha(manifest)), files)
            finally:
                v4.HERE = original_here

    def test_selection_done_reserved_and_reviewed_source_are_bound(self) -> None:
        selected, _ = original_host.select(rows(), set())
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            selector = directory / "selector.py"
            selector.write_text("reviewed selector")
            selector_sha = v4.sha(selector)
            candidate_sha = "c" * 64
            reserved = directory / "RESERVED.json"
            reserved.write_text(json.dumps({"schema_version": v4.SELECTION_SCHEMA, "status": "reserved",
                "candidate_projection_sha256": candidate_sha, "selector_source_sha256": selector_sha}, sort_keys=True))
            selection = directory / "SELECTION.json"
            selection.write_text(json.dumps({"schema_version": v4.SELECTION_SCHEMA, "status": "selected", "selected": selected,
                "selection_sha256": v4.hash_json(selected), "candidate_projection_sha256": candidate_sha,
                "reservation_sha256": v4.sha(reserved), "selector_source_sha256": selector_sha,
                "fresh_bases": 194, "fresh_identities": 388, "historical_overlap": 0, "internal_split_overlap": 0,
                "old_registry_exported": False, "old_identity_values_exported": False}, sort_keys=True))
            done = directory / "DONE.json"
            done.write_text(json.dumps({"schema_version": v4.SELECTION_SCHEMA, "status": "selected",
                "selection_sha256": v4.sha(selection), "reservation_sha256": v4.sha(reserved),
                "candidate_projection_sha256": candidate_sha, "selector_source_sha256": selector_sha}, sort_keys=True))
            bound = v4.verify_selection_chain(selection_path=selection, done_path=done, done_sha256=v4.sha(done),
                reservation_path=reserved, selector_source=selector, selector_source_sha256=selector_sha,
                candidate_projection_sha256=candidate_sha)
        self.assertEqual(bound["selection_sha256"], v4.hash_json(selected))


if __name__ == "__main__":
    unittest.main()
