#!/usr/bin/env python3
"""CPU-only tests for the fail-closed evaluation orchestration scaffold."""
from __future__ import annotations

import hashlib
from pathlib import Path
import tempfile
import unittest

import torch

import run_evaluation_v1 as runner


def output(arm: str, case_id: str, *, terminal: int | None = 1) -> dict[str, object]:
    generated = [17]
    return {
        "schema_version": runner.ADAPTER_SCHEMA,
        "case": case_id,
        "arm": arm,
        "generated_ids": generated,
        "generated_ids_with_terminal": generated + ([terminal] if terminal is not None else []),
        "terminal_token_id": terminal,
        "eos_token_ids": [1, 2],
        "terminated": terminal is not None,
        "finite_logits": True,
        "answer": "red",
        "correct": True,
        "counterfactual_correct": False,
        "receiver_placement_sha256": "a" * 64,
    }


def provenance(*, case_lock_sha256: str = "b" * 64) -> dict[str, str]:
    values = {name: "b" * 64 for name in runner.PREREQUISITE_HASHES}
    values["evaluation_policy_sha256"] = runner.sha(runner.POLICY_PATH)
    values["evaluation_adapter_sha256"] = runner.sha(runner.ADAPTER_PATH)
    values["parent_checkpoint_sha256"] = runner.PARENT_SHA256
    values["case_lock_sha256"] = case_lock_sha256
    return values


def checkpoints() -> dict[str, dict[str, object]]:
    records: dict[str, dict[str, object]] = {
        "untouched-parent": {
            "kind": "untouched-parent",
            "parent_checkpoint": "/checkpoints/parent.pt",
            "parent_checkpoint_sha256": runner.PARENT_SHA256,
        }
    }
    for budget in runner.BUDGETS:
        records[f"train-{budget}"] = {
            "kind": "residual-overlay",
            "checkpoint": f"/checkpoints/{budget}.pt",
            "checkpoint_sha256": "b" * 64,
            "parent_checkpoint_sha256": runner.PARENT_SHA256,
            "training_proof_sha256": "c" * 64,
            "budget": budget,
            "update": 64,
        }
    return records


def held_out_cases(count: int) -> dict[int, list[dict[str, object]]]:
    result = {}
    for budget in runner.BUDGETS:
        values = []
        for index in range(count):
            case_id = f"private-base-{index}-t{budget}"
            values.append({
                "id": case_id,
                "base_id": f"private-base-{index}",
                "base_index": index,
                "budget": budget,
                "prepared_case_id_sha256": hashlib.sha256(case_id.encode()).hexdigest(),
                "prepared_case_sha256": f"{budget + index:064x}",
                "selected_question_sha256": f"{budget + 100 + index:064x}",
            })
        result[budget] = values
    return result


class EvaluationRunnerTests(unittest.TestCase):
    def test_frozen_matrix_has_28800_rows_per_held_out_split(self) -> None:
        policy = runner.load_policy()
        self.assertEqual(policy["raw_rows_per_split"], 28800)
        self.assertEqual(len(runner.row_schedule(0)), 15)
        self.assertEqual(len(runner.matrix("development")), 28800)
        self.assertEqual(len(runner.matrix("final")), 28800)
        self.assertEqual(len(runner.matrix("smoke")), 900)
        paired0 = runner.row_schedule(0)[:9]
        paired1 = runner.row_schedule(1)[:9]
        self.assertEqual(paired0, (
            ("native", 0, 0), ("dense", 0, 1), ("sparse", 0, 2),
            ("dense", 1, 0), ("sparse", 1, 1), ("native", 1, 2),
            ("sparse", 2, 0), ("native", 2, 1), ("dense", 2, 2),
        ))
        self.assertEqual(paired1[0], ("dense", 0, 0))

    def test_row_preserves_adapter_tokens_and_terminal_eos_without_private_case_id(self) -> None:
        item = runner.matrix("smoke")[0]
        cases = held_out_cases(2)
        case = cases[item["budget"]][item["base_index"]]
        held_out_lock = runner.held_out_lock_payload(split="smoke", cases_by_budget=cases)
        row = runner.make_row(
            split="smoke",
            schedule_item=item,
            case=case,
            output=output(item["arm"], case["id"]),
            provenance=provenance(case_lock_sha256=runner.hash_json(held_out_lock)),
            held_out_lock=held_out_lock,
        )
        self.assertEqual(row["adapter_output"]["generated_ids_with_terminal"], [17, 1])
        self.assertEqual(row["prepared_case_sha256"], case["prepared_case_sha256"])
        self.assertEqual(row["order_index"], 0)
        self.assertNotIn("case", row["adapter_output"])
        wrong_output_case = output(item["arm"], "wrong-budget-case")
        with self.assertRaisesRegex(ValueError, "output case"):
            runner.make_row(
                split="smoke", schedule_item=item, case=case, output=wrong_output_case,
                provenance=provenance(case_lock_sha256=runner.hash_json(held_out_lock)),
                held_out_lock=held_out_lock,
            )
        broken = output(item["arm"], case["id"])
        broken["terminal_token_id"] = 9
        with self.assertRaisesRegex(ValueError, "terminal EOS"):
            runner.make_row(
                split="smoke",
                schedule_item=item,
                case=case,
                output=broken,
                provenance=provenance(case_lock_sha256=runner.hash_json(held_out_lock)),
                held_out_lock=held_out_lock,
            )
        wrong_case = dict(case)
        wrong_case["id"] = "other-case"
        wrong_case["prepared_case_id_sha256"] = hashlib.sha256(b"other-case").hexdigest()
        with self.assertRaisesRegex(ValueError, "held-out lock"):
            runner.make_row(
                split="smoke",
                schedule_item=item,
                case=wrong_case,
                output=output(item["arm"], "other-case"),
                provenance=provenance(case_lock_sha256=runner.hash_json(held_out_lock)),
                held_out_lock=held_out_lock,
            )
        bad_schedule = dict(item)
        bad_schedule["paired_repeat"] = None
        with self.assertRaisesRegex(ValueError, "arm/repeat/order"):
            runner.make_row(
                split="smoke", schedule_item=bad_schedule, case=case,
                output=output(item["arm"], case["id"]),
                provenance=provenance(case_lock_sha256=runner.hash_json(held_out_lock)),
                held_out_lock=held_out_lock,
            )

    def test_hash_only_held_out_lock_and_raw_jsonl_are_write_once(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            cases = held_out_cases(2)
            lock = root / "smoke-lock.json"
            payload = runner.lock_held_out_cases(lock, split="smoke", cases_by_budget=cases)
            self.assertEqual(payload["base_count"], 2)
            self.assertNotIn("private-base-0", lock.read_text())
            with self.assertRaises(FileExistsError):
                runner.lock_held_out_cases(lock, split="smoke", cases_by_budget=cases)
            path = root / "raw.jsonl"
            digest = runner.write_raw_rows(path, [{"row": 1}])
            self.assertEqual(digest, runner.sha(path))
            self.assertEqual(path.stat().st_mode & 0o777, 0o400)
            with self.assertRaises(FileExistsError):
                runner.write_raw_rows(path, [{"row": 2}])
            output_dir = (root / "new-output").resolve()
            with self.assertRaises(runner.MissingAdmissionGate):
                runner.run(mode="development", output=output_dir)
            self.assertFalse(output_dir.exists())

    def test_checkpoint_inventory_and_residual_only_overlay(self) -> None:
        records = checkpoints()
        runner.verify_checkpoint_configuration(records)
        records["train-65536"]["budget"] = 49152
        with self.assertRaisesRegex(ValueError, "binding"):
            runner.verify_checkpoint_configuration(records)
        with tempfile.TemporaryDirectory() as temporary:
            checkpoint = Path(temporary) / "residual.pt"
            torch.save(
                {
                    "schema_version": runner.TRAINING_SCHEMA,
                    "parent_sha256": runner.PARENT_SHA256,
                    "update": 64,
                    "budget": 8192,
                    "state_dict": {"down": torch.ones(2, 3), "up": torch.ones(3, 2)},
                },
                checkpoint,
            )
            payload = runner.load_residual_overlay(
                checkpoint, expected_sha256=runner.sha(checkpoint), budget=8192
            )
            self.assertEqual(set(payload["state_dict"]), {"down", "up"})
            torch.save({**payload, "state_dict": {"down": torch.ones(2, 3)}}, checkpoint)
            with self.assertRaisesRegex(ValueError, "residual-only"):
                runner.load_residual_overlay(
                    checkpoint, expected_sha256=runner.sha(checkpoint), budget=8192
                )

    def test_provenance_must_pin_adapter_policy_and_parent(self) -> None:
        runner.verify_provenance(provenance())
        broken = provenance()
        broken.pop("capacity_proof_sha256")
        with self.assertRaisesRegex(ValueError, "fields"):
            runner.verify_provenance(broken)


if __name__ == "__main__":
    unittest.main()
