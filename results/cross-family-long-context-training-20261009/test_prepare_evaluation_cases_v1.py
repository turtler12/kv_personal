#!/usr/bin/env python3
"""CPU-only selection tests for frozen long-context evaluation cases."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import prepare_evaluation_cases_v1 as materializer
import run_evaluation_v1 as evaluation


def case(base_index: int, budget: int, context_name: str) -> dict[str, object]:
    base_id = f"development-base-{base_index:04d}"
    target_prefix_tokens = budget - 20
    selected = {
        "record_name": "cedar", "suffix": "\nWhat color is the cedar box?\nAnswer: ",
        "empty": "Question: cedar?\nAnswer: ", "answer": "red", "wrong_answer": "blue",
        "suffix_tokens": 7, "target_total_tokens": target_prefix_tokens + 7 + 8,
    }
    questions = [selected] + [
        {"record_name": f"record-{number}", "suffix": f"\nWhat color is record-{number}?\nAnswer: ",
         "empty": f"Question: record-{number}?\nAnswer: ", "answer": "green", "wrong_answer": "yellow"}
        for number in range(1, 8)
    ]
    for question in questions[1:]:
        question.update(suffix_tokens=10, target_total_tokens=target_prefix_tokens + 10 + 8)
    return {
        "id": f"{base_id}-t{budget}-{context_name}", "base_id": base_id, "base_index": base_index,
        "context_name": context_name, "total_token_budget": budget,
        "prefix": f"private prefix {base_index} {budget} {context_name}",
        "wrong_prefix": f"private wrong prefix {base_index} {budget} {context_name}",
        "suffix": selected["suffix"], "empty": selected["empty"], "answer": selected["answer"],
        "wrong_answer": selected["wrong_answer"], "questions": questions,
        "original_identity": f"{base_index + 1:064x}", "wrong_identity": f"{base_index + 1001:064x}",
        "target_prefix_tokens": target_prefix_tokens, "max_question_suffix_tokens": 10,
        "max_new_tokens": 8, "unused_budget_tokens": 2,
    }


def rows(count: int) -> list[dict[str, object]]:
    return [case(index, budget, context) for index in range(count) for budget in materializer.BUDGETS
            for context in materializer.CONTEXTS]


class EvaluationCaseMaterializationTests(unittest.TestCase):
    def test_original_generator_question_and_controls_are_selected_across_budgets(self) -> None:
        selected = materializer.materialize_split(rows(2), split="smoke")
        self.assertEqual(set(selected), set(materializer.BUDGETS))
        for budget, values in selected.items():
            self.assertEqual([item["base_index"] for item in values], [0, 1])
            self.assertEqual([item["id"] for item in values], [
                f"development-base-0000-t{budget}-original",
                f"development-base-0001-t{budget}-original",
            ])
            self.assertEqual(values[0]["budget"], budget)
            self.assertEqual(values[0]["suffix"], "\nWhat color is the cedar box?\nAnswer: ")
            self.assertEqual((values[0]["answer"], values[0]["wrong_answer"]), ("red", "blue"))
            self.assertIn("wrong_prefix", values[0])
        lock = evaluation.held_out_lock_payload(split="smoke", cases_by_budget=selected)
        evaluation.verify_locked_case(
            lock, split="smoke", budget=65536, base_index=1, case=selected[65536][1]
        )
        self.assertNotEqual(selected[8192][0]["id"], selected[65536][0]["id"])
        self.assertEqual(selected[8192][0]["base_id"], selected[65536][0]["base_id"])
        self.assertLess(selected[8192][0]["selected_target_total_tokens"], 8192)

    def test_development_requires_64_shared_bases_and_all_contexts(self) -> None:
        selected = materializer.materialize_split(rows(64), split="development")
        self.assertEqual(len(selected[8192]), 64)
        missing = rows(2)
        missing.pop()
        with self.assertRaisesRegex(ValueError, "four frozen contexts"):
            materializer.materialize_split(missing, split="smoke")

    def test_materialized_budget_case_flows_through_runner_row_contract(self) -> None:
        selected = materializer.materialize_split(rows(2), split="smoke")
        lock = evaluation.held_out_lock_payload(split="smoke", cases_by_budget=selected)
        item = evaluation.matrix("smoke")[0]
        selected_case = selected[item["budget"]][item["base_index"]]
        provenance = {field: "b" * 64 for field in evaluation.PREREQUISITE_HASHES}
        provenance.update(
            evaluation_policy_sha256=evaluation.sha(evaluation.POLICY_PATH),
            evaluation_adapter_sha256=evaluation.sha(evaluation.ADAPTER_PATH),
            parent_checkpoint_sha256=evaluation.PARENT_SHA256,
            case_lock_sha256=evaluation.hash_json(lock),
        )
        adapter_output = {
            "schema_version": evaluation.ADAPTER_SCHEMA,
            "case": selected_case["id"],
            "arm": item["arm"],
            "generated_ids": [7],
            "generated_ids_with_terminal": [7, 2],
            "terminal_token_id": 2,
            "eos_token_ids": [2],
            "terminated": True,
            "finite_logits": True,
            "answer": "red",
            "correct": True,
            "counterfactual_correct": False,
            "receiver_placement_sha256": "a" * 64,
        }
        produced = evaluation.make_row(
            split="smoke", schedule_item=item, case=selected_case, output=adapter_output,
            provenance=provenance, held_out_lock=lock,
        )
        self.assertEqual(produced["case_id_sha256"], selected_case["prepared_case_id_sha256"])
        self.assertEqual(produced["selected_question_sha256"], selected_case["selected_question_sha256"])

    def test_ambiguous_generator_question_is_rejected(self) -> None:
        values = rows(2)
        original = next(value for value in values if value["context_name"] == "original")
        original["questions"] = [dict(original["questions"][0])] * 8  # type: ignore[index]
        with self.assertRaisesRegex(ValueError, "generator-selected"):
            materializer.materialize_split(values, split="smoke")

    def test_budget_specific_case_identity_cannot_be_reused(self) -> None:
        values = rows(2)
        left = next(value for value in values if value["context_name"] == "original"
                    and value["total_token_budget"] == 8192 and value["base_index"] == 0)
        right = next(value for value in values if value["context_name"] == "original"
                     and value["total_token_budget"] == 16384 and value["base_index"] == 0)
        right["id"] = left["id"]
        with self.assertRaisesRegex(ValueError, "identities repeat"):
            materializer.materialize_split(values, split="smoke")

    def test_private_output_and_hash_only_projection_are_write_once(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            original_rows = rows(2)
            input_path = root / "prepared.jsonl"
            input_path.write_text("\n".join(json.dumps(row) for row in original_rows) + "\n")
            output = (root / "output").resolve()
            done = materializer.materialize_to_output(
                output=output, split="smoke", rows=original_rows, input_sha256=materializer.sha(input_path)
            )
            projection = (output / "projection.json").read_text()
            self.assertNotIn("private prefix", projection)
            self.assertNotIn('"suffix"', projection)
            self.assertIn('"selected_question_sha256"', projection)
            self.assertTrue((output / "private" / "smoke-evaluation-cases.jsonl").is_file())
            self.assertEqual(done["status"], "materialized")
            self.assertEqual((output / "DONE.json").stat().st_mode & 0o777, 0o400)
            with self.assertRaises(FileExistsError):
                materializer.materialize_to_output(
                    output=output, split="smoke", rows=original_rows, input_sha256=materializer.sha(input_path)
                )

    def test_cli_runner_refuses_private_input_without_reviewed_admission(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with self.assertRaisesRegex(RuntimeError, "reviewed v4 preparation"):
                materializer.run(output=(root / "output").resolve(), split="smoke", prepared_cases=root / "missing.jsonl")


if __name__ == "__main__":
    unittest.main()
