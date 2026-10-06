from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest


HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("early_layer_cpu_auditor", HERE / "audit_early_layer_paired_decode_v1.py")
assert spec and spec.loader
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


class Tokenizer:
    TOKENS = {"P|": [1, 2, 3], "W|": [1, 7, 3], "Q|": [4, 5], "red": [6], "blue": [8]}

    def __len__(self) -> int:
        return 12

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        assert add_special_tokens is False
        result = []
        while text:
            for word, ids in self.TOKENS.items():
                if text.startswith(word):
                    result.extend(ids)
                    text = text[len(word):]
                    break
            else:
                raise ValueError("unrecognized toy text")
        return result

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        assert skip_special_tokens is True
        return " ".join("red" if token == 6 else "blue" for token in ids)


def cases_and_anchors() -> tuple[list[dict[str, Any]], dict[str, Any], dict[Any, Any]]:
    raw = [{"id": f"case-{bucket}-{index}", "bucket": bucket, "prefix": "P|", "wrong_prefix": "W|",
            "suffix": "Q|", "answer": "red", "wrong_answer": "blue" if index < 16 else "red"}
           for bucket in audit.LENGTHS for index in range(64)]
    cases = audit.prepare_cases(raw, Tokenizer())
    anchors = {(case_id, context, arm): ([8 if context == "swapped" and case["changed"] else 6], True)
               for case_id, case in cases.items() for context in audit.CONTEXTS for arm in ("native", "mapped")}
    return raw, cases, anchors


def row_for(case_id: str, case: dict[str, Any], context: str, arm: str) -> dict[str, Any]:
    token = 8 if context in ("swapped", audit.SWAP_CONTEXT) and case["changed"] else 6
    answer = "blue" if token == 8 else "red"
    original, swapped = answer == case["answer"], answer == case["wrong_answer"]
    active_swapped = context == "swapped"
    return {
        "schema_version": audit.ROW_SCHEMA, "case": case_id, "bucket": case["bucket"],
        "context": context, "arm": arm, "checkpoint_sha256": audit.CHECKPOINT_SHA256,
        "generated_ids": [token], "answer": answer, "terminated": True, "terminal_eos_id": 9,
        "first_token_id": token, "gold": case["answer"], "counterfactual_gold": case["wrong_answer"],
        "counterfactual_answer_changed": case["changed"], "original_correct": original,
        "swapped_correct": swapped, "correct": swapped if active_swapped else original,
        "original_first_token_nll": 0.3, "swapped_first_token_nll": 1.5,
        "expected_first_token_nll": 1.5 if active_swapped else 0.3,
        "first_logits_sha256": "a" * 64, "finite_logits": True,
        "native_layers": 80 if arm == "native" else 0 if arm == "mapped" else 20,
        "source_features_zeroed": arm == "early20_source_zero", "upper_target_cache_zeroed": arm == "early20_only",
        "partial_native_prefill": False, "reference_kind": arm if arm in ("native", "mapped") else None,
        "reference_parity": True if arm in ("native", "mapped") else None,
        "cache_geometry": {"layers": 80, "tokens": 3, "key_shape": [1, 8, 3, 128],
                           "value_shape": [1, 8, 3, 128], "dtype": "torch.bfloat16", "layer_devices": audit.LAYER_DEVICES},
        "prefix_cache_tokens": 3, "suffix_tokens": 2, "first_result_cache_tokens": 5,
        "final_cache_tokens": 6, "target_forward_lengths": [2, 1],
    }


def product() -> tuple[list[dict[str, Any]], dict[str, Any], dict[Any, Any]]:
    _, cases, anchors = cases_and_anchors()
    rows = []
    for case_id, case in cases.items():
        rows.extend(row_for(case_id, case, context, arm) for context in audit.CONTEXTS for arm in audit.ARMS)
        rows.append(row_for(case_id, case, audit.SWAP_CONTEXT, audit.SWAP_ARM))
    return rows, cases, anchors


def test_complete_2816_decode_product_emits_only_counts_hashes_and_flags() -> None:
    rows, cases, anchors = product()
    proof = audit.audit_rows(rows, cases, Tokenizer(), {9}, anchors)
    assert proof["rows_checked"] == 2816 and proof["unique_cases"] == 256
    assert proof["reference_anchors"] == 1024 and proof["source_only_swap_checked"] == 256
    assert proof["source_only_swap_changed"] == 64 and proof["source_only_swap_unchanged"] == 192
    assert proof["control_metadata_verified"] and proof["terminal_eos_verified"]
    fields = ("case", "context", "arm", "generated_ids", "answer", "terminated", "terminal_eos_id",
              "original_correct", "swapped_correct", "correct")
    assert proof["decoded_sequence_sha256"] == audit.hash_json([[row[field] for field in fields] for row in rows])
    assert not any(key in proof for key in ("cases", "rows", "generated_ids", "answer", "prefix", "suffix"))
    assert "case-1024-0" not in json.dumps(proof)


@pytest.mark.parametrize("field,value", [
    ("answer", "blue"), ("terminal_eos_id", 10), ("terminated", 1),
    ("generated_ids", [True]), ("generated_ids", [-1]), ("generated_ids", [12]),
    ("generated_ids", [9]), ("first_token_id", 8), ("original_correct", False),
    ("correct", 1), ("counterfactual_gold", "red"), ("native_layers", 19),
    ("source_features_zeroed", True), ("upper_target_cache_zeroed", True),
    ("partial_native_prefill", True), ("cache_geometry", {}), ("suffix_tokens", 3),
    ("prefix_cache_tokens", 4), ("first_result_cache_tokens", 6), ("final_cache_tokens", 5),
    ("target_forward_lengths", [2]), ("first_logits_sha256", "bad"),
    ("original_first_token_nll", float("inf")), ("expected_first_token_nll", 4.0),
    ("reference_parity", False), ("checkpoint_sha256", "0" * 64),
])
def test_individual_decode_control_geometry_and_label_mutations_refuse(field: str, value: Any) -> None:
    _, cases, anchors = cases_and_anchors()
    case_id = next(iter(cases))
    row = row_for(case_id, cases[case_id], "original", "native")
    row[field] = value
    assert audit.inspect_row(row, cases, Tokenizer(), {9}, anchors)


def test_mixed_source_swap_scores_original_and_swapped_answers_separately() -> None:
    _, cases, anchors = cases_and_anchors()
    case_id = next(iter(cases))
    row = row_for(case_id, cases[case_id], audit.SWAP_CONTEXT, audit.SWAP_ARM)
    assert row["correct"] is False and row["swapped_correct"] is True
    assert audit.inspect_row(row, cases, Tokenizer(), {9}, anchors) == []
    row["correct"] = row["swapped_correct"]
    assert "saved field differs: correct" in audit.inspect_row(row, cases, Tokenizer(), {9}, anchors)


def test_greedy_limit_and_immediate_eos_have_exact_trace_geometry() -> None:
    _, cases, anchors = cases_and_anchors()
    case_id = next(iter(cases))
    row = row_for(case_id, cases[case_id], "original", "early20")
    row.update(generated_ids=[], answer="", first_token_id=9, original_correct=False, swapped_correct=False,
               correct=False, target_forward_lengths=[2], final_cache_tokens=5)
    assert audit.inspect_row(row, cases, Tokenizer(), {9}, anchors) == []
    row.update(generated_ids=[6] * 8, answer=" ".join(["red"] * 8), first_token_id=6,
               terminated=False, terminal_eos_id=None, target_forward_lengths=[2] + [1] * 7, final_cache_tokens=12)
    assert audit.inspect_row(row, cases, Tokenizer(), {9}, anchors) == []
    row["terminated"], row["terminal_eos_id"] = True, 9
    assert audit.inspect_row(row, cases, Tokenizer(), {9}, anchors)


@pytest.mark.parametrize("mutation", ["missing", "duplicate", "source_swap_duplicate", "wrong_context", "wrong_case"])
def test_exact_product_detects_omissions_and_replacements(mutation: str) -> None:
    rows, cases, anchors = product()
    if mutation == "missing":
        rows.pop()
    elif mutation == "duplicate":
        rows[1] = copy.deepcopy(rows[0])
    elif mutation == "source_swap_duplicate":
        rows[21] = copy.deepcopy(rows[10])
    elif mutation == "wrong_context":
        rows[0]["context"] = audit.SWAP_CONTEXT
    else:
        rows[0]["case"] = "unknown"
    with pytest.raises(ValueError):
        audit.audit_rows(rows, cases, Tokenizer(), {9}, anchors)


def test_token_boundary_mutation_refuses_before_decoding() -> None:
    raw, _, _ = cases_and_anchors()

    class BrokenTokenizer(Tokenizer):
        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            if text == "Q|blue":
                return [4, 5, 10]
            return super().encode(text, add_special_tokens)

    with pytest.raises(ValueError, match="suffix/answer"):
        audit.prepare_cases(raw, BrokenTokenizer())


def write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def terminal_fixture(root: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Path]:
    stage = root / audit.EVALUATION / "development"
    cases, rows, selection = stage / "paired-cases.json", stage / "paired-rows.jsonl", stage / "selection.json"
    write(cases, [])
    write(rows, [])
    checkpoint = root / "hardest-record-color-v1/train/checkpoints/step-00096.pt"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"checkpoint bytes for hash only")
    monkeypatch.setattr(audit, "CHECKPOINT_SHA256", audit.sha(checkpoint))
    write(selection, {"step": 96, "checkpoint": str(checkpoint), "checkpoint_sha256": audit.CHECKPOINT_SHA256})
    canonical = root / audit.EVALUATION / "independent-development-validation.json"
    write(canonical, {"protocol_valid": True, "scientific_acceptance_passed": False,
                      "paired_cases_sha256": audit.sha(cases), "paired_rows_sha256": audit.sha(rows),
                      "selection_sha256": audit.sha(selection), "selected_checkpoint_sha256": audit.CHECKPOINT_SHA256})
    monkeypatch.setattr(audit, "INDEPENDENT_AUDIT_SHA256", audit.sha(canonical))
    public = root / "public-model-manifest.json"
    write(public, {})
    monkeypatch.setattr(audit, "PUBLIC_MANIFEST_SHA256", audit.sha(public))
    source = root / audit.SOURCE
    files = {}
    for name in ("diagnostic_early_layer_paired_v1.py", "supervise_early_layer_paired_v1.py", "policy.json",
                 "dev-next-iteration-analysis-v14.md", "independent-development-validation.json"):
        write(source / name, {})
        files[name] = audit.sha(source / name)
    manifest = source / "deployment-manifest.json"
    write(manifest, {"version": audit.SOURCE, "files": files})
    monkeypatch.setattr(audit, "SOURCE_MANIFEST_SHA256", audit.sha(manifest))
    output = root / audit.CAMPAIGN
    write(output / "rows.jsonl", [])
    write(output / "provenance.json", {
        "schema_version": audit.ROW_SCHEMA, "request_count": 2816, "checkpoint_sha256": audit.CHECKPOINT_SHA256,
        "independent_audit_sha256": audit.INDEPENDENT_AUDIT_SHA256,
        "paired_cases_sha256": audit.sha(cases), "paired_rows_sha256": audit.sha(rows), "selection_sha256": audit.sha(selection),
        "contexts": list(audit.CONTEXTS), "arms": list(audit.ARMS), "source_only_swap_arm": audit.SWAP_ARM,
        "early_native_layers": 20, "target_layers": 80, "diagnostic_only": True,
        "serving_speed_claim": False, "partial_native_prefill": False, "final_data_used": False,
    })
    write(output / "DONE.json", {
        "schema_version": audit.ROW_SCHEMA, "status": "complete", "requests": 2816,
        "script_sha256": audit.ENGINE_SHA256, "rows_sha256": audit.sha(output / "rows.jsonl"),
        "provenance_sha256": audit.sha(output / "provenance.json"), "diagnostic_only": True,
        "unmixed_reference_parity_required": True, "general_language_claim": False,
        "serving_speed_claim": False, "partial_native_prefill": False, "final_data_used": False,
    })
    exit_record = {"exit_code": 0, "worker_pid": 123, "done_sha256": audit.sha(output / "DONE.json")}
    write(root / f"{audit.CAMPAIGN}-exit.json", exit_record)
    write(root / f"{audit.CAMPAIGN}-supervisor.json", {
        "campaign": audit.CAMPAIGN, "status": "complete", "worker_pid": 123,
        "source_manifest_sha256": audit.SOURCE_MANIFEST_SHA256, "completed": exit_record,
    })
    monkeypatch.setattr(audit, "TERMINAL_SHA256", {name: audit.sha(root / name) for name in audit.TERMINAL_SHA256})
    return {"checkpoint": checkpoint, "manifest": manifest, "done": output / "DONE.json",
            "rows": output / "rows.jsonl", "supervisor": root / f"{audit.CAMPAIGN}-supervisor.json"}


@pytest.mark.parametrize("mutation", [None, "unresolved", "running", "rows", "checkpoint", "source", "final", "failed"])
def test_terminal_completion_source_checkpoint_and_final_admission(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                                  mutation: str | None) -> None:
    paths = terminal_fixture(tmp_path, monkeypatch)
    if mutation is None:
        result = audit.verify_completed(tmp_path)
        assert set(result) == {"rows", "diagnostic_done", "provenance", "diagnostic_supervisor", "diagnostic_exit",
                               "diagnostic_source_manifest", "paired_cases", "reference_rows", "selection",
                               "selected_checkpoint", "independent_development_audit", "public_model_manifest"}
        return
    if mutation == "unresolved":
        monkeypatch.setattr(audit, "TERMINAL_SHA256", {name: None for name in audit.TERMINAL_SHA256})
    elif mutation == "running":
        receipt = audit.read(paths["supervisor"])
        receipt["status"] = "running"
        write(paths["supervisor"], receipt)
        audit.TERMINAL_SHA256[str(paths["supervisor"].relative_to(tmp_path))] = audit.sha(paths["supervisor"])
    elif mutation in {"rows", "checkpoint"}:
        paths[mutation].write_bytes(b"changed")
    elif mutation == "source":
        (paths["manifest"].parent / "diagnostic_early_layer_paired_v1.py").write_bytes(b"changed")
    elif mutation == "final":
        (tmp_path / audit.EVALUATION / "final").mkdir()
    else:
        write(tmp_path / audit.CAMPAIGN / "ERROR.json", {})
    with pytest.raises((RuntimeError, ValueError)):
        audit.verify_completed(tmp_path)


def test_frozen_metadata_pins_and_unresolved_terminal_admission(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert audit.sha(HERE / "deployment-manifest-early-layer-paired-v1.json") == audit.SOURCE_MANIFEST_SHA256
    assert audit.sha(HERE / "diagnostic_early_layer_paired_v1.py") == audit.ENGINE_SHA256
    assert audit.sha(HERE / "remote-evidence/public-model-manifest.json") == audit.PUBLIC_MANIFEST_SHA256
    public = audit.read(HERE / "remote-evidence/public-model-manifest.json")["target"]
    files = {item["file"]: item["sha256"] for item in public["files"]}
    assert {name: files[name] for name in audit.TARGET_FILES} == audit.TARGET_FILES
    monkeypatch.setattr(audit, "TERMINAL_SHA256", {name: None for name in audit.TERMINAL_SHA256})
    with pytest.raises(RuntimeError, match="unresolved"):
        audit.verify_completed(tmp_path)
