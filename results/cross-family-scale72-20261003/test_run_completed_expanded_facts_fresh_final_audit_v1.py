from __future__ import annotations

import hashlib
import ast
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import run_completed_expanded_facts_fresh_final_audit_v1 as audit
import run_completed_expanded_facts_audits_v1 as development_audit


def write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True) + "\n")


def test_unresolved_pins_refuse_before_cpu_or_private_access(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setitem(audit.FINAL_ARTIFACT_SHA256, next(iter(audit.FINAL_ARTIFACT_SHA256)), None)
    called = False

    def cpu(_root: Path) -> int:
        nonlocal called
        called = True
        return 1

    monkeypatch.setattr(audit, "require_cpu_admission", cpu)
    with pytest.raises(RuntimeError, match="unresolved fresh-final CPU audit pins"):
        audit.audit(tmp_path)
    assert called is False


def test_private_case_audit_exports_only_one_way_projection(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    parent = tmp_path / "campaign-v13"
    output = tmp_path / audit.OUTPUT_NAME
    cases = []
    for base in range(64):
        for bucket in audit.LENGTHS:
            cases.append({
                "id": f"case-{base:02d}-{bucket}", "base_id": f"base-{base:02d}",
                "bucket": bucket, "prefix": f"prefix-{base:02d}",
                "wrong_prefix": f"wrong-{base:02d}", "empty": "empty", "suffix": "question",
                "answer": "a", "wrong_answer": "b",
                "target_prefix_tokens": 10,
            })
    final_path = parent / "data/final.json"
    write(final_path, cases)
    write(parent / "adoption.json", {
        "inherited_artifacts": {"data/final.json": audit.digest(final_path)}})
    write(parent / "data/train.json", [])
    write(parent / "data/dev.json", [])
    write(parent / "data/warmup.json", [])
    write(parent / "data/test.json", cases)
    excluded = tmp_path / "excluded.json"
    write(excluded, [])
    write(parent / "config.json", {
        "excluded_identities": {"path": str(excluded), "sha256": audit.digest(excluded)}})
    target_path = tmp_path / "target"
    write(target_path / "generation_config.json", {"eos_token_id": 9})
    write(tmp_path / "expanded-facts-v1/config.json",
          {"source": str(tmp_path / "source"), "target": str(target_path)})
    arms = (["native"] * 3 + ["dense"] * 3 + ["sparse"] * 3
            + ["split_native", "wrong_source", "wrong_native", "source_zero",
               "target_zero", "no_context"])
    rows = []
    for case in cases:
        source_len, target_len, suffix_len = (10, 10, len(case["suffix"]))
        for arm in arms:
            if arm in {"native", "wrong_native"}:
                target_input, trace = target_len + suffix_len, [target_len + suffix_len, 1]
            elif arm == "split_native":
                target_input, trace = suffix_len, [target_len, suffix_len, 1]
            elif arm == "no_context":
                target_input, trace = len("empty"), [len("empty"), 1]
            else:
                target_input, trace = suffix_len, [suffix_len, 1]
            rows.append({
                "case": case["id"], "arm": arm, "bucket": case["bucket"],
                "source_tokens": source_len if arm in {
                    "dense", "sparse", "wrong_source", "source_zero", "target_zero"} else 0,
                "target_prefix_tokens": target_len, "suffix_tokens": suffix_len,
                "target_input_tokens": target_input, "target_forward_lengths": trace,
            })
    rows_path = output / "final/rows.jsonl"
    rows_path.parent.mkdir(parents=True)
    rows_path.write_text("".join(json.dumps(row) + "\n" for row in rows))

    def identity(value: str) -> str:
        return hashlib.sha256(value.encode()).hexdigest()

    def encode(value: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        if value.startswith(("prefix-", "wrong-")):
            return [1] * 10 + (list("question".encode()) if value.endswith("question") else [])
        return list(value.encode())

    tokenizer = SimpleNamespace(encode=encode)
    helper = SimpleNamespace(
        identity=identity, token_hash=lambda ids: hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
        first_generation_eos=lambda value: 9,
        production_teacher_forcing_packer=lambda root: (object(), "p" * 64),
        verify_teacher_forcing_pair=lambda *args: None,
        verify_paired_raw_geometry=lambda *args: {
            "arm_specific_cache_geometry_verified": True},
    )
    decode = SimpleNamespace(
        model_bindings=lambda root, config: (
            target_path, {"target_path": str(target_path)}, {151643, 151645}),
        audit_rows=lambda *args, **kwargs: {
            "rows": 3840, "cases": 256, "rows_per_case": 15,
            "rows_sha256": audit.digest(rows_path), "cases_sha256": audit.digest(final_path),
            "all_answers_redecoded_exactly": True, "all_correctness_recomputed": True,
            "no_terminal_eos_ids_retained": True, "termination_trace_geometry_valid": True,
        },
    )
    fake_transformers = SimpleNamespace(
        AutoTokenizer=SimpleNamespace(from_pretrained=lambda *args, **kwargs: tokenizer))
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    monkeypatch.setattr(audit, "verify_frozen_private_inputs", lambda *args: None)
    terminal = {
        "done": {"artifact_sha256": {"final_data": audit.digest(final_path)}},
        "development_tokenizer_audit": {},
    }
    result = audit.private_case_audit(tmp_path, helper, decode, terminal)
    assert len(result["case_projection"]) == 256
    assert set(result["case_projection"][0]) == {
        "case_id", "bucket", "base_id_sha256",
        "original_identity_sha256", "wrong_identity_sha256"}
    serialized = json.dumps(result)
    assert "prefix-00" not in serialized and "question" not in serialized
    assert result["unique_base_ids"] == 64
    assert result["all_final_identities_owned_by_test_split"] is True


def test_failed_private_audit_is_terminal_and_hashed(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(audit, "require_pins", lambda: None)
    monkeypatch.setattr(audit, "require_cpu_admission", lambda root: 42)
    monkeypatch.setattr(audit, "verify_source", lambda root: {
        "source_version": audit.SOURCE_NAME, "source_manifest_sha256": "s" * 64,
        "auditor_sha256": "a" * 64})
    monkeypatch.setattr(audit, "verify_terminal", lambda root: {
        "final": {"done": "d" * 64}})
    monkeypatch.setattr(audit, "load_helpers", lambda root: (object(), object()))
    monkeypatch.setattr(audit, "private_case_audit",
                        lambda *args: (_ for _ in ()).throw(ValueError("private payload")))
    monkeypatch.setattr(audit, "OUTPUT_NAME", "result")
    (tmp_path / "result").mkdir()
    with pytest.raises(ValueError, match="private payload"):
        audit.audit(tmp_path)
    failure = json.loads((tmp_path / "result/audits-v1/final-cpu-audit-FAILED.json").read_text())
    assert failure["error_type"] == "ValueError"
    assert "private payload" not in json.dumps(failure)
    with pytest.raises(FileExistsError):
        audit.audit(tmp_path)


@pytest.mark.parametrize(
    ("arm", "valid_input", "valid_trace", "bad_input", "bad_trace"),
    [
        ("native", 25, [25, 1], 5, [5, 1]),
        ("split_native", 5, [20, 5, 1], 5, [5, 20, 1]),
        ("no_context", 3, [3, 1], 8, [8, 1]),
    ],
)
def test_initial_trace_geometry_rejects_timing_comparator_mutations(
        arm: str, valid_input: int, valid_trace: list[int],
        bad_input: int, bad_trace: list[int]) -> None:
    audit.verify_initial_trace(
        {"arm": arm, "target_input_tokens": valid_input,
         "target_forward_lengths": valid_trace}, 20, 5, 3)
    with pytest.raises(RuntimeError, match="trace geometry differs"):
        audit.verify_initial_trace(
            {"arm": arm, "target_input_tokens": bad_input,
             "target_forward_lengths": bad_trace}, 20, 5, 3)


def test_no_context_trace_matches_frozen_evaluator_empty_prompt_contract() -> None:
    evaluator_path = (Path(__file__).resolve().parents[2]
                      / "research/router/research/real_kv_transfer/cross_family_scale_eval.py")
    source = evaluator_path.read_text()
    module = ast.parse(source)
    evaluate_one = next(
        node for node in module.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name == "evaluate_one")
    function_source = ast.get_source_segment(source, evaluate_one)
    assert function_source is not None
    no_context = function_source.split('elif arm == "no_context":', 1)[1].split(
        "else:", 1)[0]
    assert 'runtime.target_ids(case["empty"])' in no_context
    assert 'case["empty"] + case["suffix"]' not in no_context


def test_frozen_raw_geometry_helper_rejects_mapped_native_geometry(tmp_path: Path) -> None:
    rows_path = tmp_path / "rows.jsonl"
    rows: list[dict[str, Any]] = []
    source_by_case: dict[str, int] = {}
    target_by_case: dict[str, int] = {}
    suffix_by_case: dict[str, int] = {}
    arms = (["native"] * 3 + ["dense"] * 3 + ["sparse"] * 3
            + ["split_native", "wrong_source", "wrong_native", "source_zero",
               "target_zero", "no_context"])
    for index in range(256):
        case_id = f"case-{index:03d}"
        source_by_case[case_id] = 11
        target_by_case[case_id] = 20
        suffix_by_case[case_id] = 5
        for arm in arms:
            source_context = arm in development_audit.SOURCE_CONTEXT_ARMS
            native = arm in development_audit.NATIVE_CONTEXT_ARMS
            target_input = 25 if native else 5
            prefix_cache = 0 if native or arm == "no_context" else 20
            if arm == "no_context":
                target_input = 8
            rows.append({
                "case": case_id,
                "arm": arm,
                "source_tokens": 11 if source_context else 0,
                "target_prefix_tokens": 20,
                "suffix_tokens": 5,
                "target_input_tokens": target_input,
                "prefix_cache_tokens": prefix_cache,
                "first_result_cache_tokens": target_input,
            })
    rows_path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    proof = development_audit.verify_paired_raw_geometry(
        rows_path, source_by_case, target_by_case, suffix_by_case)
    assert proof["arm_specific_cache_geometry_verified"] is True

    rows[0]["target_input_tokens"] = 5
    rows[0]["prefix_cache_tokens"] = 20
    rows_path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError, match="paired native geometry differs"):
        development_audit.verify_paired_raw_geometry(
            rows_path, source_by_case, target_by_case, suffix_by_case)


@pytest.mark.parametrize("mutation", ["source_tokenizer", "excluded", "config"])
def test_frozen_private_input_hashes_reject_rebound_mutations(
        tmp_path: Path, mutation: str) -> None:
    root, parent = tmp_path, tmp_path / "campaign-v13"
    source, target = tmp_path / "source-model", tmp_path / "target-model"
    for model, names in ((source, ("config.json", "tokenizer.json", "tokenizer_config.json")),
                         (target, ("config.json", "tokenizer.json", "tokenizer_config.json",
                                   "generation_config.json"))):
        for name in names:
            write(model / name, {"file": name, "model": model.name})
    config_path = root / "expanded-facts-v1/config.json"
    config = {"source": str(source), "target": str(target)}
    write(config_path, config)
    excluded = root / "excluded.json"
    write(excluded, ["a" * 64])
    inherited = {}
    for split in ("train", "dev", "test", "warmup", "final"):
        path = parent / f"data/{split}.json"
        write(path, [])
        inherited[f"data/{split}.json"] = audit.digest(path)
    adoption_path = parent / "adoption.json"
    write(adoption_path, {"inherited_artifacts": inherited})
    public = {
        "source": {"path": str(source)}, "target": {"path": str(target)}}
    public_path, staging_path = root / "public-model-manifest.json", root / "staging-DONE.json"
    write(public_path, public)
    write(staging_path, {"models": public})
    development = {
        "config_sha256": audit.digest(config_path), "adoption_sha256": audit.digest(adoption_path),
        "excluded_identities_sha256": audit.digest(excluded),
        "public_model_manifest_sha256": audit.digest(public_path),
        "staging_done_sha256": audit.digest(staging_path),
        "models": {
            role: {"path": str(model), "files_sha256": {
                path.name: audit.digest(path) for path in model.iterdir()}}
            for role, model in (("source", source), ("target", target))
        },
    }
    audit.verify_frozen_private_inputs(root, development, config, parent,
                                       audit.read(adoption_path), excluded)
    if mutation == "source_tokenizer":
        write(source / "tokenizer.json", {"token_id_remap": True})
    elif mutation == "excluded":
        write(excluded, ["b" * 64])
    else:
        write(config_path, {**config, "rebound": True})
    with pytest.raises(
        RuntimeError,
        match="fresh-final frozen (tokenizer/exclusion input binding differs|tokenizer/model bytes differ)",
    ):
        audit.verify_frozen_private_inputs(root, development, config, parent,
                                           audit.read(adoption_path), excluded)
