from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import admit_evaluation_cases_v1 as admission


class Tokenizer:
    eos_token_id = 2
    colors = {"red": 11, "blue": 12, "green": 13, "yellow": 14, "white": 15, "black": 16, "purple": 17, "orange": 18}

    def encode(self, text: str, *, add_special_tokens: bool) -> list[int]:
        assert add_special_tokens is False
        for color, token in self.colors.items():
            if text == color:
                return [token]
            if text.endswith(color):
                return [100 + ord(value) for value in text[:-len(color)]] + [token]
        return [100 + ord(value) for value in text]


def write(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, sort_keys=True))


def test_final_refuses_before_any_metadata_or_private_read(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(admission, "_read_json", lambda _: (_ for _ in ()).throw(AssertionError("must not read")))
    with pytest.raises(admission.AdmissionError, match="final evaluation prerequisite"):
        admission.admit_named_split(
            split="final", preparation=tmp_path / "prepare", audit=tmp_path / "audit",
            expected_auditor_sha256="a" * 64, public_manifest=tmp_path / "public.json",
            preparer_path=tmp_path / "prepare_campaign_v4.py", source_manifest=tmp_path / "source.json",
            selection=tmp_path / "selection.json", selection_done=tmp_path / "selection-done.json",
            selection_reservation=tmp_path / "selection-reserved.json", selector_source=tmp_path / "selector.py",
        )


def test_named_smoke_admission_validates_hash_only_graph_before_private_file_exists(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    preparation, audit = tmp_path / "prepare", tmp_path / "audit"
    preparation.mkdir()
    audit.mkdir()
    public = tmp_path / "public.json"
    public.write_text("public")
    files = {"prepare_cases.py": "a" * 64}
    source = tmp_path / "source.json"
    write(source, {"ignored": True})
    selection = tmp_path / "selection.json"
    selection.write_text("selection")
    config = {
        "schema_version": admission.PREPARATION_CONFIG_SCHEMA,
        "budgets": list(admission.BUDGETS), "max_new_tokens": 8,
        "splits": {name: {"bases": count} for name, count in {"smoke": 2, "train": 64, "development": 64, "final": 64}.items()},
        "public_model_manifest_sha256": admission.sha(public), "source_manifest_sha256": admission.sha(source),
        "historical_freshness_policy": admission.V4_SELECTION_POLICY,
        "source_files_sha256": files, "selection_done_sha256": "b" * 64,
        "selector_source_sha256": "c" * 64, "candidate_projection_sha256": "d" * 64,
        "selection_sha256": admission.sha(selection), "selected_rows_sha256": "f" * 64,
    }
    write(preparation / "config.json", config)
    private = {f"private/{name}-cases.jsonl": hashlib.sha256(name.encode()).hexdigest()
               for name in admission.ALL_PREPARATION_SPLITS}
    projection = {"config_sha256": admission.sha(preparation / "config.json"),
                  "source_manifest_sha256": admission.sha(source), "private_artifacts_sha256": private}
    write(preparation / "projection.json", projection)
    done = {"schema_version": admission.PREPARATION_SCHEMA, "status": "prepared_pending_freshness", "training_admissible": False,
            "config_sha256": admission.sha(preparation / "config.json"),
            "source_manifest_sha256": admission.sha(source), "private_artifacts_sha256": private}
    write(preparation / "DONE.json", done)
    attestation = {"schema_version": admission.FRESHNESS_SCHEMA, "auditor_sha256": "1" * 64, "validation_passed": True,
                   "config_sha256": admission.sha(preparation / "config.json"), "projection_sha256": admission.sha(preparation / "projection.json"),
                   "preparation_done_sha256": admission.sha(preparation / "DONE.json"), "fresh_identities": 388,
                   "historical_overlap": 0, "internal_split_overlap": 0, "excluded_identities": 2326,
                   "historical_union_sha256": admission.HISTORICAL_FRESHNESS_POLICY["historical_union_sha256"],
                   "extension_generation_audit_sha256": admission.HISTORICAL_FRESHNESS_POLICY["extension_generation_audit_sha256"],
                   "fresh_preparation_source_manifest_sha256": admission.sha(source)}
    write(audit / "ATTESTATION.json", attestation)
    write(audit / "DONE.json", {"schema_version": admission.FRESHNESS_SCHEMA, "status": "passed", "validation_passed": True,
                                  "attestation_sha256": admission.sha(audit / "ATTESTATION.json"),
                                  "projection_sha256": admission.sha(preparation / "projection.json"),
                                  "preparation_done_sha256": admission.sha(preparation / "DONE.json")})
    preparer = tmp_path / "prepare_campaign_v4.py"
    preparer.write_text("placeholder")
    fake = SimpleNamespace(
        verify_v4_source_manifest=lambda path, expected: files if path == source and expected == admission.sha(source) else (_ for _ in ()).throw(ValueError()),
        verify_selection_chain=lambda **kwargs: {"selection_sha256": "f" * 64},
    )
    monkeypatch.setattr(admission, "_load_module", lambda path, name: fake)
    evidence = admission.admit_named_split(
        split="smoke", preparation=preparation, audit=audit, expected_auditor_sha256="1" * 64,
        public_manifest=public, preparer_path=preparer, source_manifest=source, selection=selection,
        selection_done=tmp_path / "selection-done.json", selection_reservation=tmp_path / "selection-reserved.json",
        selector_source=tmp_path / "selector.py",
    )
    assert evidence.named_private_cases_path == preparation / "private/smoke-cases.jsonl"
    assert not evidence.named_private_cases_path.exists()
    # These are hash-only, structurally valid receipts with contradictory
    # freshness claims. Each must fail before the named private path is opened.
    original = json.loads((audit / "ATTESTATION.json").read_text())
    original_done = json.loads((audit / "DONE.json").read_text())
    for field, value in (
        ("historical_union_sha256", "0" * 64),
        ("extension_generation_audit_sha256", "0" * 64),
        ("fresh_preparation_source_manifest_sha256", "0" * 64),
        ("internal_split_overlap", 1),
    ):
        changed = dict(original)
        changed[field] = value
        write(audit / "ATTESTATION.json", changed)
        # Keep the terminal hash link current: rejection must come from the
        # semantic freshness/source binding, not a stale receipt hash alone.
        changed_done = dict(original_done)
        changed_done["attestation_sha256"] = admission.sha(audit / "ATTESTATION.json")
        write(audit / "DONE.json", changed_done)
        with pytest.raises(admission.AdmissionError):
            admission.admit_named_split(
                split="smoke", preparation=preparation, audit=audit, expected_auditor_sha256="1" * 64,
                public_manifest=public, preparer_path=preparer, source_manifest=source, selection=selection,
                selection_done=tmp_path / "selection-done.json", selection_reservation=tmp_path / "selection-reserved.json",
                selector_source=tmp_path / "selector.py",
            )
    write(audit / "ATTESTATION.json", original)
    write(audit / "DONE.json", original_done)


def _question(index: int) -> dict[str, Any]:
    colors = ["red", "blue", "green", "yellow", "white", "black", "purple", "orange"]
    answer = colors[index]
    wrong = colors[(index + 1) % len(colors)]
    return {"record_name": f"box{index}", "suffix": f" Q{index}? ", "empty": f" Empty Q{index}? ",
            "answer": answer, "wrong_answer": wrong}


def _rows() -> list[dict[str, Any]]:
    tokenizer = Tokenizer()
    rows = []
    for budget in admission.BUDGETS:
        for base in range(2):
            prefix, wrong = f"P{budget}-{base}.", f"W{budget}-{base}."
            questions = []
            for item in (_question(index) for index in range(8)):
                suffix = tokenizer.encode(item["suffix"], add_special_tokens=False)
                questions.append({**item, "suffix_tokens": len(suffix),
                    "answer_token_id": tokenizer.colors[item["answer"]],
                    "wrong_answer_token_id": tokenizer.colors[item["wrong_answer"]],
                    "target_total_tokens": len(tokenizer.encode(prefix, add_special_tokens=False)) + len(suffix) + 8})
            common = {"id": f"smoke-{base}-t{budget}", "base_id": f"smoke-{base}", "base_index": base,
                      "total_token_budget": budget, "prefix": prefix, "wrong_prefix": wrong,
                      "suffix": questions[0]["suffix"], "empty": questions[0]["empty"], "answer": "red", "wrong_answer": "blue",
                      "questions": questions, "source_tokens": len(tokenizer.encode(prefix, add_special_tokens=False)),
                      "wrong_source_tokens": len(tokenizer.encode(wrong, add_special_tokens=False)),
                      "target_prefix_tokens": len(tokenizer.encode(prefix, add_special_tokens=False)),
                      "wrong_target_prefix_tokens": len(tokenizer.encode(wrong, add_special_tokens=False)),
                      "max_question_suffix_tokens": max(item["suffix_tokens"] for item in questions), "max_new_tokens": 8,
                      "unused_budget_tokens": budget - len(tokenizer.encode(prefix, add_special_tokens=False)) - max(item["suffix_tokens"] for item in questions) - 8}
            for context in admission.CONTEXTS:
                rows.append({**common, "context_name": context})
    return rows


def test_loader_opens_only_admitted_named_file_and_reconstructs_all_geometry(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    target = tmp_path / "private/smoke-cases.jsonl"
    target.parent.mkdir()
    with target.open("w") as stream:
        for row in _rows():
            stream.write(json.dumps(row) + "\n")
    other = tmp_path / "private/development-cases.jsonl"
    other.write_text("must never open")
    config = {"source_files_sha256": {"prepare_cases.py": admission.sha(admission.HERE / "prepare_cases.py")}}
    evidence = admission.PreparationEvidence(config, "a" * 64, "b" * 64, "c" * 64, "d" * 64, "e" * 64,
                                              target, admission.sha(target), "smoke", admission.HERE / "prepare_campaign_v4.py")
    helper = SimpleNamespace(questions_for_case=lambda case: [_question(index) for index in range(8)])
    materializer = SimpleNamespace(
        materialize_split=lambda rows, split: {budget: [dict(row) for row in rows if row["total_token_budget"] == budget and row["context_name"] == "original"] for budget in admission.BUDGETS},
        hash_projection=lambda **kwargs: {"safe": True, "split": kwargs["split"]},
    )
    original_load = admission._load_module
    monkeypatch.setattr(admission, "_question_module", lambda _: helper)
    monkeypatch.setattr(admission, "_load_module", lambda path, name: materializer if path.name == "prepare_evaluation_cases_v1.py" else original_load(path, name))
    seen: list[Path] = []
    original_sha = admission.sha
    def tracked_sha(path: Path) -> str:
        seen.append(path)
        assert path != other
        return original_sha(path)
    monkeypatch.setattr(admission, "sha", tracked_sha)
    result = admission.load_admitted_split(evidence, tokenizer_loader=lambda _: (Tokenizer(), Tokenizer()))
    assert result.split == "smoke" and result.safe_projection == {"safe": True, "split": "smoke"}
    assert len(result.geometry) == 10
    assert set(result.geometry[(8192, 0)]) == {"source_tokens", "wrong_source_tokens", "target_prefix_tokens", "wrong_target_prefix_tokens", "suffix_tokens", "empty_tokens"}
    assert target in seen and other not in seen
