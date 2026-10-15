"""Local CPU fixtures only: no model loader, GPU, or new NQ selection."""
import copy
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import prompt_variant as v
import test_harness as fixtures

BUNDLE = v.CAMPAIGN / "nq-native-export-v001/evidence-dev48-20261014T080046446458Z/bundle/manifest.json"


def test_frozen_bindings_and_original_bundle():
    assert v.bound.sha(v.frozen_prompt().encode()) == v.PROMPT_SHA
    manifest, cases = v.bound.load_manifest(BUNDLE, v.MANIFEST_SHA)
    assert len(cases) == 48
    assert {b: sum(c["budget"] == b for c in cases) for b in v.bound.BUDGETS} == {16384: 24, 32768: 24}
    assert {c["split"] for c in cases} == {"dev"}


def test_only_query_metadata_changes_and_original_is_immutable():
    original = fixtures.case()
    before = copy.deepcopy(original)
    derived, receipt = v.derive_case(original, fixtures.runtime(), v.frozen_prompt())
    assert original == before
    restored = copy.deepcopy(derived)
    restored["audited_query_sha256"] = original["audited_query_sha256"]
    restored["audited_lengths"] = original["audited_lengths"]
    restored["audited_prefix_metadata"]["query_sha256"] = original["audited_prefix_metadata"]["query_sha256"]
    for name in v.REVISIONS:
        for field in ("query_tokens", "framed_input_tokens", "total_with_reserve"):
            restored["audited_prefix_metadata"]["lengths"][name][field] = original["audited_prefix_metadata"]["lengths"][name][field]
    assert restored == original
    assert receipt["original_case_sha256"] == v.bound.digest(original)
    assert receipt["derived_case_sha256"] == v.bound.digest(derived)
    assert derived["audited_query_sha256"] != original["audited_query_sha256"]


@pytest.mark.parametrize("field", ["prefix", "question", "all_original_annotations", "retained_token_to_character"])
def test_original_provenance_mutation_rejected(field):
    case = fixtures.case()
    case[field] = case[field] + ("changed" if isinstance(case[field], str) else [None])
    with pytest.raises((ValueError, TypeError, KeyError)):
        v.derive_case(case, fixtures.runtime(), v.frozen_prompt())


@pytest.mark.parametrize("budget", [16384, 32768])
def test_unchanged_target_upper_band_fails(budget):
    with pytest.raises(v.bound.AdmissionError):
        v.derive_case(fixtures.case(budget), fixtures.runtime(), "{question}" + "x" * budget)


def test_actual_evaluator_keeps_original_scorer_traces_vectors_and_eos():
    runtime = fixtures.runtime()
    case, _ = v.derive_case(fixtures.case(), runtime, v.frozen_prompt())
    sink = Mock()
    row, vectors = v.h.evaluate_case(case, dict(runtime, prompt=v.frozen_prompt()), fixtures.FakeLM(), arm_sink=sink)
    assert sink.call_count == 3
    assert set(vectors) == set(v.h.ARMS)
    assert row["reconstruction_gate"]["passed"]
    assert row["all_position_gates_passed"]
    assert row["arms"]["native"]["score"]["is_correct"]
    assert runtime["scoring"] is fixtures.scoring
    assert runtime["projection"] is fixtures.projection


@pytest.mark.parametrize("options", [dict(split_delta=.75), dict(length_stop=True), dict(bad_positions=True)])
def test_raw_reconstruction_and_position_failures_survive_variant(options):
    runtime = fixtures.runtime()
    case, _ = v.derive_case(fixtures.case(), runtime, v.frozen_prompt())
    row, _ = v.h.evaluate_case(case, dict(runtime, prompt=v.frozen_prompt()), fixtures.FakeLM(**options))
    assert not (row["reconstruction_gate"]["passed"] and row["all_position_gates_passed"])
    assert set(row["arms"]) == set(v.h.ARMS)


def panel_runtime(cases):
    runtime = fixtures.runtime()
    counts = {}
    for name in v.REVISIONS:
        runtime[name + "_tokenizer"] = SimpleNamespace(name_or_path="/pinned/" + v.REVISIONS[name], name=name)
        for case in cases:
            lengths = case["audited_prefix_metadata"]["lengths"][name]
            counts[(name, case["prefix"])] = lengths["document_tokens"]
            for prompt in (runtime["prompt"], v.frozen_prompt()):
                counts[(name, prompt.replace("{question}", case["question"]))] = lengths["query_tokens"]
    # Original real framing overhead differs from the tiny fixture protocol.
    class Protocol:
        def __init__(self, overhead):
            self.front = tuple([90] * (overhead - 1))
            self.back = (91,)
        def prefix(self, ids):
            return list(self.front) + ids
        def suffix(self, ids):
            return ids + list(self.back)
    for name in v.REVISIONS:
        lengths = cases[0]["audited_prefix_metadata"]["lengths"][name]
        runtime[name + "_protocol"] = Protocol(lengths["framed_input_tokens"] - lengths["document_tokens"] - lengths["query_tokens"])
    runtime["encode"] = lambda tokenizer, text: ([1] * counts[(tokenizer.name, text)], [])
    return runtime


def test_real_original_48_case_membership_preserved_no_filtering(monkeypatch):
    _, originals = v.bound.load_manifest(BUNDLE, v.MANIFEST_SHA)
    runtime = panel_runtime(originals)
    monkeypatch.setattr(v, "validate_runtime", lambda runtime: None)
    receipt, cases = v.derivation(BUNDLE, runtime)
    assert receipt["status"] == "complete"
    assert len(receipt["cases"]) == len(cases) == 48
    assert [c["id"] for c in cases] == [c["id"] for c in originals]
    assert receipt["cases_dropped"] is False
    for original, case in zip(originals, cases, strict=True):
        for field in ("prefix", "question", "raw_original_annotations", "all_original_annotations", "retained_token_to_character", "cluster_id"):
            assert original[field] == case[field]


def test_failed_case_preserves_all_48_identity_and_no_success_receipt(monkeypatch, tmp_path):
    _, originals = v.bound.load_manifest(BUNDLE, v.MANIFEST_SHA)
    runtime = panel_runtime(originals)
    encode = runtime["encode"]
    rejected = v.frozen_prompt().replace("{question}", originals[0]["question"])
    runtime["encode"] = lambda tok, text: ([1] * 50000, []) if text == rejected else encode(tok, text)
    monkeypatch.setattr(v, "validate_runtime", lambda runtime: None)
    with pytest.raises(v.bound.AdmissionError):
        v.derive_manifest(BUNDLE, runtime, tmp_path / "attempt")
    receipt = json.loads((tmp_path / "attempt/derivation.json").read_text())
    assert receipt["status"] == "failed"
    assert len(receipt["original_case_ids"]) == 48
    assert len(receipt["cases"]) + len(receipt["failures"]) == 48
    assert receipt["failures"]
    assert (tmp_path / "attempt/failure.json").exists()
    with pytest.raises(FileExistsError):
        v.derive_manifest(BUNDLE, runtime, tmp_path / "attempt")


def test_runner_rejects_incomplete_or_reselected_receipt_before_evaluation(monkeypatch, tmp_path):
    receipt = dict(status="complete", original_case_ids=["one"])
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(receipt))
    monkeypatch.setattr(v, "derivation", lambda *args: (dict(status="complete", original_case_ids=["two"]), []))
    evaluator = Mock()
    monkeypatch.setattr(v.h, "evaluate_case", evaluator)
    with pytest.raises(v.bound.AdmissionError):
        v.run_manifest(BUNDLE, path, v.bound.sha(path.read_bytes()), {}, None, tmp_path / "run")
    evaluator.assert_not_called()
    assert json.loads((tmp_path / "run/terminal.json").read_text())["status"] == "failed"


@pytest.mark.parametrize("mutation", ["encode", "projection", "scoring", "prompt", "snapshot", "framing"])
def test_runtime_binding_rejects_changed_components(monkeypatch, mutation):
    runtime = fixtures.runtime()
    runtime.update(source_directory="source", scoring_directory="scoring")
    class Protocol:
        @classmethod
        def build(cls, tokenizer):
            return tokenizer.protocol
    for name in v.REVISIONS:
        protocol = Protocol()
        runtime[name + "_protocol"] = protocol
        runtime[name + "_tokenizer"] = SimpleNamespace(name_or_path="/pinned/" + v.REVISIONS[name], protocol=protocol)
    modules = dict(tokenization=SimpleNamespace(encode_with_offsets=runtime["encode"]),
                   projection=runtime["projection"], fixed_decision=runtime["scoring"],
                   prompt=runtime["prompt"], chat_protocol=SimpleNamespace(ChatProtocol=Protocol))
    monkeypatch.setattr(v.h, "components", lambda *args: modules)
    v.validate_runtime(runtime)
    if mutation == "snapshot":
        runtime["target_tokenizer"].name_or_path = "/wrong/snapshot"
    elif mutation == "framing":
        runtime["target_protocol"] = Protocol()
    else:
        runtime[mutation] = object()
    with pytest.raises(v.bound.AdmissionError):
        v.validate_runtime(runtime)


def test_runner_persists_actual_evaluator_output_and_all_vectors(monkeypatch, tmp_path):
    runtime = fixtures.runtime()
    runtime.update(source_revision=v.REVISIONS["source"], target_revision=v.REVISIONS["target"], target_config_sha256="a" * 64)
    case, entry = v.derive_case(fixtures.case(), runtime, v.frozen_prompt())
    receipt = dict(status="complete", cases=[entry])
    path = tmp_path / "cpu.json"
    path.write_text(json.dumps(receipt))
    # Admission stubs isolate persistence; the evaluator, traces, scorer and gates remain real.
    monkeypatch.setattr(v, "derivation", lambda *args: (receipt, [case]))
    monkeypatch.setattr(v, "validate_runtime", lambda *args: dict(modeling=SimpleNamespace(FrozenLM=fixtures.FakeLM)))
    frozen = v.h.frozen_evidence
    monkeypatch.setattr(v.h, "frozen_evidence", lambda lm: dict(frozen(lm), devices=["cuda:1"]))
    seen = []
    def summary(rows, scorer):
        seen.extend(rows)
        assert scorer is fixtures.scoring
        assert rows[0]["reconstruction_gate"]["passed"]
        return dict(all_native_dev_gates_passed=False)
    monkeypatch.setattr(v.h, "summarize", summary)
    report = v.run_manifest(BUNDLE, path, v.bound.sha(path.read_bytes()), runtime, fixtures.FakeLM(), tmp_path / "run")
    assert len(seen) == 1 and report["all_native_dev_gates_passed"] is False
    case_dir = tmp_path / "run" / v.bound.sha(case["id"].encode())
    assert (case_dir / "case-row.json").is_file()
    for arm in v.h.ARMS:
        vector = case_dir / (arm + "-first-logits.pt")
        saved = json.loads((case_dir / (arm + "-vector-receipt.json")).read_text())
        assert v.bound.sha(vector.read_bytes()) == saved["sha256"]
        assert (case_dir / (arm + "-output.json")).is_file()
    assert json.loads((tmp_path / "run/terminal.json").read_text()) == dict(status="completed", rows=1, gates_passed=False)


def test_derivation_failure_receipt_io_does_not_mask_original(monkeypatch, tmp_path):
    original = v.bound.AdmissionError("original derivation failure")
    monkeypatch.setattr(v, "derivation", Mock(side_effect=original))
    writer = Mock(side_effect=OSError("failure receipt write failed"))
    monkeypatch.setattr(v.h, "write_json", writer)
    with pytest.raises(v.bound.AdmissionError) as caught:
        v.derive_manifest(BUNDLE, {}, tmp_path / "attempt")
    assert caught.value is original
    assert writer.call_args.args[0].name == "failure.json"


@pytest.mark.parametrize("failed_receipt", ["failure.json", "terminal.json"])
def test_runner_receipt_io_does_not_mask_original(monkeypatch, tmp_path, failed_receipt):
    receipt = dict(status="complete")
    path = tmp_path / "cpu.json"
    path.write_text(json.dumps(receipt))
    original = v.bound.AdmissionError("original runner derivation failure")
    monkeypatch.setattr(v, "derivation", Mock(side_effect=original))
    write_json = v.h.write_json
    attempted = []
    def fail_receipt(path, value):
        attempted.append(path.name)
        if path.name == failed_receipt:
            raise OSError("receipt write failed: " + failed_receipt)
        write_json(path, value)
    monkeypatch.setattr(v.h, "write_json", fail_receipt)
    with pytest.raises(v.bound.AdmissionError) as caught:
        v.run_manifest(BUNDLE, path, v.bound.sha(path.read_bytes()), {}, None, tmp_path / "run")
    assert caught.value is original
    assert failed_receipt in attempted
    if failed_receipt == "terminal.json":
        saved = json.loads((tmp_path / "run/failure.json").read_text())
        assert saved["completed_rows"] == 0
        assert "original runner derivation failure" in saved["error"]
