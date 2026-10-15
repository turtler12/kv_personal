"""Focused CPU-only checks for supplemental natural alignment preflight."""

import json
from pathlib import Path
from types import SimpleNamespace
import unicodedata

import pytest

import natural_data
import tokenization
import verify_natural_alignment as audit


class CharacterTokenizer:
    def __init__(self, normalize=False):
        self.backend_tokenizer = SimpleNamespace(
            normalizer=SimpleNamespace(normalize_str=lambda text: unicodedata.normalize("NFC", text))
            if normalize else None)

    def encode(self, text, add_special_tokens=False):
        assert add_special_tokens is False
        normalizer = self.backend_tokenizer.normalizer
        text = normalizer.normalize_str(text) if normalizer else text
        return list(map(ord, text))


def fake_encode(tokenizer, text):
    ids = tokenizer.encode(text, add_special_tokens=False)
    assert len(ids) == len(text)  # fixtures use only ASCII and single-character NFC substitutions
    return ids, [(index, index + 1) for index in range(len(text))]


MODULE = SimpleNamespace(encode_with_offsets=fake_encode, boundary_alignment=tokenization.boundary_alignment)
PROTOCOL = SimpleNamespace(front=[1], suffix=lambda ids: [*ids, 2])


def fixtures(tmp_path):
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    prior_rows = []
    for split in audit.COUNTS:
        cases = []
        for budget in audit.BUDGETS:
            for index in range(2):
                prefix = f"{split}/{budget}/{index}/Ω"
                case_id = f"{split}:{budget}:{index}"
                cases.append({"id": case_id, "prefix": prefix, "suffix": "Question?",
                              "answer": "B", "supervised_answer": "The answer is B",
                              "split": split, "budget": budget,
                              "document_sha256": audit.digest(prefix.encode()),
                              "target_prefix_tokens": len(prefix), "source_plain_tokens": len(prefix)})
                prior_rows.append({"id": case_id, "split": split, "budget": budget,
                                   "source_plain_prefix_tokens": len(prefix),
                                   "target_plain_prefix_tokens": len(prefix),
                                   "wrong_source_id": f"{split}:{budget}:{1-index}"})
        (bundle / f"{split}.json").write_text(json.dumps(cases))
    (bundle / "manifest.json").write_text("{}")
    frozen = {name: audit.file_hash(bundle / name) for name in audit.FROZEN_FILES}
    prior = {"passed": True, "outcomes_loaded_or_seen": False,
             "frozen_file_sha256": frozen, "cases": prior_rows,
             "verifier_source_sha256": {"verify_natural_bundle.py": audit.PRIOR_VERIFIER_SHA256}}
    snapshots = []
    for label, revision in (("source", audit.SOURCE_REVISION), ("target", audit.TARGET_REVISION)):
        snapshot = tmp_path / label / revision
        snapshot.mkdir(parents=True)
        (snapshot / "config.json").write_text("{}")
        (snapshot / "tokenizer.json").write_text("{}")
        prior[label] = {"revision": revision, "identity_file_sha256": {
            name: audit.file_hash(snapshot / name) for name in ("config.json", "tokenizer.json")}}
        snapshots.append(snapshot)
    prior_path = tmp_path / "prior.json"
    prior_path.write_text(json.dumps(prior))
    source_dir = tmp_path / "src-v006"
    source_dir.mkdir()
    for name in audit.DEPLOYMENT_FILES:
        (source_dir / name).write_text("# unique test fixture\n")
    manifest = tmp_path / "deployment.json"
    manifest.write_text(json.dumps({"version": "src-v006", "files": {
        name: audit.file_hash(source_dir / name) for name in audit.DEPLOYMENT_FILES}}))
    return dict(bundle=bundle, source_dir=source_dir, deployment_manifest=manifest,
                deployment_manifest_sha256=audit.file_hash(manifest), prior_audit=prior_path,
                prior_audit_sha256=audit.file_hash(prior_path), source_path=snapshots[0],
                target_path=snapshots[1], frozen_files=frozen), prior


def run_cases(kwargs, prior, module=MODULE):
    return audit.verify_cases(bundle=kwargs["bundle"], prior=prior, module=module,
                              natural=natural_data, source=CharacterTokenizer(normalize=True),
                              target=CharacterTokenizer(), protocol=PROTOCOL,
                              expected_counts={split: 2 for split in audit.COUNTS})


def test_all_cases_and_donors_normalization_recorded_without_document_text(tmp_path):
    kwargs, prior = fixtures(tmp_path)
    audit.validate_bindings(**kwargs)
    result = run_cases(kwargs, prior)
    assert result["case_count"] == 12
    assert result["prefix_checks"] == 24
    assert result["tokenizer_offset_checks"] == 48
    assert result["normalization_changed_checks"] == 24
    assert {row["tokenizer"] for row in result["normalization_changed_identities"]} == {"source"}
    assert result["cases"][0]["original"]["alignment_length"] > 0
    assert "Ω" not in json.dumps(result)
    assert "prefix" not in result["cases"][0]


@pytest.mark.parametrize("failure", ["ids", "range", "length", "monotone", "offset"])
def test_invalid_tokenization_or_alignment_fails_closed(failure):
    def encode(tokenizer, text):
        ids, offsets = fake_encode(tokenizer, text)
        if failure == "ids":
            ids[0] += 1
        if failure == "offset":
            offsets[-1] = (len(text), len(text) + 1)
        return ids, offsets

    def align(source, target):
        values = list(range(len(target)))
        if failure == "range":
            values[-1] = len(source)
        if failure == "length":
            values.pop()
        if failure == "monotone":
            values = values[::-1]
        return values

    with pytest.raises(audit.AlignmentVerificationError):
        audit.check_prefix(SimpleNamespace(encode_with_offsets=encode, boundary_alignment=align),
                           CharacterTokenizer(), CharacterTokenizer(), "abc")


def test_donor_drift_and_missing_cases_fail(tmp_path):
    kwargs, prior = fixtures(tmp_path)
    prior["cases"][0]["wrong_source_id"] = "different"
    with pytest.raises(audit.AlignmentVerificationError, match="donor changed"):
        run_cases(kwargs, prior)
    prior["cases"].pop(0)
    with pytest.raises(audit.AlignmentVerificationError, match="missing from prior audit"):
        run_cases(kwargs, prior)


@pytest.mark.parametrize("item", ["bundle", "source", "tokenizer", "prior", "manifest"])
def test_immutable_input_tampering_fails(tmp_path, item):
    kwargs, _ = fixtures(tmp_path)
    path = {"bundle": kwargs["bundle"] / "dev.json",
            "source": kwargs["source_dir"] / "tokenization.py",
            "tokenizer": kwargs["source_path"] / "tokenizer.json",
            "prior": kwargs["prior_audit"], "manifest": kwargs["deployment_manifest"]}[item]
    path.write_text("tampered")
    with pytest.raises(audit.AlignmentVerificationError):
        audit.validate_bindings(**kwargs)


@pytest.mark.parametrize("field,value,match", [
    ("passed", False, "must have passed"),
    ("outcomes_loaded_or_seen", True, "without outcomes"),
    ("verifier_source_sha256", {}, "verifier identity"),
])
def test_prior_proof_cannot_be_replaced_by_unverified_audit(tmp_path, field, value, match):
    kwargs, prior = fixtures(tmp_path)
    prior[field] = value
    kwargs["prior_audit"].write_text(json.dumps(prior))
    kwargs["prior_audit_sha256"] = audit.file_hash(kwargs["prior_audit"])
    with pytest.raises(audit.AlignmentVerificationError, match=match):
        audit.validate_bindings(**kwargs)


def test_output_exclusive_preserves_existing_attempt(tmp_path):
    path = tmp_path / "receipt.json"
    audit.write_receipt(path, {"passed": False})
    with pytest.raises(FileExistsError):
        audit.write_receipt(path, {"passed": True})
    assert json.loads(path.read_text()) == {"passed": False}


def test_pinned_revision_is_required(tmp_path):
    kwargs, _ = fixtures(tmp_path)
    kwargs["source_path"] = Path("some-other-revision")
    with pytest.raises(audit.AlignmentVerificationError, match="model revision"):
        audit.validate_bindings(**kwargs)


def test_preserved_baseline_hash_is_checked_before_import(tmp_path):
    baseline = tmp_path / "tokenization.py"
    baseline.write_text("raise RuntimeError('must not import modified baseline')")
    with pytest.raises(audit.AlignmentVerificationError, match="src-v004 tokenization hash"):
        audit.synthetic_regression(module=MODULE, baseline_path=baseline, source_dir=tmp_path,
                                   source=CharacterTokenizer(), target=CharacterTokenizer())


class CertifiedOffsets(list):
    def __init__(self, spans, certified, completed, length):
        super().__init__(spans)
        self.original_spans = tuple(spans)
        self.certified_source_ends = tuple(certified)
        self.completed_original_ends = tuple(completed)
        self.original_length = length


def test_complex_source_certificates_exclude_partial_composed_character():
    source = CertifiedOffsets([(0, 1), (1, 2), (1, 4)], [1, None, 4], [1, 1, 4], 4)
    target = [(0, 1), (1, 2), (2, 3), (3, 4)]
    proof = audit.verify_selected_boundaries(source, target, [0, 0, 0, 2], 4)
    assert proof["source"]["metadata_tokens"] == 3
    assert proof["source"]["eligible_source_boundaries"] == 2
    assert proof["source"]["ineligible_source_boundaries"] == 1
    assert proof["source_zero_selections"] == 3
    assert proof["source_zero_fallback_selections"] == 0
    assert proof["nonfallback_selections_verified"] == 4
    with pytest.raises(audit.AlignmentVerificationError, match="ineligible"):
        audit.verify_selected_boundaries(source, target, [0, 1, 1, 2], 4)


def test_complex_target_uses_completed_coordinate_instead_of_raw_span_end():
    source = [(0, 1), (1, 2), (2, 3), (3, 4)]
    target = CertifiedOffsets([(0, 1), (1, 2), (1, 4)], [1, None, 4], [1, 1, 4], 4)
    proof = audit.verify_selected_boundaries(source, target, [0, 0, 3], 4)
    assert proof["target"]["metadata_present"] is True
    with pytest.raises(audit.AlignmentVerificationError, match="beyond completed target"):
        audit.verify_selected_boundaries(source, target, [0, 1, 3], 4)


def test_ineligible_zero_only_allowed_as_documented_initial_fallback():
    source = CertifiedOffsets([(0, 1), (1, 2), (2, 3), (3, 4)],
                              [None, 2, None, 4], [0, 2, 2, 4], 4)
    target = [(0, 1), (1, 2), (2, 3), (3, 4)]
    proof = audit.verify_selected_boundaries(source, target, [0, 1, 1, 3], 4)
    assert proof["source_zero_fallback_selections"] == 1
    assert proof["fallback_with_ineligible_source_zero"] == 1
    with pytest.raises(audit.AlignmentVerificationError, match="ineligible"):
        audit.verify_selected_boundaries(source, target, [0, 0, 1, 3], 4)
    with pytest.raises(audit.AlignmentVerificationError, match="fallback must select"):
        audit.verify_selected_boundaries(source, target, [1, 1, 1, 3], 4)


def test_selected_boundary_must_be_latest_shared_not_just_in_range():
    source = [(0, 1), (1, 2), (2, 3), (3, 4)]
    target = [(0, 2), (2, 4)]
    with pytest.raises(audit.AlignmentVerificationError, match="latest eligible shared"):
        audit.verify_selected_boundaries(source, target, [0, 3], 4)


@pytest.mark.parametrize("field,value,match", [
    ("certified_source_ends", [1], "token count mismatch"),
    ("completed_original_ends", [1, 0, 4], "not monotone"),
    ("completed_original_ends", [1, True, 4], "invalid"),
    ("certified_source_ends", [1, 2, 4], "differs from completed anchor"),
    ("original_spans", [(0, 2), (1, 2), (1, 4)], "spans differ"),
    ("original_length", 3, "original length mismatch"),
])
def test_malformed_boundary_metadata_fails(field, value, match):
    source = CertifiedOffsets([(0, 1), (1, 2), (1, 4)], [1, None, 4], [1, 1, 4], 4)
    setattr(source, field, value)
    with pytest.raises(audit.AlignmentVerificationError, match=match):
        audit.boundary_evidence(source, 4, "source")


def test_partial_boundary_metadata_rejected():
    source = CertifiedOffsets([(0, 1)], [1], [1], 1)
    del source.certified_source_ends
    with pytest.raises(audit.AlignmentVerificationError, match="incomplete"):
        audit.boundary_evidence(source, 1, "source")
