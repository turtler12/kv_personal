from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest


SCRIPT = Path(__file__).with_name("plot_attention_response_development_v1.py")


def module() -> Any:
    spec = importlib.util.spec_from_file_location("attention_development_plotter_tested", SCRIPT)
    assert spec and spec.loader
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True) + "\n")


def fixture(tmp_path, monkeypatch, *, accepted=False, step=64):
    """Exercise admission only: no Matplotlib calls or scientific figures are produced."""
    value = module()
    evidence = tmp_path / "remote-evidence"
    campaign = evidence / "attention-response-evaluation-v1"
    audit_path = campaign / "independent-development-validation.json"
    validator = tmp_path / "validate_attention_response_development_v1.py"
    validator.write_text(
        "import json\n"
        "def audit(evidence):\n"
        "    return json.loads((evidence / 'recomputed-audit.json').read_text())\n"
    )
    for name, path in (("HERE", tmp_path), ("EVIDENCE", evidence), ("CAMPAIGN", campaign),
                       ("AUDIT", audit_path), ("VALIDATOR", validator)):
        monkeypatch.setattr(value, name, path)
    monkeypatch.setattr(value, "VALIDATOR_SHA256", value.sha(validator))
    selection = {"step": step, "checkpoint_sha256": "c" * 64}
    paths = {
        "selection_sha256": campaign / "development/selection.json",
        "paired_cases_sha256": evidence / "campaign-v13/development/paired-cases.json",
        "paired_rows_sha256": campaign / "development/paired-rows.jsonl",
        "paired_summary_sha256": campaign / "development/paired-summary.json",
        "verdict_sha256": campaign / "development" / ("ACCEPTED.json" if accepted else "REJECTED.json"),
        "provenance_sha256": campaign / "provenance.json",
        "candidate_train_done_sha256": evidence / "attention-response-v1/train/DONE.json",
    }
    for name, path in paths.items():
        write(path, selection if name == "selection_sha256" else {"fixture": name})
    products = {}
    for candidate_step in (0, 32, 64, 96, 128):
        for suffix in (".jsonl", ".summary.json"):
            path = campaign / "development" / f"selection-step-{candidate_step:05d}{suffix}"
            write(path, {"step": candidate_step, "suffix": suffix})
            products[path.name] = value.sha(path)
    gates = {f"gate-{index}": True for index in range(79)}
    if not accepted:
        gates["gate-78"] = False
    buckets = {str(length): {
        "arms": {arm: {
            "correct": 63, "accuracy": 63 / 64, "unique_case_count": 64,
            "timing_observation_count": 192, "median_total_first_logit_ms": 200.0,
        } for arm in value.ARMS},
        "paired": {"sparse_vs_native": {"median_percent_saved": 40.0, "pair_count": 192}},
    } for length in value.LENGTHS}
    audit = {
        "schema_version": "independent-scale72-length-adaptation-development-validation/v1",
        "campaign": campaign.name, "protocol_valid": True, "raw_rows": 3840, "cases": 256,
        "validator_sha256": value.sha(validator), "checkpoint_quality_and_timing_identical": True,
        "adaptive_candidate": True, "causal_length_claim": False,
        "scientific_acceptance_passed": accepted, "driver_accepted": accepted,
        "verdict": paths["verdict_sha256"].name, "selected_checkpoint_sha256": selection["checkpoint_sha256"],
        "selected_adaptation_step": step, "selected_checkpoint_received_adaptation": step > 0,
        "selected_adaptation_lengths": list(value.LENGTHS) if step else [],
        "selection_artifact_sha256": products, "acceptance_gates": gates,
        "metrics": {"per_bucket": buckets}, "scope": "synthetic eight-record recall",
        "terminal_eos_id_observation_limitation": "fixture EOS caveat",
        "selector_provenance_observation_limitation": "fixture selector caveat",
        **{name: value.sha(path) for name, path in paths.items()},
    }
    write(audit_path, audit)
    write(evidence / "recomputed-audit.json", audit)
    return value, audit, paths


@pytest.mark.parametrize("accepted", [False, True])
def test_requires_full_reproduced_canonical_audit_and_accepts_scientific_rejection(tmp_path, monkeypatch, accepted):
    value, audit, _ = fixture(tmp_path, monkeypatch, accepted=accepted)
    actual, selection = value.load()
    assert actual == audit and selection["step"] == 64
    assert not (value.CAMPAIGN / "development/paired-cases.json").exists()
    assert not list(tmp_path.glob("*.png")) and not list(tmp_path.glob("*.pdf"))


@pytest.mark.parametrize("artifact", ["paired_rows_sha256", "paired_cases_sha256", "provenance_sha256",
                                     "candidate_train_done_sha256", "verdict_sha256"])
def test_refuses_changed_bound_artifact(tmp_path, monkeypatch, artifact):
    value, _, paths = fixture(tmp_path, monkeypatch)
    write(paths[artifact], {"changed": True})
    with pytest.raises(ValueError, match="changed after validation"):
        value.load()


@pytest.mark.parametrize("mutation", ["missing", "validator", "gates_missing", "gates_integer",
                                     "causal", "selector_product", "recompute", "selected_step"])
def test_refuses_missing_stale_or_changed_audit(tmp_path, monkeypatch, mutation):
    value, audit, _ = fixture(tmp_path, monkeypatch)
    if mutation == "missing":
        value.AUDIT.unlink()
    elif mutation == "validator":
        value.VALIDATOR.write_text("def audit(evidence): return {}\n")
    elif mutation == "selector_product":
        write(value.CAMPAIGN / "development/selection-step-00032.summary.json", {"changed": True})
    elif mutation == "recompute":
        write(value.EVIDENCE / "recomputed-audit.json", {**audit, "protocol_valid": False})
    else:
        if mutation == "gates_missing":
            audit["acceptance_gates"].pop("gate-0")
        elif mutation == "gates_integer":
            audit["acceptance_gates"]["gate-0"] = 1
        elif mutation == "selected_step":
            audit["selected_adaptation_step"] = 32
        else:
            audit["causal_length_claim"] = True
        write(value.AUDIT, audit)
    with pytest.raises(ValueError):
        value.load()


@pytest.mark.parametrize("mutation", ["latency_nan", "wrong_accuracy", "question_count", "pair_count"])
def test_plot_metrics_require_finite_exact_question_and_timing_geometry(tmp_path, monkeypatch, mutation):
    value, audit, _ = fixture(tmp_path, monkeypatch)
    bucket = audit["metrics"]["per_bucket"]["1024"]
    item = bucket["arms"]["sparse"]
    if mutation == "latency_nan":
        item["median_total_first_logit_ms"] = float("nan")
    elif mutation == "wrong_accuracy":
        item["accuracy"] = 0.99
    elif mutation == "question_count":
        item["unique_case_count"] = 192
    else:
        bucket["paired"]["sparse_vs_native"]["pair_count"] = 64
    with pytest.raises(ValueError, match="geometry"):
        value.validate_metrics(audit)


def test_step_zero_caption_does_not_claim_selected_attention_updates(tmp_path, monkeypatch):
    value, _, _ = fixture(tmp_path, monkeypatch, step=0)
    audit, selection = value.load()
    assert value.exposure_caption(audit, selection) == "Selected inherited checkpoint received no attention-response updates."


def test_main_never_renders_without_canonical_audit(tmp_path, monkeypatch):
    value = module()
    monkeypatch.setattr(value, "HERE", tmp_path)
    monkeypatch.setattr(value, "AUDIT", tmp_path / "missing-audit.json")

    def forbidden(*_args):
        raise AssertionError("must not render without a canonical audit")

    monkeypatch.setattr(value, "figures", forbidden)
    with pytest.raises(ValueError, match="completed strict independent"):
        value.main()
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("suffix", ["-quality.png", "-quality.pdf", "-latency.png",
                                    "-latency.pdf", "-figure-manifest.json"])
def test_main_preserves_any_existing_output_before_reading_evidence(tmp_path, monkeypatch, suffix):
    value = module()
    monkeypatch.setattr(value, "HERE", tmp_path)
    path = tmp_path / (value.STEM + suffix)
    path.write_text("immutable prior artifact\n")
    with pytest.raises(FileExistsError, match="preserve prior figures"):
        value.main()
    assert path.read_text() == "immutable prior artifact\n"
