from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any

import pytest


SCRIPT = Path(__file__).with_name("plot_expanded_facts_development_v1.py")


def module() -> Any:
    spec = importlib.util.spec_from_file_location("expanded_facts_plotter_tested", SCRIPT)
    assert spec and spec.loader
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True) + "\n")


def fixture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, accepted: bool = False,
            step: int = 256) -> tuple[Any, dict[str, Any], dict[str, Path]]:
    """Exercise admission only; no Matplotlib figures are produced."""
    value = module()
    evidence = tmp_path / "remote-evidence"
    campaign = evidence / "expanded-facts-evaluation-v1"
    audit_path = campaign / "independent-development-validation.json"
    validator = tmp_path / "validate_expanded_facts_development_v1.py"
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
        "candidate_train_done_sha256": evidence / "expanded-facts-v1/train/DONE.json",
    }
    for name, path in paths.items():
        write(path, selection if name == "selection_sha256" else {"fixture": name})
    products = {}
    for candidate_step in (0, 128, 256, 384, 512):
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
        "causal_diversity_claim": False, "matched_compute_control": False,
        "scientific_acceptance_passed": accepted, "driver_accepted": accepted,
        "verdict": paths["verdict_sha256"].name,
        "selected_checkpoint_sha256": selection["checkpoint_sha256"],
        "selected_adaptation_step": step, "selected_checkpoint_received_adaptation": step > 0,
        "selected_adaptation_lengths": list(value.LENGTHS) if step else [],
        "selection_artifact_sha256": products, "acceptance_gates": gates,
        "metrics": {"per_bucket": buckets}, "scope": "synthetic eight-record recall",
        "terminal_eos_id_observation_limitation": "fixture EOS caveat",
        "selector_provenance_observation_limitation": "fixture selector caveat",
        "augmentation_scope": "four contexts per update",
        "completed_predecessor_evidence_sha256": {"record_order_audit_sha256": "a" * 64},
        **{name: value.sha(path) for name, path in paths.items()},
    }
    write(audit_path, audit)
    write(evidence / "recomputed-audit.json", audit)
    return value, audit, paths


@pytest.mark.parametrize("accepted", [False, True])
def test_requires_reproduced_canonical_audit_and_allows_rejection(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, accepted: bool) -> None:
    value, audit, _ = fixture(tmp_path, monkeypatch, accepted=accepted)
    actual, selection = value.load()
    assert actual == audit and selection["step"] == 256
    assert not list(tmp_path.glob("*.png")) and not list(tmp_path.glob("*.pdf"))


@pytest.mark.parametrize("artifact", ["paired_rows_sha256", "paired_cases_sha256", "provenance_sha256",
                                     "candidate_train_done_sha256", "verdict_sha256"])
def test_refuses_changed_bound_artifact(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                        artifact: str) -> None:
    value, _, paths = fixture(tmp_path, monkeypatch)
    write(paths[artifact], {"changed": True})
    with pytest.raises(ValueError, match="changed after validation"):
        value.load()


@pytest.mark.parametrize("mutation", ["missing", "validator", "gates_missing", "gates_integer",
                                     "causal", "diversity", "compute", "selector_product", "recompute", "selected_step"])
def test_refuses_missing_stale_or_changed_audit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                mutation: str) -> None:
    value, audit, _ = fixture(tmp_path, monkeypatch)
    if mutation == "missing":
        value.AUDIT.unlink()
    elif mutation == "validator":
        value.VALIDATOR.write_text("def audit(evidence): return {}\n")
    elif mutation == "selector_product":
        write(value.CAMPAIGN / "development/selection-step-00128.summary.json", {"changed": True})
    elif mutation == "recompute":
        write(value.EVIDENCE / "recomputed-audit.json", {**audit, "protocol_valid": False})
    else:
        if mutation == "gates_missing":
            audit["acceptance_gates"].pop("gate-0")
        elif mutation == "gates_integer":
            audit["acceptance_gates"]["gate-0"] = 1
        elif mutation == "selected_step":
            audit["selected_adaptation_step"] = 128
        elif mutation == "diversity":
            audit["causal_diversity_claim"] = True
        elif mutation == "compute":
            audit["matched_compute_control"] = True
        else:
            audit["causal_length_claim"] = True
        write(value.AUDIT, audit)
    with pytest.raises(ValueError):
        value.load()


def test_unresolved_validator_pin_refuses_existing_audit(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    value, _, _ = fixture(tmp_path, monkeypatch, accepted=True)
    monkeypatch.setattr(value, "VALIDATOR_SHA256", None)
    with pytest.raises(ValueError, match="pin is unresolved"):
        value.load()
    assert not list(tmp_path.glob("*.png")) and not list(tmp_path.glob("*.pdf"))


@pytest.mark.parametrize("mutation", ["latency_nan", "wrong_accuracy", "question_count", "pair_count"])
def test_metrics_require_exact_quality_and_timing_geometry(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mutation: str) -> None:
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


def test_step_zero_caption_does_not_claim_adaptation(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    value, _, _ = fixture(tmp_path, monkeypatch, step=0)
    audit, selection = value.load()
    assert value.exposure_caption(audit, selection) == (
        "Selected inherited checkpoint received no expanded-facts updates."
    )


def test_main_never_renders_without_canonical_audit(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    value = module()
    monkeypatch.setattr(value, "HERE", tmp_path)
    monkeypatch.setattr(value, "AUDIT", tmp_path / "missing-audit.json")
    monkeypatch.setattr(value, "figures", lambda *_args: pytest.fail("rendered without audit"))
    with pytest.raises(ValueError, match="completed strict independent"):
        value.main()
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("suffix", ["-quality.png", "-quality.pdf", "-latency.png",
                                    "-latency.pdf", "-figure-manifest.json"])
def test_main_preserves_existing_output_before_reading_evidence(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, suffix: str) -> None:
    value = module()
    monkeypatch.setattr(value, "HERE", tmp_path)
    path = tmp_path / (value.STEM + suffix)
    path.write_text("immutable prior artifact\n")
    with pytest.raises(FileExistsError, match="preserve prior figures"):
        value.main()
    assert path.read_text() == "immutable prior artifact\n"


def test_real_validator_pin_and_campaign_identity_match_sources() -> None:
    value = module()
    assert value.CAMPAIGN.name == "expanded-facts-evaluation-v1"
    assert value.STEM == "development-expanded-facts-v1"
    assert value.VALIDATOR.name == "validate_expanded_facts_development_v1.py"
    assert value.VALIDATOR_SHA256 is None or value.sha(value.VALIDATOR) == value.VALIDATOR_SHA256


@pytest.mark.parametrize("changed", ["audit", "validator"])
def test_main_refuses_changes_during_plotting_without_receipt(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, changed: str) -> None:
    value, _, _ = fixture(tmp_path, monkeypatch)

    def change(*_args: Any) -> None:
        path = value.AUDIT if changed == "audit" else value.VALIDATOR
        path.write_text(path.read_text() + "\n")

    monkeypatch.setattr(value, "figures", change)
    with pytest.raises(ValueError, match="changed during plotting"):
        value.main()
    assert not (tmp_path / f"{value.STEM}-figure-manifest.json").exists()


def test_chart_values_and_required_caveats_without_rendering(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    value, _, _ = fixture(tmp_path, monkeypatch)
    audit, selection = value.load()
    figures = []
    saved = []

    class RecordingSurface:
        def __init__(self) -> None:
            self.calls: list[tuple[str, tuple[Any, ...], dict[str, Any]]] = []
            self.spines = self

        def __getitem__(self, _key: Any) -> Any:
            return self

        def __getattr__(self, name: str) -> Any:
            def record(*args: Any, **kwargs: Any) -> None:
                self.calls.append((name, args, kwargs))
            return record

    def subplots(**_kwargs: Any) -> tuple[RecordingSurface, RecordingSurface]:
        pair = (RecordingSurface(), RecordingSurface())
        figures.append(pair)
        return pair

    pyplot = SimpleNamespace(rcParams={}, subplots=subplots, close=lambda _figure: None)
    monkeypatch.setitem(sys.modules, "matplotlib", SimpleNamespace(use=lambda _backend: None, pyplot=pyplot))
    monkeypatch.setitem(sys.modules, "matplotlib.pyplot", pyplot)
    monkeypatch.setattr(value, "save", lambda _figure, kind: saved.append(kind))
    value.figures(audit, selection)
    assert saved == ["quality", "latency"]
    for index, field in enumerate(("accuracy", "median_total_first_logit_ms")):
        figure, axis = figures[index]
        lines = [args for name, args, _ in axis.calls if name == "plot"]
        assert len(lines) == 3
        for arm, args in zip(value.ARMS, lines, strict=True):
            multiplier = 100 if field == "accuracy" else 1
            assert args[0] == value.LENGTHS
            assert args[1] == [multiplier * audit["metrics"]["per_bucket"][str(length)]["arms"][arm][field]
                               for length in value.LENGTHS]
        captions = "\n".join(str(args[2]) for name, args, _ in figure.calls if name == "text")
        for text in ("strongest non-gold record-color hinge", "8 dependent questions", "64/length",
                     "128 retained + 384 added", "512", "4× training compute", "confounded",
                     "no matched-compute control", "1K", "8K", "EOS IDs",
                     "final data remain unused", "failed 1/79 development gates"):
            assert text.lower() in captions.lower()
        if index == 1:
            for text in ("fresh Llama source prefill", "cold metadata", "first answer logit",
                         "3 H100s", "4 H100s", "excludes full-answer decoding"):
                assert text.lower() in captions.lower()
    assert not list(tmp_path.glob("*.png")) and not list(tmp_path.glob("*.pdf"))
