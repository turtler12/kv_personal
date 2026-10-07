"""Evidence-gate tests; fixtures never stand in for measured final results."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest


SCRIPT = Path(__file__).with_name("plot_expanded_facts_fresh_final_v1.py")


def module() -> Any:
    spec = importlib.util.spec_from_file_location("final_plotter_tested", SCRIPT)
    assert spec and spec.loader
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True) + "\n")


def fixture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, accepted: bool = True
            ) -> tuple[Any, dict[str, Any]]:
    value = module()
    evidence = tmp_path / "remote-evidence"
    campaign = evidence / "expanded-facts-fresh-final-v1"
    validator = tmp_path / "validator.py"
    validator.write_text("import json\ndef audit(evidence):\n"
                         "    return json.loads((evidence / 'recomputed.json').read_text())\n")
    for name, path in (("HERE", tmp_path), ("EVIDENCE", evidence), ("CAMPAIGN", campaign),
                       ("AUDIT", campaign / "independent-final-validation.json"),
                       ("VALIDATOR", validator)):
        monkeypatch.setattr(value, name, path)
    monkeypatch.setattr(value, "VALIDATOR_SHA256", value.sha(validator))
    paths = {"raw_rows_sha256": campaign / "final/rows.jsonl",
             "summary_sha256": campaign / "final/summary.json",
             "cpu_audit_sha256": campaign / "audits-v1/final-cpu-audit.json"}
    for key, path in paths.items():
        write(path, {"fixture": key})
    gates = {f"gate-{index}": True for index in range(79)}
    gates["gate-0"] = accepted
    buckets = {str(length): {
        "arms": {arm: {"correct": 63, "accuracy": 63 / 64, "unique_case_count": 64,
                        "timing_observation_count": 192, "median_total_first_logit_ms": 100.0}
                 for arm in value.ARMS},
        "paired": {"sparse_vs_native": {"pair_count": 192, "median_percent_saved": 40.0}},
    } for length in value.LENGTHS}
    audit = {"schema_version": "independent-scale72-expanded-facts-fresh-final-validation/v1",
             "validation_passed": True, "protocol_valid": True, "raw_rows": 3840,
             "cases": 256, "unique_base_ids": 64, "checkpoint_sha256": value.CHECKPOINT,
             "private_final_cases_read_locally": False, "quality_gates": gates,
             "quality_acceptance_passed": accepted, "metrics": {"per_bucket": buckets},
             "scope": "synthetic eight-record recall",
             **{key: value.sha(path) for key, path in paths.items()}}
    write(value.AUDIT, audit)
    write(evidence / "recomputed.json", audit)
    return value, audit


@pytest.mark.parametrize("accepted", [False, True])
def test_reproduced_valid_result_is_allowed_including_scientific_failure(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, accepted: bool) -> None:
    value, audit = fixture(tmp_path, monkeypatch, accepted=accepted)
    assert value.load() == (audit, value.sha(value.AUDIT))
    assert not list(tmp_path.glob("*.png"))


@pytest.mark.parametrize("mutation", ["unfrozen", "source", "recompute", "rows", "summary", "proof",
                                     "gates_missing", "gates_integer", "acceptance", "protocol",
                                     "checkpoint", "private_inputs", "length", "accuracy", "latency",
                                     "observations", "pair_count"])
def test_rejects_invalid_or_stale_evidence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                          mutation: str) -> None:
    value, audit = fixture(tmp_path, monkeypatch)
    if mutation == "unfrozen":
        monkeypatch.setattr(value, "VALIDATOR_SHA256", None)
    elif mutation == "source":
        value.VALIDATOR.write_text("def audit(evidence): return {}\n")
    elif mutation == "recompute":
        write(value.EVIDENCE / "recomputed.json", {})
    elif mutation in ("rows", "summary", "proof"):
        suffix = {"rows": "final/rows.jsonl", "summary": "final/summary.json",
                  "proof": "audits-v1/final-cpu-audit.json"}[mutation]
        write(value.CAMPAIGN / suffix, {"changed": True})
    else:
        item = audit["metrics"]["per_bucket"]["1024"]["arms"]["sparse"]
        if mutation == "gates_missing":
            audit["quality_gates"].pop("gate-0")
        elif mutation == "gates_integer":
            audit["quality_gates"]["gate-0"] = 1
        elif mutation == "acceptance":
            audit["quality_acceptance_passed"] = False
        elif mutation == "protocol":
            audit["protocol_valid"] = False
        elif mutation == "checkpoint":
            audit["checkpoint_sha256"] = "0" * 64
        elif mutation == "private_inputs":
            audit["private_final_cases_read_locally"] = True
        elif mutation == "length":
            audit["metrics"]["per_bucket"].pop("8192")
        elif mutation == "accuracy":
            item["accuracy"] = 0.99
        elif mutation == "latency":
            item["median_total_first_logit_ms"] = 0
        elif mutation == "observations":
            item["timing_observation_count"] = 64
        else:
            audit["metrics"]["per_bucket"]["1024"]["paired"]["sparse_vs_native"]["pair_count"] = 64
        write(value.AUDIT, audit)
        write(value.EVIDENCE / "recomputed.json", audit)
    with pytest.raises(ValueError):
        value.load()


@pytest.mark.parametrize("suffix", ["quality.png", "quality.pdf", "latency.png", "latency.pdf",
                                    "figure-manifest.json"])
def test_preserves_existing_artifacts_before_any_rendering(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, suffix: str) -> None:
    value, _ = fixture(tmp_path, monkeypatch)
    existing = tmp_path / f"{value.STEM}-{suffix}"
    existing.write_bytes(b"original")
    monkeypatch.setattr(value, "load", lambda: pytest.fail("should preserve before reading"))
    with pytest.raises(FileExistsError):
        value.main()
    assert existing.read_bytes() == b"original"


@pytest.mark.parametrize("changed", ["AUDIT", "VALIDATOR"])
def test_no_manifest_if_binding_changes_during_rendering(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, changed: str) -> None:
    value, _ = fixture(tmp_path, monkeypatch)

    def change(_audit: Any) -> list[Path]:
        path = getattr(value, changed)
        path.write_text(path.read_text() + "\n")
        return []

    monkeypatch.setattr(value, "figures", change)
    with pytest.raises(ValueError, match="changed during plotting"):
        value.main()
    assert not (tmp_path / f"{value.STEM}-figure-manifest.json").exists()


@pytest.mark.parametrize("changed", ["audit", "validator"])
def test_refuses_canonical_or_validator_replacement_during_recompute(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, changed: str) -> None:
    value, _ = fixture(tmp_path, monkeypatch)
    target = ("evidence / 'expanded-facts-fresh-final-v1/independent-final-validation.json'"
              if changed == "audit" else "__file__")
    value.VALIDATOR.write_text(
        "import json\nfrom pathlib import Path\ndef audit(evidence):\n"
        "    result = json.loads((evidence / 'recomputed.json').read_text())\n"
        f"    target = Path({target})\n"
        "    target.write_text(target.read_text() + '\\n')\n"
        "    return result\n"
    )
    monkeypatch.setattr(value, "VALIDATOR_SHA256", value.sha(value.VALIDATOR))
    with pytest.raises(ValueError, match="changed during validation"):
        value.load()
