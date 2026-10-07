from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest

SCRIPT = Path(__file__).with_name("plot_context_extension_v1.py")


def module() -> Any:
    spec = importlib.util.spec_from_file_location("context_extension_plotter_tested", SCRIPT)
    assert spec and spec.loader
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True) + "\n")


def fixture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, accepted: bool = True
) -> tuple[Any, dict[str, Any]]:
    value = module()
    evidence = tmp_path / "remote-evidence"
    campaign = evidence / "context-extension-v1"
    validator = tmp_path / "validator.py"
    validator.write_text(
        "import json\ndef audit(evidence):\n"
        "    return json.loads((evidence / 'recomputed.json').read_text())\n"
    )
    for name, path in (
        ("HERE", tmp_path),
        ("EVIDENCE", evidence),
        ("CAMPAIGN", campaign),
        ("AUDIT", campaign / "independent-context-extension-validation.json"),
        ("VALIDATOR", validator),
    ):
        monkeypatch.setattr(value, name, path)
    monkeypatch.setattr(value, "VALIDATOR_SHA256", value.sha(validator))
    paths = {
        "raw_rows_sha256": campaign / "measured/rows.jsonl",
        "summary_sha256": campaign / "measured/summary.json",
        "generation_audit_sha256": campaign / "prepare/generation-audit.json",
        "measured_done_sha256": campaign / "measured/DONE.json",
    }
    for key, path in paths.items():
        write(path, {"fixture": key})
    gates = {f"gate-{index}": True for index in range(60)}
    gates["gate-0"] = accepted
    buckets = {
        str(length): {
            "actual_target_prefix_tokens": {"min": length - 24, "max": length - 12},
            "arms": {
                arm: {
                    "correct": 63,
                    "accuracy": 63 / 64,
                    "unique_case_count": 64,
                    "timing_observation_count": 192,
                    "median_total_first_logit_ms": float(length),
                }
                for arm in value.ARMS
            },
            "paired": {
                "sparse_vs_native": {"pair_count": 192, "median_percent_saved": 40.0}
            },
        }
        for length in value.LENGTHS
    }
    audit = {
        "schema_version": "independent-scale72-context-extension-validation/v1",
        "validation_passed": True,
        "protocol_valid": True,
        "raw_rows": 2880,
        "cases": 192,
        "unique_base_ids": 64,
        "checkpoint_sha256": value.CHECKPOINT,
        "private_cases_read_locally": False,
        "quality_gates": gates,
        "quality_acceptance_passed": accepted,
        "metrics": {"per_bucket": buckets},
        "scope": "synthetic eight-record recall context extrapolation",
        **{key: value.sha(path) for key, path in paths.items()},
    }
    write(value.AUDIT, audit)
    write(evidence / "recomputed.json", audit)
    monkeypatch.setattr(value, "CANONICAL_AUDIT_SHA256", value.sha(value.AUDIT))
    return value, audit


@pytest.mark.parametrize("accepted", [False, True])
def test_reproduced_result_allowed_including_quality_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, accepted: bool
) -> None:
    value, audit = fixture(tmp_path, monkeypatch, accepted=accepted)
    assert value.load() == (audit, value.sha(value.AUDIT))
    bundle = value.data_bundle(audit, value.sha(value.AUDIT))
    assert bundle["total_token_budgets"] == [8192, 16384, 32768]
    assert bundle["trained_total_token_budgets"] == [8192]
    assert bundle["shared_measured_bases"] == 64
    assert not list(tmp_path.glob("*.png"))


@pytest.mark.parametrize(
    "mutation",
    [
        "unfrozen", "canonical", "validator", "recompute", "rows", "summary", "generation",
        "done", "gate_count", "gate_type", "acceptance", "protocol", "checkpoint", "private",
        "length", "prefix", "accuracy", "latency", "observations", "pair_count",
    ],
)
def test_rejects_stale_or_invalid_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mutation: str
) -> None:
    value, audit = fixture(tmp_path, monkeypatch)
    if mutation == "unfrozen":
        monkeypatch.setattr(value, "VALIDATOR_SHA256", None)
    elif mutation == "canonical":
        monkeypatch.setattr(value, "CANONICAL_AUDIT_SHA256", "0" * 64)
    elif mutation == "validator":
        value.VALIDATOR.write_text("def audit(evidence): return {}\n")
    elif mutation == "recompute":
        write(value.EVIDENCE / "recomputed.json", {})
    elif mutation in {"rows", "summary", "generation", "done"}:
        relative = {
            "rows": "measured/rows.jsonl",
            "summary": "measured/summary.json",
            "generation": "prepare/generation-audit.json",
            "done": "measured/DONE.json",
        }[mutation]
        write(value.CAMPAIGN / relative, {"changed": True})
    else:
        item = audit["metrics"]["per_bucket"]["8192"]["arms"]["sparse"]
        if mutation == "gate_count":
            audit["quality_gates"].pop("gate-0")
        elif mutation == "gate_type":
            audit["quality_gates"]["gate-0"] = 1
        elif mutation == "acceptance":
            audit["quality_acceptance_passed"] = False
        elif mutation == "protocol":
            audit["protocol_valid"] = False
        elif mutation == "checkpoint":
            audit["checkpoint_sha256"] = "0" * 64
        elif mutation == "private":
            audit["private_cases_read_locally"] = True
        elif mutation == "length":
            audit["metrics"]["per_bucket"].pop("32768")
        elif mutation == "prefix":
            audit["metrics"]["per_bucket"]["8192"]["actual_target_prefix_tokens"]["min"] = 0
        elif mutation == "accuracy":
            item["accuracy"] = .5
        elif mutation == "latency":
            item["median_total_first_logit_ms"] = 0
        elif mutation == "observations":
            item["timing_observation_count"] = 64
        else:
            audit["metrics"]["per_bucket"]["8192"]["paired"]["sparse_vs_native"][
                "pair_count"
            ] = 64
        write(value.AUDIT, audit)
        write(value.EVIDENCE / "recomputed.json", audit)
        monkeypatch.setattr(value, "CANONICAL_AUDIT_SHA256", value.sha(value.AUDIT))
    with pytest.raises(ValueError):
        value.load()


@pytest.mark.parametrize(
    "suffix",
    ["quality.png", "quality.pdf", "latency.png", "latency.pdf", "plot-data.json",
     "figure-manifest.json"],
)
def test_preserves_existing_artifacts_before_reading_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, suffix: str
) -> None:
    value, _audit = fixture(tmp_path, monkeypatch)
    existing = tmp_path / f"{value.STEM}-{suffix}"
    existing.write_bytes(b"original")
    monkeypatch.setattr(value, "load", lambda: pytest.fail("must preserve before reading"))
    with pytest.raises(FileExistsError):
        value.main()
    assert existing.read_bytes() == b"original"


def test_unresolved_real_pins_refuse_before_results_are_loaded(monkeypatch: pytest.MonkeyPatch) -> None:
    value = module()
    monkeypatch.setattr(value, "VALIDATOR_SHA256", None)
    monkeypatch.setattr(value, "CANONICAL_AUDIT_SHA256", None)
    with pytest.raises(ValueError, match="unresolved"):
        value.load()
