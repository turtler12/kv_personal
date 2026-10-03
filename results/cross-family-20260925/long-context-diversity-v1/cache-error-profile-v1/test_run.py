from __future__ import annotations

import importlib.util
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

SPEC = importlib.util.spec_from_file_location("cache_error_coordinator_test", Path(__file__).with_name("run.py"))
assert SPEC is not None and SPEC.loader is not None
RUN = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(RUN)


@pytest.mark.parametrize("fault", ["none", "duplicate", "missing", "count", "layer"])
def test_exact_record_coverage(fault: str) -> None:
    cases = [{"id": "train-a", "target_prefix_tokens": 7, "row_count": 2}]
    rows = [{"case_id": "train-a", "layer": layer, "region": region, "component": component,
             "n": (7 if region == "all" else 2) * 1024}
            for layer in range(36) for region in ("all", "queried_fact", "matched_nonfact")
            for component in ("K", "V")]
    if fault == "duplicate":
        rows[-1] = dict(rows[0])
    elif fault == "missing":
        rows.pop()
    elif fault == "count":
        rows[0]["n"] = 1
    elif fault == "layer":
        rows[0]["layer"] = 36
    if fault == "none":
        RUN.validate_rows(rows, cases)
    else:
        with pytest.raises(ValueError):
            RUN.validate_rows(rows, cases)


def test_case_balanced_mean_is_not_element_weighted() -> None:
    rows = [{"case_id": case, "bucket": 90, "layer": 0, "region": region, "component": "K",
             "n": count, "standardized_sse": count * error}
            for case, count, error in (("a", 2, 1.0), ("b", 6, 3.0))
            for region in ("all", "queried_fact", "matched_nonfact")]

    def aggregate(values: list[dict[str, Any]]) -> dict[str, Any]:
        count = sum(row["n"] for row in values)
        return {"n": count, "standardized_mse": sum(row["standardized_sse"] for row in values) / count}

    result = RUN.summarize(rows, SimpleNamespace(aggregate=aggregate))
    assert all(row["mean_standardized_mse"] == 2 for row in result["equal_case_means"])
    assert all(row["standardized_mse"] == 2.5 for row in result["element_weighted_layer_summaries"])
    assert all(row["standardized_mse_difference"] == 0 for row in result["paired_fact_minus_nonfact"])


def test_dependency_mutation_rejected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(RUN, "ROOT", tmp_path)
    path = tmp_path / "dependency"
    path.write_text("original")
    frozen = RUN.bind(path)
    assert RUN.resolve(frozen) == path
    path.write_text("modified")
    with pytest.raises(ValueError, match="dependency changed"):
        RUN.resolve(frozen)


@pytest.mark.parametrize("free,percent,rss", [
    (RUN.MIN_DISK_BYTES - 1, 90, 1000),
    (RUN.MIN_DISK_BYTES, 69, 1000),
    (RUN.MIN_DISK_BYTES, 90, RUN.MAX_RSS_BYTES + 1),
])
def test_cpu_resource_limits_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, free: int, percent: int, rss: int,
) -> None:
    monkeypatch.setattr(RUN.shutil, "disk_usage", lambda _: SimpleNamespace(free=free))
    monkeypatch.setattr(RUN.subprocess, "run", lambda *a, **kw: SimpleNamespace(
        stdout=f"System-wide memory free percentage: {percent}%"))
    monkeypatch.setattr(RUN.resource, "getrusage", lambda _: SimpleNamespace(ru_maxrss=rss))
    with pytest.raises(RuntimeError, match="CPU resources failed"):
        RUN.admission(tmp_path)


@pytest.mark.parametrize("fault", ["none", "capture", "implementation", "version", "scope"])
def test_inherited_protocol_closure(fault: str) -> None:
    reference: dict[str, Any] = {key: {"sha256": key} for key in RUN.INHERITED}
    reference.update(implementation_files=[{"sha256": "implementation"}], versions={"torch": "version"})
    protocol = {"reference_mechanism_protocol": {"sha256":
                "8baf0e82b1d2bce9e1d49dcfe1ec13aa5427a3acfa9bea0999e3cf38a6017dd8"},
                "bindings": {key: dict(reference[key]) for key in RUN.INHERITED},
                "implementation_files": list(reference["implementation_files"]),
                "versions": dict(reference["versions"]), "gpu_execution": False,
                "training_performed": False, "quality_certified": False, "route_qualification": False}
    if fault == "capture":
        protocol["bindings"]["capture_manifest"] = {"sha256": "unreviewed"}
    elif fault == "implementation":
        protocol["implementation_files"] = []
    elif fault == "version":
        protocol["versions"] = {"torch": "other"}
    elif fault == "scope":
        protocol["gpu_execution"] = True
    if fault == "none":
        RUN.validate_inheritance(protocol, reference)
    else:
        with pytest.raises(ValueError, match="closure or CPU-only scope"):
            RUN.validate_inheritance(protocol, reference)


def test_output_budget_excludes_only_scratch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(RUN.shutil, "disk_usage", lambda _: SimpleNamespace(free=RUN.MIN_DISK_BYTES))
    monkeypatch.setattr(RUN.subprocess, "run", lambda *a, **kw: SimpleNamespace(stdout="System-wide memory free percentage: 90%"))
    monkeypatch.setattr(RUN.resource, "getrusage", lambda _: SimpleNamespace(ru_maxrss=1000))
    monkeypatch.setattr(RUN, "MAX_OUTPUT_BYTES", 10)
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    (scratch / "temporary.pt").write_bytes(b"x" * 20)
    assert RUN.admission(tmp_path)["output_bytes"] == 0
    (tmp_path / "rows").write_bytes(b"x" * 11)
    with pytest.raises(RuntimeError, match="output_bytes=11"):
        RUN.admission(tmp_path)


def test_prelaunch_output_budget_ignores_source_tree(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen = []

    def disk(path: Path) -> Any:
        seen.append(path)
        return SimpleNamespace(free=RUN.MIN_DISK_BYTES)

    monkeypatch.setattr(RUN.shutil, "disk_usage", disk)
    monkeypatch.setattr(RUN.subprocess, "run", lambda *a, **kw: SimpleNamespace(stdout="System-wide memory free percentage: 90%"))
    monkeypatch.setattr(RUN.resource, "getrusage", lambda _: SimpleNamespace(ru_maxrss=1000))
    monkeypatch.setattr(RUN, "MAX_OUTPUT_BYTES", 10)
    (tmp_path / "immutable-source").write_bytes(b"x" * 11)
    output = tmp_path / "cpu-v1"
    assert RUN.admission(output)["output_bytes"] == 0
    assert seen == [tmp_path] and not output.exists()


def test_real_parent_child_cli_routing_with_mocked_numerical_body(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(RUN, "ROOT", tmp_path)
    monkeypatch.setattr(RUN, "HERE", tmp_path)
    protocol = tmp_path / "protocol.json"
    protocol.write_text(json.dumps({"output": "cpu-v1"}))
    review = tmp_path / "review.json"
    review.write_text(json.dumps({"verdict": "APPROVE_CPU_READINESS",
                                 "protocol_sha256": hashlib.sha256(protocol.read_bytes()).hexdigest()}))
    monkeypatch.setattr(RUN, "validate", lambda _: None)
    monkeypatch.setattr(RUN, "admission", lambda _: {})
    monkeypatch.setattr(RUN, "evaluate", lambda p, o: {"rows": 5184, "mock_numerics": True})

    def child(command: list[str], **kwargs: Any) -> Any:
        assert command[3] == "--child" and kwargs["timeout"] == RUN.TIMEOUT_SECONDS
        monkeypatch.setattr(sys, "argv", command[2:])
        return SimpleNamespace(returncode=RUN.main())

    monkeypatch.setattr(RUN.subprocess, "run", child)
    monkeypatch.setattr(sys, "argv", ["run.py", "--run", "--protocol", str(protocol), "--review", str(review)])
    assert RUN.main() == 0
    for path in (tmp_path / "cpu-v1", tmp_path / "cpu-v1/evaluation"):
        assert json.loads((path / "DONE.json").read_text())["rows"] == 5184
        assert json.loads((path / "exit.json").read_text()) == {"exit_code": 0}
