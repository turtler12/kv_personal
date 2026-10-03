from __future__ import annotations

import copy
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import candidate
import runner


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n")


def _sidecar(path: Path) -> None:
    path.with_suffix(path.suffix + ".sha256").write_text(runner.file_sha256(path) + "\n")


class CharacterTokenizer:
    def __call__(self, text: str, **_: Any) -> dict[str, Any]:
        return {
            "input_ids": list(range(len(text))),
            "offset_mapping": [(index, index + 1) for index in range(len(text))],
        }


def _fixture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    cases = [
        {
            "id": f"case-{index:03d}",
            "prefix": "abc",
            "wrong_prefix": "xyz",
            "suffix": "?",
            "empty": "?",
            "answer": "a",
            "wrong_answer": "b",
            "bucket_target_tokens": (90, 256, 512, 1024)[index % 4],
        }
        for index in range(256)
    ]
    base = {}
    for index in range(18):
        path = tmp_path / f"base-{index}.txt"
        path.write_text(f"base {index}\n")
        base[f"binding-{index}"] = runner._binding(path)
    parent = tmp_path / "parent.json"
    parent_protocol = {
        "schema": "cache-alignment-gpu-benchmark/v1",
        "bindings": base,
        "length_cases": cases[:64],
        "heldout_cases": cases[64:],
        "orders": [
            [*runner.PARENT_ARMS[index % 5 :], *runner.PARENT_ARMS[: index % 5]]
            for index in range(256)
        ],
        "thresholds": {
            "first_logit_max_abs": 0.05,
            "kl_dense_to_optimized": 1e-5,
            "paired_cold_overlap_ratio": 0.95,
        },
        "execution_contract": {"max_new_tokens": 8},
    }
    _write_json(parent, parent_protocol)
    _sidecar(parent)
    probe_bindings = {f"base:{name}": dict(record) for name, record in base.items()}
    for index in range(8):
        path = tmp_path / f"probe-extra-{index}.txt"
        path.write_text(f"extra {index}\n")
        probe_bindings[f"extra-{index}"] = runner._binding(path)
    for index in range(4):
        path = tmp_path / f"historical-{index}.pt"
        path.write_text(f"historical {index}\n")
        probe_bindings[f"historical-{index}"] = runner._binding(path)
    assert len(probe_bindings) == 30
    probe = tmp_path / "probe.json"
    probe_payload = {"schema": "cache-alignment-kernel-probe/v1", "bindings": probe_bindings}
    probe_payload["protocol_sha256"] = runner.canonical_sha256(probe_payload)
    _write_json(probe, probe_payload)
    _sidecar(probe)
    probe_output = tmp_path / "probe-output"
    logits = probe_output / "first-logits"
    logits.mkdir(parents=True)
    rows = []
    for index in range(16):
        tensor = logits / f"{index}.pt"
        tensor.write_text(f"tensor {index}\n")
        rows.append(
            {
                "case_id": f"selected-{index // 4}",
                "control": "mapped",
                "arm": f"arm-{index % 4}",
                "logits_evidence": str(tensor),
                "logits_sha256": runner.file_sha256(tensor),
            }
        )
    result_paths = {
        "probe_score": probe_output / "score.json",
        "probe_rows": probe_output / "raw-rows.jsonl",
        "probe_terminal": probe_output / "FAILED.json",
        "probe_exit": tmp_path / "exit.json",
        "probe_release": tmp_path / "release.json",
        "probe_independent_verification": tmp_path / "verification.json",
    }
    for name, path in result_paths.items():
        if name == "probe_rows":
            path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        else:
            _write_json(path, {"name": name})
    monkeypatch.setattr(runner, "PARENT_PROTOCOL", parent)
    monkeypatch.setattr(runner, "PROBE_PROTOCOL", probe)
    monkeypatch.setattr(runner, "PROBE_OUTPUT", probe_output)
    monkeypatch.setattr(runner, "PROBE_RESULTS", result_paths)
    return parent, probe


def test_prepare_runs_exact_512_preflight_and_acyclic_bindings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fixture(tmp_path, monkeypatch)
    output = tmp_path / "compat-protocol.json"
    protocol = runner.prepare_protocol(
        output,
        tokenizers=(CharacterTokenizer(), CharacterTokenizer()),
        candidate_module=candidate,
    )
    assert protocol["preflight"]["variant_count"] == 512
    assert len(protocol["preflight"]["rows"]) == 512
    assert protocol["preflight"]["maximum_matrix_bytes"] == 36
    assert protocol["inventory"]["measured_rows"] == 10_240
    assert protocol["inventory"]["excluded_warmups"] == 20
    assert "compat:plan" in protocol["bindings"]
    assert all(Path(record["path"]) != output for record in protocol["bindings"].values())
    assert all(protocol[field] is False for field in runner.PERMANENT_FALSE_FIELDS)
    runner.validate_protocol(output)


def test_prepare_rejects_changed_duplicate_parent_binding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, probe = _fixture(tmp_path, monkeypatch)
    payload = json.loads(probe.read_text())
    name = next(iter(json.loads(runner.PARENT_PROTOCOL.read_text())["bindings"]))
    payload["bindings"][f"base:{name}"]["sha256"] = "0" * 64
    payload["protocol_sha256"] = runner.canonical_sha256(
        {key: value for key, value in payload.items() if key != "protocol_sha256"}
    )
    _write_json(probe, payload)
    _sidecar(probe)
    with pytest.raises(runner.CompatibilityError, match="bound input|duplicated"):
        runner.prepare_protocol(
            tmp_path / "out.json",
            tokenizers=(CharacterTokenizer(), CharacterTokenizer()),
            candidate_module=candidate,
        )


def test_validate_rejects_certification_or_bound_file_drift(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fixture(tmp_path, monkeypatch)
    output = tmp_path / "compat-protocol.json"
    protocol = runner.prepare_protocol(
        output,
        tokenizers=(CharacterTokenizer(), CharacterTokenizer()),
        candidate_module=candidate,
    )
    changed = copy.deepcopy(protocol)
    changed["quality_certified"] = True
    changed["protocol_sha256"] = runner.canonical_sha256(
        {key: value for key, value in changed.items() if key != "protocol_sha256"}
    )
    _write_json(output, changed)
    _sidecar(output)
    with pytest.raises(runner.CompatibilityError, match="must remain false"):
        runner.validate_protocol(output)


def test_preflight_fails_entire_preparation_when_one_variant_exceeds_ceiling() -> None:
    cases = [
        {"id": f"case-{index}", "prefix": "a", "wrong_prefix": "b"}
        for index in range(256)
    ]

    class HugeTokenizer(CharacterTokenizer):
        def __call__(self, text: str, **kwargs: Any) -> dict[str, Any]:
            if text == "b" and kwargs.get("return_offsets_mapping"):
                count = 1500
                return {
                    "input_ids": list(range(count)),
                    "offset_mapping": [(0, 1)] * count,
                }
            return super().__call__(text, **kwargs)

    with pytest.raises(runner.CompatibilityError, match="8 MiB"):
        runner.cpu_preflight(
            {"length_cases": cases[:64], "heldout_cases": cases[64:]},
            HugeTokenizer(),
            HugeTokenizer(),
            candidate,
        )


def test_orders_map_parent_rotations_to_honest_compatibility_names(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fixture(tmp_path, monkeypatch)
    protocol = runner.prepare_protocol(
        tmp_path / "compat.json",
        tokenizers=(CharacterTokenizer(), CharacterTokenizer()),
        candidate_module=candidate,
    )
    assert protocol["orders"][0] == list(runner.ARMS)
    assert protocol["orders"][1] == [*runner.ARMS[1:], runner.ARMS[0]]


def test_score_keeps_certification_false_and_requires_physical_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fixture(tmp_path, monkeypatch)
    protocol = runner.prepare_protocol(
        tmp_path / "compat.json",
        tokenizers=(CharacterTokenizer(), CharacterTokenizer()),
        candidate_module=candidate,
    )
    rows = []
    mapped = {"mapped", "sourcezero", "targetzero", "wrongsource"}
    for case_id in protocol["case_ids"]:
        for control in runner.CONTROLS:
            for arm in runner.ARMS:
                constructor = "dense" if arm.startswith("dense-construction-") else "sparse"
                reducer = "dense-gemm" if constructor == "dense" else "sparse-to-dense-gemm"
                physical = control in mapped
                rows.append(
                    {
                        "case_id": case_id,
                        "control": control,
                        "arm": arm,
                        "alignment_applied": physical,
                        "alignment_constructor": constructor if physical else "none",
                        "alignment_reducer": reducer if physical else "none",
                        "alignment_call_count": 1 if physical else 0,
                        "matrix_metadata": {"matrix_bytes": 4} if physical else None,
                    }
                )

    benchmark = SimpleNamespace(
        score_rows=lambda *_: {
            "schema": "cache-alignment-gpu-score/v1",
            "passed": True,
            "errors": [],
            "speed": {str(bucket): {"passed": True} for bucket in (256, 512, 1024)},
            "evidence": [],
        }
    )
    report = runner.score_rows(rows, protocol, benchmark)
    assert report["compatibility_accepted"] is True
    assert all(report[field] is False for field in runner.PERMANENT_FALSE_FIELDS)
    rows[0]["alignment_call_count"] = 2
    failed = runner.score_rows(rows, protocol, benchmark)
    assert failed["compatibility_preservation_passed"] is False
    assert failed["compatibility_accepted"] is False
