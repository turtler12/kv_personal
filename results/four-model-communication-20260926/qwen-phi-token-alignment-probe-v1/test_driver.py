from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import pytest
import torch


HERE = Path(__file__).resolve().parent


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


driver = _load(HERE / "multi_source_probe.py", "token_alignment_driver")
features = _load(HERE / "alignment_features.py", "token_alignment_features")
probe_math = _load(
    HERE.parent / "qwen-phi-latent-bottleneck-probe-v1/probe_math.py",
    "token_alignment_probe_math",
)


def test_choices_are_created_from_geometry_without_samples() -> None:
    payload = json.loads(
        (HERE.parent / "layer-correspondence-audit-v1/cases-v1.json").read_text()
    )
    cases = payload["edges"]["qwen3_to_phi3"]["cases"]
    choices = driver._choices(cases, features)
    assert len(choices["cases"]) == 128
    assert [row["case_id"] for row in choices["cases"]] == [case["case_id"] for case in cases]
    assert choices["created_before_target_load"] is True
    assert choices["mapping"] == driver.PRIMARY_MAPPING
    assert {row["audit_split"] for row in choices["cases"]} == {
        "fit", "selection", "validation"
    }
    assert all(len(row["source_indices"]) == 8 for row in choices["cases"])
    observed = dict(choices["cases"][0])
    observed.pop("case_id")
    observed.pop("audit_split")
    observed.update({
        "overlap_single_source_indices": [None] * 8,
        "unchanged_rows": [False] * 8,
        "changed_rows": 8,
    })
    assert driver._choice_matches(choices["cases"][0], observed)
    observed["source_indices"] = list(observed["source_indices"])
    observed["source_indices"][0] += 1
    assert not driver._choice_matches(choices["cases"][0], observed)


def test_fit_mean_splits_flat_kv_target_and_rejects_bad_width() -> None:
    fit = torch.arange(16 * 6, dtype=torch.float32).reshape(16, 6)
    evaluate = fit + 1
    result = driver._fit_mean(fit, evaluate, torch)
    assert set(result) == {"k", "v"}
    assert len(result["k"]["document_r2"]) == 2
    assert len(result["v"]["document_r2"]) == 2
    with pytest.raises(ValueError, match="K/V geometry"):
        driver._fit_mean(torch.zeros(16, 5), torch.zeros(16, 5), torch)


def test_score_layer_emits_all_frozen_arms_with_flat_targets() -> None:
    generator = torch.Generator().manual_seed(7)
    cases = [
        {"audit_split": split}
        for split in ("fit", "fit", "selection", "selection")
    ]
    extracts = []
    for _ in cases:
        baseline = tuple(torch.randn(32, 8, 3, generator=generator) for _ in range(2))
        treatment = tuple(block + 0.01 for block in baseline)
        rotated = tuple(block.roll(-1, dims=1) for block in treatment)
        extracts.append({
            "baseline": baseline,
            "treatment": treatment,
            "rotated_treatment": rotated,
            "target": torch.randn(32, 8, 6, generator=generator),
        })
    result = driver._score_layer(
        extracts, cases, 0, {"fit"}, "selection", torch, probe_math, device="cpu"
    )
    assert set(result) == {
        "baseline", "treatment", "anchor", "within_document_rotation", "fit_mean_control"
    }
    assert result["baseline"]["eval"]["k"]["documents"] == 2
    assert result["treatment"]["eval"]["v"]["documents"] == 2
    assert len(result["fit_mean_control"]["k"]["document_r2"]) == 2


def test_extract_uses_accepted_stat_identity_without_tensor_rehash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source_path, sample_path = tmp_path / "source.pt", tmp_path / "sample.pt"
    source_path.write_bytes(b"source")
    sample_path.write_bytes(b"sample")

    def accepted(path: Path, sha256: str) -> dict[str, object]:
        row = path.stat()
        return {
            "path": str(path), "bytes": row.st_size, "sha256": sha256,
            "device": row.st_dev, "inode": row.st_ino, "mtime_ns": row.st_mtime_ns,
        }

    source_binding = {"path": str(source_path), "bytes": 6, "sha256": "a" * 64}
    sample_binding = {"path": str(sample_path), "bytes": 6, "sha256": "b" * 64}
    source_physical = accepted(source_path, "a" * 64)
    sample_physical = accepted(sample_path, "b" * 64)
    geometry = {"token_count": 8}
    case = {
        "case_id": "case", "article_sha256": "c" * 64,
        "capture": {"file": source_binding},
        "source_render": {"geometry": geometry},
        "target_render": {"geometry": geometry},
        "probe_positions": list(range(8)),
    }
    row = {"sample": sample_binding, "positions": list(range(8)),
           "probe_positions": list(range(8))}

    class TorchFacade:
        float32 = torch.float32

        @staticmethod
        def load(path, **_kwargs):
            if Path(path) == source_path:
                return {
                    "case_id": "case", "article_sha256": "c" * 64,
                    "source_geometry": geometry, "source": torch.zeros(36, 8, 2048),
                }
            return {"positions": list(range(8)), "target": torch.zeros(32, 8, 6)}

    class Rendering:
        @staticmethod
        def alignment_plan(*_args, **_kwargs):
            return object()

    class Features:
        @staticmethod
        def extract_alignment_features(*_args, **_kwargs):
            blocks = tuple(torch.zeros(32, 8, 2048) for _ in range(2))
            return {
                "baseline": blocks, "treatment": blocks, "rotated_treatment": blocks,
                "selection": {"source_indices": list(range(8))},
            }

    monkeypatch.setattr(
        driver, "digest",
        lambda path: (_ for _ in ()).throw(AssertionError(f"unexpected tensor hash: {path}")),
    )
    result = driver._extract_case(
        case, row, TorchFacade, Rendering, Features, source_physical, sample_physical,
        device="cpu",
    )
    assert result["target"].shape == (32, 8, 6)


def test_execute_orders_choice_receipt_before_target_extraction() -> None:
    tree = ast.parse((HERE / "multi_source_probe.py").read_text())
    execute = next(
        node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "execute"
    )
    calls = [
        node.func.id
        for node in ast.walk(execute)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    ]
    assert calls.index("_choices") < calls.index("_extract_case")
    assert calls.index("write") < calls.index("_extract_case")


def test_local_relocated_protocol_validates_without_cuda(tmp_path: Path) -> None:
    protocol_path = HERE / "protocol-gh200-v1.json"
    protocol = json.loads(protocol_path.read_text())
    for group in ("code", "inputs"):
        for name, record in protocol[group].items():
            local = HERE / "upload-v1" / Path(record["path"]).name
            protocol[group][name] = {
                "path": str(local),
                "bytes": local.stat().st_size,
                "sha256": hashlib.sha256(local.read_bytes()).hexdigest(),
            }
    relocated = tmp_path / "protocol.json"
    relocated.write_text(json.dumps(protocol, indent=2, sort_keys=True) + "\n")
    sha256 = hashlib.sha256(relocated.read_bytes()).hexdigest()
    driver.validate_protocol(protocol, relocated, sha256)

    bad = json.loads(relocated.read_text())
    bad["mapping"]["source_layers"][0] = 0
    bad_path = tmp_path / "bad.json"
    bad_path.write_text(json.dumps(bad, indent=2, sort_keys=True) + "\n")
    bad_sha = hashlib.sha256(bad_path.read_bytes()).hexdigest()
    try:
        driver.validate_protocol(bad, bad_path, bad_sha)
    except ValueError as error:
        assert "mapping contract" in str(error)
    else:
        raise AssertionError("mapping mutation was accepted")
