from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import shutil
from typing import Any

import pytest

HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location(
    "native_roster_tokenizer_preflight", HERE / "tokenizer_preflight.py"
)
assert SPEC is not None and SPEC.loader is not None
preflight = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(preflight)


class CharacterTokenizer:
    def __len__(self) -> int:
        return 1024

    def encode(self, text: str, *, add_special_tokens: bool) -> list[int]:
        assert add_special_tokens is False
        return [sum(map(ord, word)) % 900 for word in text.split()]


class FakeRendering:
    add_counterfactual_token = False
    long_prefix = False

    @classmethod
    def render_case(
        cls, tokenizer: CharacterTokenizer, case: dict[str, Any], *, counterfactual: bool
    ) -> dict[str, Any]:
        document = case["counterfactual_document"] if counterfactual else case["document"]
        prefix = case["instruction"] + "\n" + document
        if cls.long_prefix:
            prefix = " ".join(["x"] * 2100)
        if counterfactual and cls.add_counterfactual_token:
            prefix += " x"
        suffix = "\n" + case["question"] + " "
        empty = case["instruction"] + suffix
        return {
            "prefix": prefix,
            "suffix": suffix,
            "empty": empty,
            "prefix_ids": tokenizer.encode(prefix, add_special_tokens=False),
            "suffix_ids": tokenizer.encode(suffix, add_special_tokens=False),
            "empty_ids": tokenizer.encode(empty, add_special_tokens=False),
        }


@pytest.fixture
def inputs(tmp_path: Path) -> dict[str, Any]:
    data = tmp_path / "cases.json"
    rendering = tmp_path / "rendering.py"
    manifest = tmp_path / "manifest.json"
    shutil.copyfile(HERE / "cases-v1.json", data)
    rendering.write_text("# bound fake rendering module\n")
    model = tmp_path / "model"
    model.mkdir()
    files = {
        "config.json": {"model_type": "fake"},
        "generation_config.json": {"eos_token_id": [99, 98]},
        "tokenizer_config.json": {"tokenizer_class": "Fake"},
        "tokenizer.json": {"version": "1.0"},
    }
    records = []
    for name, value in files.items():
        path = model / name
        path.write_text(json.dumps(value, sort_keys=True))
        records.append({
            "path": name,
            "bytes": path.stat().st_size,
            "sha256": preflight.file_sha256(path),
        })
    artifact = {
        "schema_version": "model-artifacts/v1",
        "identity": "fake@v1",
        "model_type": "fake",
        "files": records,
        "total_bytes": sum(record["bytes"] for record in records),
    }
    artifact["manifest_sha256"] = preflight.canonical_sha256(artifact)
    manifest.write_text(json.dumps({
        "models": {
            "granite": {
                "path": str(model),
                "identity": "fake@v1",
                "artifact_manifest": artifact,
            }
        }
    }, sort_keys=True))
    return {
        "manifest": manifest,
        "data": data,
        "rendering": rendering,
        "kwargs": {
            "manifest_path": manifest,
            "data_path": data,
            "rendering_path": rendering,
            "aliases": ["granite"],
            "code_sha256": preflight.file_sha256(HERE / "tokenizer_preflight.py"),
            "manifest_sha256": preflight.file_sha256(manifest),
            "data_sha256": preflight.file_sha256(data),
            "rendering_sha256": preflight.file_sha256(rendering),
            "tokenizer_loader": lambda _path: CharacterTokenizer(),
            "rendering_module": FakeRendering,
        },
    }


def test_complete_preflight_binds_files_seams_limits_and_primary_eos(inputs: dict[str, Any]) -> None:
    FakeRendering.add_counterfactual_token = False
    FakeRendering.long_prefix = False
    result = preflight.run_preflight(**inputs["kwargs"])
    assert result["status"] == "PASS"
    assert result["native_ready"] is True
    assert result["future_transfer_geometry_ready"] is True
    assert result["counts"] == {
        "main_cases": 64,
        "parity_cases": 4,
        "cases": 68,
        "variants_per_case": 2,
        "models": 1,
        "renders": 136,
        "paired_geometry_checks": 68,
    }
    assert result["models"]["granite"]["primary_eos_id"] == 99
    assert result["models"]["granite"]["accepted_eos_ids"] == [99, 98]
    assert all(record["variants"]["original"]["gold_tokens_with_primary_eos"] <= 8 for record in result["records"])


def test_paired_geometry_inequality_is_recorded_but_not_native_failure(inputs: dict[str, Any]) -> None:
    FakeRendering.add_counterfactual_token = True
    FakeRendering.long_prefix = False
    result = preflight.run_preflight(**inputs["kwargs"])
    assert result["native_ready"] is True
    assert result["future_transfer_geometry_ready"] is False
    assert len(result["paired_geometry_unequal"]) == 68
    assert result["paired_geometry_unequal"][0]["paired_geometry"]["prefix_tokens_equal"] is False


def test_native_limits_fail_closed_after_complete_inventory(inputs: dict[str, Any]) -> None:
    FakeRendering.add_counterfactual_token = False
    FakeRendering.long_prefix = True
    result = preflight.run_preflight(**inputs["kwargs"])
    assert result["native_ready"] is False
    assert result["status"] == "FAIL_NATIVE_LIMIT_OR_SEAM"
    assert result["counts"]["renders"] == 136
    assert {failure["check"] for failure in result["failures"]} >= {
        "prefix_within_limit",
        "total_with_buffer_within_limit",
    }


def test_hash_drift_fails_before_tokenizer_construction(inputs: dict[str, Any]) -> None:
    called = False

    def loader(_path: Path) -> CharacterTokenizer:
        nonlocal called
        called = True
        return CharacterTokenizer()

    kwargs = dict(inputs["kwargs"])
    kwargs["manifest_sha256"] = "0" * 64
    kwargs["tokenizer_loader"] = loader
    with pytest.raises(preflight.PreflightError, match="hash changed"):
        preflight.run_preflight(**kwargs)
    assert called is False


def test_artifact_manifest_and_tokenizer_file_mutations_are_rejected(inputs: dict[str, Any]) -> None:
    manifest = json.loads(inputs["manifest"].read_text())
    manifest["models"]["granite"]["artifact_manifest"]["identity"] = "changed"
    inputs["manifest"].write_text(json.dumps(manifest, sort_keys=True))
    kwargs = dict(inputs["kwargs"])
    kwargs["manifest_sha256"] = preflight.file_sha256(inputs["manifest"])
    with pytest.raises(preflight.PreflightError, match="canonical hash"):
        preflight.run_preflight(**kwargs)
