"""Tests for immutable four-model final-protocol freezing."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from typing import Any

import pytest
import torch

from router.research.real_kv_transfer.mesh_acceptance import expected_routes
from router.research.real_kv_transfer.mesh_freeze import build_frozen_protocol
from router.research.real_kv_transfer import mesh_freeze


ALIASES = ("one", "two", "three", "four")


def _sha(character: str) -> str:
    return character * 64


def _manifest() -> dict[str, Any]:
    return {
        "require_model_integrity": True,
        "models": {
            alias: {
                "identity": f"org/{alias}@{'a' * 40}",
                "model_type": f"type-{alias}",
                "artifact_manifest": {
                    "manifest_sha256": _sha(str(index + 1)),
                    "files": [{"path": "model.safetensors", "sha256": _sha("f")}],
                },
            }
            for index, alias in enumerate(ALIASES)
        },
    }


def _inputs(tmp_path: Path) -> dict[str, Any]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    manifest = _manifest()
    checkpoints: dict[str, Any] = {}
    for source in ALIASES:
        for target in ALIASES:
            if source == target:
                continue
            edge = f"{source}->{target}"
            checkpoint = tmp_path / f"{source}-{target}.pt"
            selection = tmp_path / f"{source}-{target}.json"
            torch.save(
                {
                    "schema": "mesh-directed-adapter/v1",
                    "step": 7,
                    "provenance": {
                        "source_identity": manifest["models"][source]["identity"],
                        "target_identity": manifest["models"][target]["identity"],
                        "source_artifacts_sha256": manifest["models"][source][
                            "artifact_manifest"
                        ]["manifest_sha256"],
                        "target_artifacts_sha256": manifest["models"][target][
                            "artifact_manifest"
                        ]["manifest_sha256"],
                        "seen_documents": [_sha("9")],
                        "seen_articles": [_sha("8")],
                    },
                },
                checkpoint,
            )
            selection.write_text(json.dumps({"step": 7, "rule": "lowest validation", "score": 0.1}))
            checkpoints[edge] = {"checkpoint": checkpoint, "selection": selection}
    exact_receivers = {
        alias: {
            variant: {
                "prefix_tokens": 12,
                "suffix_input_ids_sha256": _sha("b"),
                "suffix_input_count": 4,
            }
            for variant in ("original", "counterfactual")
        }
        for alias in ALIASES
    }
    natural_receivers = {
        alias: {
            "prefix_tokens": 30,
            "suffix_input_ids_sha256": _sha("c"),
            "suffix_input_count": 64,
            "target_token_count": 64,
            "target_ids_sha256": _sha("d"),
        }
        for alias in ALIASES
    }
    return {
        "manifest": manifest,
        "checkpoint_mapping": checkpoints,
        "exact_cases": [{
            "case_id": "exact-final", "category": "lookup", "record_count": 8,
            "document_sha256": _sha("1"),
            "counterfactual_document_sha256": _sha("2"),
            "answer": "amber", "counterfactual_answer": "azure",
            "receivers": exact_receivers,
        }],
        "natural_cases": [{
            "document_id": "natural-final", "article_sha256": _sha("3"),
            "document_sha256": _sha("4"), "continuation_sha256": _sha("5"),
            "training_document_sha256": _sha("6"),
            "receivers": natural_receivers,
        }],
        "proof_cases": [
            {"route_id": route_id, "case_id": f"proof-{index}"}
            for index, route_id in enumerate(expected_routes(ALIASES))
        ],
        "source_paths": [Path(__file__)],
    }


def _upgrade_v2(inputs: dict[str, Any]) -> None:
    directory = Path(next(iter(inputs["checkpoint_mapping"].values()))["checkpoint"]).parent
    sources = {}
    for name, content in (
        ("mesh_adapter.py", "adapter source\n"),
        ("mesh_campaign.py", "campaign source\n"),
    ):
        path = directory / name
        path.write_text(content)
        sources[name] = mesh_freeze._file_sha(path)
    inputs["source_paths"] = [directory / name for name in sources]
    for mapping in inputs["checkpoint_mapping"].values():
        checkpoint = mapping["checkpoint"]
        saved = torch.load(checkpoint, weights_only=True)
        saved.update({
            "schema": "mesh-directed-adapter/v2",
            "position_feature_schema": "mesh-alignment-geometry/v1",
            "position_feature_width": 8,
        })
        saved["provenance"].update({
            "execution_sources": {
                **sources,
            },
            "parent_checkpoint_sha256": _sha("c"),
            "migration": "v1-to-v2-zero-geometry",
        })
        torch.save(saved, checkpoint)


def _upgrade_v3(inputs: dict[str, Any]) -> None:
    _upgrade_v2(inputs)
    directory = Path(inputs["source_paths"][0]).parent
    mixer_source = directory / "mesh_mixer.py"
    mixer_source.write_text("mixer source\n")
    inputs["source_paths"].append(mixer_source)
    sources = {path.name: mesh_freeze._file_sha(path) for path in inputs["source_paths"]}
    for mapping in inputs["checkpoint_mapping"].values():
        checkpoint = mapping["checkpoint"]
        saved = torch.load(checkpoint, weights_only=True)
        saved["schema"] = "mesh-directed-adapter/v3"
        saved["mixer_config"] = json.loads(json.dumps(mesh_freeze.MIXER_CONFIG))
        saved["provenance"]["execution_sources"] = sources
        saved["provenance"]["migration"] = "v2-to-v3-zero-mixer"
        torch.save(saved, checkpoint)


def test_builds_protocol_bound_to_all_edges_routes_models_and_cases(tmp_path: Path) -> None:
    protocol = build_frozen_protocol(**_inputs(tmp_path))
    assert len(protocol["edges"]) == 12
    assert len(protocol["routes"]) == 48
    assert protocol["exact_cases"]["cases"][0]["case_id"] == "exact-final"
    assert protocol["natural_cases"]["cases"][0]["receivers"]["one"][
        "suffix_input_count"
    ] == 64
    assert len(protocol["protocol_sha256"]) == 64


def test_builds_protocol_with_position_aware_v2_checkpoint_metadata(tmp_path: Path) -> None:
    inputs = _inputs(tmp_path)
    _upgrade_v2(inputs)
    protocol = build_frozen_protocol(**inputs)
    edge = protocol["edges"]["one->two"]
    assert edge["checkpoint_schema"] == "mesh-directed-adapter/v2"
    assert edge["position_feature_schema"] == "mesh-alignment-geometry/v1"
    assert edge["position_feature_width"] == 8
    assert edge["execution_sources"] == {
        path.name: mesh_freeze._file_sha(path) for path in inputs["source_paths"]
    }
    assert edge["migration"] == "v1-to-v2-zero-geometry"


def test_builds_protocol_with_causal_mixer_v3_checkpoint_metadata(tmp_path: Path) -> None:
    inputs = _inputs(tmp_path)
    _upgrade_v3(inputs)
    protocol = build_frozen_protocol(**inputs)
    edge = protocol["edges"]["one->two"]
    assert edge["checkpoint_schema"] == "mesh-directed-adapter/v3"
    assert edge["position_feature_schema"] == "mesh-alignment-geometry/v1"
    assert edge["position_feature_width"] == 8
    assert edge["mixer_config"] == mesh_freeze.MIXER_CONFIG
    assert edge["migration"] == "v2-to-v3-zero-mixer"


@pytest.mark.parametrize("mutation", ["missing", "wrong"])
def test_rejects_missing_or_wrong_v3_mixer_config(tmp_path: Path, mutation: str) -> None:
    inputs = _inputs(tmp_path)
    _upgrade_v3(inputs)
    checkpoint = inputs["checkpoint_mapping"]["one->two"]["checkpoint"]
    saved = torch.load(checkpoint, weights_only=True)
    if mutation == "missing":
        saved.pop("mixer_config")
    else:
        saved["mixer_config"]["kernel_size"] = 7
    torch.save(saved, checkpoint)
    with pytest.raises(ValueError, match="invalid v3 mixer config"):
        build_frozen_protocol(**inputs)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("position_feature_schema", "wrong/v1", "invalid v2 position/source metadata"),
        ("position_feature_width", 7, "invalid v2 position/source metadata"),
    ],
)
def test_rejects_invalid_v2_geometry_metadata(
    tmp_path: Path, field: str, value: Any, message: str
) -> None:
    inputs = _inputs(tmp_path)
    _upgrade_v2(inputs)
    checkpoint = inputs["checkpoint_mapping"]["one->two"]["checkpoint"]
    saved = torch.load(checkpoint, weights_only=True)
    saved[field] = value
    torch.save(saved, checkpoint)
    with pytest.raises(ValueError, match=message):
        build_frozen_protocol(**inputs)


@pytest.mark.parametrize(
    "execution_sources",
    [
        {},
        {"adapter.py": _sha("a")},
        {"mesh_adapter.py": "not-a-sha"},
        {"nested/mesh_adapter.py": _sha("a")},
        {"mesh_adapter.py": _sha("a"), "mesh_campaign.py": _sha("b")},
    ],
)
def test_rejects_invalid_v2_execution_source_hashes(
    tmp_path: Path, execution_sources: dict[str, str]
) -> None:
    inputs = _inputs(tmp_path)
    _upgrade_v2(inputs)
    checkpoint = inputs["checkpoint_mapping"]["one->two"]["checkpoint"]
    saved = torch.load(checkpoint, weights_only=True)
    saved["provenance"]["execution_sources"] = execution_sources
    torch.save(saved, checkpoint)
    with pytest.raises(
        ValueError,
        match="execution source provenance|position/source metadata|differ from frozen files",
    ):
        build_frozen_protocol(**inputs)


@pytest.mark.parametrize(
    ("provenance_key", "case_key", "message"),
    [
        ("seen_documents", "document_sha256", "seen a final test document"),
        ("seen_articles", "article_sha256", "seen a final test article"),
    ],
)
def test_rejects_checkpoint_lineage_that_has_seen_final_data(
    tmp_path: Path, provenance_key: str, case_key: str, message: str
) -> None:
    inputs = _inputs(tmp_path)
    first = inputs["checkpoint_mapping"]["one->two"]["checkpoint"]
    saved = torch.load(first, weights_only=True)
    case_group = "natural_cases" if case_key == "article_sha256" else "exact_cases"
    saved["provenance"][provenance_key].append(inputs[case_group][0][case_key])
    torch.save(saved, first)
    with pytest.raises(ValueError, match=message):
        build_frozen_protocol(**inputs)


def test_rejects_proof_case_reused_as_quality_case(tmp_path: Path) -> None:
    inputs = _inputs(tmp_path)
    inputs["proof_cases"][0]["case_id"] = "exact-final"
    with pytest.raises(ValueError, match="present in final quality cases"):
        build_frozen_protocol(**inputs)


def test_rejects_unvetted_selection_and_artifact_mismatch(tmp_path: Path) -> None:
    inputs = _inputs(tmp_path)
    selection = inputs["checkpoint_mapping"]["one->two"]["selection"]
    selection.write_text(json.dumps({"step": 6, "rule": "lowest validation", "score": 0.1}))
    with pytest.raises(ValueError, match="vetted selection"):
        build_frozen_protocol(**inputs)

    inputs = _inputs(tmp_path / "second")
    checkpoint = inputs["checkpoint_mapping"]["one->two"]["checkpoint"]
    saved = torch.load(checkpoint, weights_only=True)
    saved["provenance"]["source_artifacts_sha256"] = _sha("e")
    torch.save(saved, checkpoint)
    with pytest.raises(ValueError, match="provenance is incomplete or mismatched"):
        build_frozen_protocol(**inputs)


def test_raw_case_renderer_builds_token_and_label_bindings(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeAutoTokenizer:
        @staticmethod
        def from_pretrained(path: str, **_: Any) -> str:
            return path

    monkeypatch.setitem(
        sys.modules, "transformers", types.SimpleNamespace(AutoTokenizer=FakeAutoTokenizer)
    )
    monkeypatch.setattr(mesh_freeze, "verify_model_spec", lambda spec: dict(spec))
    monkeypatch.setattr(
        mesh_freeze,
        "render_case",
        lambda tokenizer, case, counterfactual=False: {
            "prefix_ids": [1, 2], "suffix_ids": [3, 4, 5]
        },
    )
    monkeypatch.setattr(
        mesh_freeze,
        "render_natural",
        lambda tokenizer, case, scored_tokens=64: {
            "prefix_ids": [1, 2],
            "continuation_ids": list(range(65)),
            "target_ids": list(range(1, 65)),
        },
    )
    manifest = {
        "models": {
            alias: {"path": f"/models/{alias}"}
            for alias in ALIASES
        }
    }
    exact, natural = mesh_freeze.render_case_manifests(
        manifest,
        [{
            "id": "e", "category": "lookup", "records": [{}] * 8,
            "instruction": "i", "document": "d", "counterfactual_document": "c",
            "question": "q", "answer": "amber", "counterfactual_answer": "azure",
        }],
        [{
            "id": "n", "document": "doc", "continuation": " continuation",
            "article_sha256": _sha("1"), "document_sha256": _sha("2"),
            "continuation_sha256": _sha("3"),
        }],
    )
    assert exact[0]["answer"] == "amber"
    assert exact[0]["receivers"]["one"]["original"]["suffix_input_count"] == 3
    assert natural[0]["receivers"]["one"]["suffix_input_count"] == 64
    assert natural[0]["receivers"]["one"]["target_token_count"] == 64
    assert natural[0]["training_document_sha256"] == mesh_freeze._canonical_sha("doc")
