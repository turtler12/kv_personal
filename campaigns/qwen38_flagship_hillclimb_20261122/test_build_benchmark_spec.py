from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from campaigns.qwen38_flagship_hillclimb_20261122.build_benchmark_spec import (
    ARMS,
    MAP_ARMS,
    ValidationError,
    build_spec,
    write_spec,
)


def _artifact(root: Path, relative: str, content: bytes) -> dict[str, object]:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return {"path": relative, "bytes": len(content), "sha256": hashlib.sha256(content).hexdigest()}


def fixture(tmp_path: Path) -> dict[str, Path]:
    repo, kvt, evidence_dir = tmp_path / "repo", tmp_path / "kvt", tmp_path / "evidence"
    repo.mkdir()
    kvt.mkdir()
    evidence_dir.mkdir()

    item_ids = ["item-1", "item-2"]
    item_lock = {
        "evals": {
            "parity_fake@off": {
                "items": [{"id": item_id, "prompt_sha256": hashlib.sha256(item_id.encode()).hexdigest()} for item_id in item_ids]
            }
        }
    }
    item_lock_path = repo / "item-lock.json"
    item_lock_path.write_text(json.dumps(item_lock, sort_keys=True) + "\n")
    manifest = {
        "campaign_base_commit": "b" * 40,
        "ultra_commit": "u" * 40,
        "pair": {"source": "qwen3.5-4b", "receiver": "qwen3.8-27b", "map": "sup1k_s2_tok"},
        "datasets": {"parity_fake": {"n": 2}},
    }
    manifest_path = repo / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, sort_keys=True) + "\n")

    sources = []
    for index, arm in enumerate(ARMS):
        result = _artifact(kvt, f"results/{index}/result.jsonl", f"result-{arm}\n".encode())
        score = _artifact(kvt, f"results/{index}/scores.jsonl", f"score-{arm}\n".encode())
        sources.append({
            "eval_id": "parity_fake@off",
            "source_eval_id": "parity_fake@off",
            "arm": arm,
            "model": "qwen3.8-27b",
            "result_key": f"result-{index}",
            "code_commit": "c" * 12,
            "created": "2026-11-22T20:00:00Z",
            "result_files": [result],
            "score_path": score["path"],
            "score_bytes": score["bytes"],
            "score_sha256": score["sha256"],
            "scored_items": 2,
        })

    comparisons = []
    for index, arm in enumerate(MAP_ARMS):
        comparisons.append({
            "eval_id": "parity_fake@off",
            "map_arm": arm,
            "base_arm": "native:receiver",
            "locked_n": 2,
            "mapped_scored_n": 2,
            "native_scored_n": 2,
            "mapped_mean": 0.5 + 0.1 * index,
            "native_mean": 0.5,
            "native_retention": 1.0 + 0.2 * index,
            "paired": {"n": 2, "clusters": 2, "mean_delta": 0.1 * index,
                       "percentile95": [-0.5, 0.5], "replicates": 100},
            "length_buckets": [],
        })

    evidence = {
        "format": "qwen38-frozen-parity-evidence-v1",
        "item_lock": {"path": str(item_lock_path), "sha256": hashlib.sha256(item_lock_path.read_bytes()).hexdigest()},
        "arms": list(ARMS),
        "eval_views": {},
        "sources": sources,
        "comparisons": comparisons,
    }
    evidence_path = evidence_dir / "evidence.json"
    evidence_path.write_text(json.dumps(evidence, sort_keys=True) + "\n")
    with (evidence_dir / "items.jsonl").open("w") as handle:
        for item_id in item_ids:
            arm_rows = {
                arm: {"score": 1.0, "scored": True, "retry_pending": False, "completion": f"{arm}-{item_id}"}
                for arm in ARMS
            }
            row = {
                "eval_id": "parity_fake@off",
                "item_id": item_id,
                "prompt_sha256": hashlib.sha256(item_id.encode()).hexdigest(),
                "arms": arm_rows,
                "scores": {arm: 1.0 for arm in ARMS},
            }
            handle.write(json.dumps(row, sort_keys=True) + "\n")

    pipeline = _artifact(repo, "configs/pipeline.toml", b"pass = 'full'\n")
    maps = {}
    for index, arm in enumerate(MAP_ARMS):
        maps[arm] = {
            "map_id": f"map-{index}",
            "artifact": _artifact(kvt, f"maps/map-{index}/map.safetensors", f"map-{index}".encode()),
            "record": _artifact(kvt, f"maps/map-{index}/record.json", b"{}\n"),
        }
    metadata = {
        "campaign": "qwen38_flagship_hillclimb_20261122",
        "status": "completed",
        "started_utc": "2026-11-22T20:00:00Z",
        "completed_utc": "2026-11-22T22:00:00Z",
        "public_base": "https://public.example/receiver-hillclimb-20261122",
        "commits": {"campaign": "c" * 40, "base": "b" * 40, "ultra": "u" * 40},
        "hardware": {"provider": "RunPod", "pod_id": "pod", "gpus": 2,
                     "gpu_model": "NVIDIA H200", "gpu_memory_gib": 140},
        "pipeline": {"name": "pipeline", **pipeline},
        "maps": maps,
        "task_pins": {"deveval": _artifact(kvt, "data/deveval.json", b"[]\n")},
    }
    metadata_path = repo / "campaign_metadata.json"
    metadata_path.write_text(json.dumps(metadata, sort_keys=True) + "\n")
    return {
        "repo": repo,
        "kvt": kvt,
        "evidence": evidence_dir,
        "metadata": metadata_path,
        "manifest": manifest_path,
        "item_lock": item_lock_path,
    }


def build(paths: dict[str, Path], *, external_inventory: Path | None = None) -> dict[str, object]:
    return build_spec(
        evidence_dir=paths["evidence"],
        metadata_path=paths["metadata"],
        manifest_path=paths["manifest"],
        item_lock_path=paths["item_lock"],
        repo_root=paths["repo"],
        kvt_root=paths["kvt"],
        external_inventory=external_inventory,
    )


def externalize_maps(paths: dict[str, Path]) -> Path:
    metadata = json.loads(paths["metadata"].read_text())
    files = []
    for arm in MAP_ARMS:
        artifact = metadata["maps"][arm]["artifact"]
        files.append({"path": artifact["path"], "size": artifact["bytes"], "sha256": artifact["sha256"]})
        (paths["kvt"] / artifact["path"]).unlink()
    inventory = paths["repo"] / "external-maps.json"
    inventory.write_text(json.dumps({"schema": "kvt-campaign-external-objects-v1",
                                     "source": "r2:bucket/preverified", "files": files}, sort_keys=True) + "\n")
    inventory_sha256 = hashlib.sha256(inventory.read_bytes()).hexdigest()
    for arm in MAP_ARMS:
        metadata["maps"][arm]["artifact"].update(
            {"external": "preverified", "external_inventory_sha256": inventory_sha256}
        )
    paths["metadata"].write_text(json.dumps(metadata, sort_keys=True) + "\n")
    return inventory


def test_builds_from_real_evidence_and_writes_deterministic_checksum(tmp_path: Path) -> None:
    paths = fixture(tmp_path)
    spec = build(paths)
    assert spec["status"] == "completed"
    assert len(spec["results"]["per_eval"]) == 1  # type: ignore[index]
    assert set(spec["results"]["per_eval"][0]["arms"]) == set(ARMS)  # type: ignore[index]
    output = tmp_path / "benchmark_spec.yaml"
    first = write_spec(spec, output)
    payload = output.read_bytes()
    second = write_spec(build(paths), output)
    assert first == second == hashlib.sha256(payload).hexdigest()
    assert output.with_name("benchmark_spec.yaml.sha256").read_text() == f"{first}  benchmark_spec.yaml\n"


def test_rejects_incomplete_item_scores(tmp_path: Path) -> None:
    paths = fixture(tmp_path)
    items = paths["evidence"] / "items.jsonl"
    rows = [json.loads(line) for line in items.read_text().splitlines()]
    rows[0]["arms"][ARMS[0]]["scored"] = False
    items.write_text("\n".join(json.dumps(row) for row in rows) + "\n")
    with pytest.raises(ValidationError, match="unscored row"):
        build(paths)


def test_rejects_tampered_source_artifact(tmp_path: Path) -> None:
    paths = fixture(tmp_path)
    evidence = json.loads((paths["evidence"] / "evidence.json").read_text())
    relative = evidence["sources"][0]["result_files"][0]["path"]
    (paths["kvt"] / relative).write_text("tampered\n")
    with pytest.raises(ValidationError, match="mismatch"):
        build(paths)


def test_rejects_pending_or_non_https_metadata(tmp_path: Path) -> None:
    paths = fixture(tmp_path)
    metadata = json.loads(paths["metadata"].read_text())
    metadata["status"] = "pending"
    paths["metadata"].write_text(json.dumps(metadata) + "\n")
    with pytest.raises(ValidationError, match="unresolved required fields: status"):
        build(paths)
    metadata["status"] = "completed"
    metadata["public_base"] = "http://public.example/run"
    paths["metadata"].write_text(json.dumps(metadata) + "\n")
    with pytest.raises(ValidationError, match="HTTPS"):
        build(paths)


def test_builds_with_exact_external_map_inventory_without_map_bytes(tmp_path: Path) -> None:
    paths = fixture(tmp_path)
    inventory = externalize_maps(paths)

    spec = build(paths, external_inventory=inventory)

    for arm in MAP_ARMS:
        artifact = spec["maps"][arm]["artifact"]  # type: ignore[index]
        assert artifact["external"] == "preverified"
        assert not (paths["kvt"] / artifact["path"]).exists()


def test_rejects_external_inventory_with_extra_or_wrong_map(tmp_path: Path) -> None:
    paths = fixture(tmp_path)
    inventory = externalize_maps(paths)
    value = json.loads(inventory.read_text())
    value["files"].append({"path": "maps/extra/map.safetensors", "size": 1, "sha256": "0" * 64})
    inventory.write_text(json.dumps(value, sort_keys=True) + "\n")
    metadata = json.loads(paths["metadata"].read_text())
    digest = hashlib.sha256(inventory.read_bytes()).hexdigest()
    for arm in MAP_ARMS:
        metadata["maps"][arm]["artifact"]["external_inventory_sha256"] = digest
    paths["metadata"].write_text(json.dumps(metadata) + "\n")

    with pytest.raises(ValidationError, match="exactly the three"):
        build(paths, external_inventory=inventory)
