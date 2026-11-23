from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from campaigns.qwen38_flagship_hillclimb_20261122.assemble_results import (
    AssemblyError,
    assemble,
)
from campaigns.qwen38_flagship_hillclimb_20261122.build_benchmark_spec import MAP_ARMS


def _write(root: Path, relative: str, content: bytes) -> Path:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path


def _template(repo: Path) -> dict[str, object]:
    pipeline = _write(repo, "configs/pipeline.toml", b"pass = 'full'\n")
    return {
        "campaign": "campaign",
        "status": "completed",
        "started_utc": "2026-11-22T20:00:00Z",
        "completed_utc": "2026-11-22T21:00:00Z",
        "public_base": "https://example.invalid/campaign",
        "commits": {"campaign": "c" * 40, "base": "b" * 40, "ultra": "u" * 40},
        "hardware": {"provider": "test", "pod_id": "pod", "gpus": 1,
                     "gpu_model": "GPU", "gpu_memory_gib": 1},
        "pipeline": {"name": "pipeline", "path": str(pipeline.relative_to(repo))},
        "maps": {
            arm: {
                "map_id": f"map-{index}",
                "artifact": f"maps/map-{index}/map.safetensors",
                "record": f"maps/map-{index}/record.json",
            }
            for index, arm in enumerate(MAP_ARMS)
        },
        "task_pins": {"deveval": "data/deveval.json"},
    }


def _rowlog(key: str) -> bytes:
    return (json.dumps({"header": {"format": "result", "result_key": key}}, sort_keys=True) + "\n").encode()


def _root(path: Path, *, result: bytes | None = None) -> Path:
    _write(path, "results/run/result.jsonl", result if result is not None else _rowlog("run"))
    for index, _arm in enumerate(MAP_ARMS):
        _write(path, f"maps/map-{index}/map.safetensors", f"map-{index}".encode())
        _write(path, f"maps/map-{index}/record.json", b"{}\n")
    _write(path, "data/deveval.json", b"[]\n")
    _write(path, "_hot/private", b"do-not-copy\n")
    return path


def _externalize(template: dict[str, object], root: Path, inventory: Path) -> None:
    files = []
    maps = template["maps"]
    assert isinstance(maps, dict)
    for entry in maps.values():
        assert isinstance(entry, dict)
        relative = entry["artifact"]
        assert isinstance(relative, str)
        payload = (root / relative).read_bytes()
        files.append({"path": relative, "size": len(payload), "sha256": hashlib.sha256(payload).hexdigest()})
    inventory.write_text(json.dumps({"schema": "kvt-campaign-external-objects-v1",
                                     "source": "r2:bucket/preverified", "files": files}, sort_keys=True) + "\n")
    inventory_sha256 = hashlib.sha256(inventory.read_bytes()).hexdigest()
    for entry, item in zip(maps.values(), files, strict=True):
        assert isinstance(entry, dict)
        entry["artifact"] = {"path": item["path"], "bytes": item["size"], "sha256": item["sha256"],
                             "external": "preverified", "external_inventory_sha256": inventory_sha256}


def test_assembles_deterministically_without_mutating_sources(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    first = _root(tmp_path / "first")
    second = _root(tmp_path / "second")
    _write(second, "results/other/result.jsonl", _rowlog("other"))
    template = tmp_path / "template.json"
    template.write_text(json.dumps(_template(repo), sort_keys=True) + "\n")
    before = {path: hashlib.sha256(path.read_bytes()).hexdigest()
              for root in (first, second) for path in root.rglob("*") if path.is_file()}

    outputs = []
    for suffix in ("a", "b"):
        output = tmp_path / f"assembled-{suffix}"
        metadata = tmp_path / f"metadata-{suffix}.json"
        manifest = assemble(roots=[first, second], output_root=output,
                            metadata_template=template, metadata_output=metadata,
                            repo_root=repo)
        outputs.append((manifest, json.loads(metadata.read_text())))
        assert (output / "results/run/result.jsonl").read_bytes() == _rowlog("run")
        assert (output / "results/other/result.jsonl").read_bytes() == _rowlog("other")
        assert not (output / "_hot").exists()

    assert outputs[0] == outputs[1]
    assert before == {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in before}


def test_rejects_conflicts_without_publishing_partial_output(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    first = _root(tmp_path / "first", result=_rowlog("first"))
    second = _root(tmp_path / "second", result=_rowlog("second"))
    template = tmp_path / "template.json"
    template.write_text(json.dumps(_template(repo)) + "\n")
    output, metadata = tmp_path / "assembled", tmp_path / "metadata.json"

    with pytest.raises(AssemblyError, match="conflicting KVT artifact"):
        assemble(roots=[first, second], output_root=output, metadata_template=template,
                 metadata_output=metadata, repo_root=repo)
    assert not output.exists()
    assert not metadata.exists()
    assert not list(tmp_path.glob(".assembled.assembling-*"))


def test_rejects_torn_rowlog_without_publishing(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    root = _root(tmp_path / "root", result=b'{"header":{"format":"result"}}')
    template = tmp_path / "template.json"
    template.write_text(json.dumps(_template(repo)) + "\n")
    output, metadata = tmp_path / "assembled", tmp_path / "metadata.json"

    with pytest.raises(AssemblyError, match="incomplete KVT RowLog"):
        assemble(roots=[root], output_root=output, metadata_template=template,
                 metadata_output=metadata, repo_root=repo)
    assert not output.exists()
    assert not metadata.exists()


def test_rejects_missing_metadata_artifact_without_publishing(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    root = _root(tmp_path / "root")
    value = _template(repo)
    value["task_pins"] = {"deveval": "data/missing.json"}
    template = tmp_path / "template.json"
    template.write_text(json.dumps(value) + "\n")
    output, metadata = tmp_path / "assembled", tmp_path / "metadata.json"

    with pytest.raises(AssemblyError, match="missing artifact"):
        assemble(roots=[root], output_root=output, metadata_template=template,
                 metadata_output=metadata, repo_root=repo)
    assert not output.exists()
    assert not metadata.exists()


def test_rejects_existing_destinations(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    root = _root(tmp_path / "root")
    template = tmp_path / "template.json"
    template.write_text(json.dumps(_template(repo)) + "\n")
    output = tmp_path / "assembled"
    output.mkdir()
    with pytest.raises(AssemblyError, match="already exists"):
        assemble(roots=[root], output_root=output, metadata_template=template,
                 metadata_output=tmp_path / "metadata.json", repo_root=repo)


def test_external_maps_are_declared_but_never_copied_or_opened(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    root = _root(tmp_path / "root")
    value = _template(repo)
    inventory = tmp_path / "external.json"
    _externalize(value, root, inventory)
    template = tmp_path / "template.json"
    template.write_text(json.dumps(value) + "\n")
    output, metadata_path = tmp_path / "assembled", tmp_path / "metadata.json"

    assemble(roots=[root], output_root=output, metadata_template=template,
             metadata_output=metadata_path, repo_root=repo, external_inventory=inventory)

    metadata = json.loads(metadata_path.read_text())
    for arm in MAP_ARMS:
        artifact = metadata["maps"][arm]["artifact"]
        assert artifact["external"] == "preverified"
        assert not (output / artifact["path"]).exists()
        assert (output / metadata["maps"][arm]["record"]["path"]).is_file()


def test_external_maps_fail_closed_on_inventory_mismatch(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    root = _root(tmp_path / "root")
    value = _template(repo)
    inventory = tmp_path / "external.json"
    _externalize(value, root, inventory)
    value["maps"][MAP_ARMS[0]]["artifact"]["bytes"] += 1  # type: ignore[index,operator]
    template = tmp_path / "template.json"
    template.write_text(json.dumps(value) + "\n")

    with pytest.raises(AssemblyError, match="exactly match external inventory"):
        assemble(roots=[root], output_root=tmp_path / "assembled", metadata_template=template,
                 metadata_output=tmp_path / "metadata.json", repo_root=repo, external_inventory=inventory)
    assert not (tmp_path / "assembled").exists()
