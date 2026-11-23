from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from campaigns.qwen38_flagship_hillclimb_20261122 import assemble_runpod_recovery as recovery
from campaigns.qwen38_flagship_hillclimb_20261122 import build_stripped_runpod_root as tool
from campaigns.qwen38_flagship_hillclimb_20261122.prepare_high_context_scoring import _result_relative


def _line(value: object) -> bytes:
    return (json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n").encode()


def _header(eval_id: str, arm: str, result_key: str) -> dict[str, object]:
    header: dict[str, object] = {"format": "kvt-result-v1", "eval_id": eval_id,
                                "arm_label": arm if arm != "native:receiver" else "native:qwen3.8-27b",
                                "result_key": result_key}
    if arm == "native:receiver":
        header["arm"] = {"kind": "native", "model": {"hf_id": "Qwen/Qwen3.8-27B"}}
    return header


def _fixture(tmp_path: Path) -> tuple[dict[str, Path], Path, dict[tuple[str, str], Path]]:
    roots = {name: tmp_path / name for name in recovery.ROOT_OWNERSHIP}
    tp2 = tmp_path / "tp2-bases"
    originals: dict[tuple[str, str], Path] = {}
    high_keys = {identity: result_key for identity, (result_key, _relative) in tool.HIGH_CONTEXT.items()}
    for index, (root_name, eval_id, arm) in enumerate(recovery.owned_cells()):
        result_key = high_keys.get((eval_id, arm), f"{index + 1:016x}")
        relative = _result_relative(eval_id, arm, result_key)
        base = roots[root_name] / relative
        base.parent.mkdir(parents=True, exist_ok=True)
        header = _header(eval_id, arm, result_key)
        base.write_bytes(_line({"header": header}) + _line({"rid": f"old-{index}|first", "id": "old", "pass": "first"}))
        shard = base.with_name(f"{base.stem}.shard2.jsonl")
        shard.write_bytes(_line({"header": {**header, "shard": 2}}) + _line({"rid": f"legacy-{index}|first", "id": "legacy", "pass": "first"}))
        score = base.parent / f"{base.stem}.scores" / "exact@v1.jsonl"
        score.parent.mkdir()
        score.write_bytes(_line({"header": {"format": "kvt-scores-v1", "result_key": result_key}}))
        originals[(eval_id, arm)] = base
        if (eval_id, arm) in tool.HIGH_CONTEXT:
            replacement = tp2 / relative
            replacement.parent.mkdir(parents=True, exist_ok=True)
            # DevEval LongBench2 is intentionally header-only, as emitted by the TP2 materializer.
            body = b"" if (eval_id == "parity_longbench2_200@off" and arm == "map:task_deveval_qwen38_frozen") else _line({"rid": f"tp2-base-{index}|first", "id": "historical", "pass": "first"})
            replacement.write_bytes(_line({"header": header}) + body)
    return roots, tp2, originals


def _build(roots: dict[str, Path], tp2: Path, destination: Path) -> dict[str, object]:
    return tool.build(root_a=roots["A"], root_b=roots["B"], root_c=roots["C"],
                      tp2_base_root=tp2, destination=destination)


def _inventory(root: Path) -> dict[str, str]:
    return {path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in root.rglob("*") if path.is_file()}


def test_builds_exact_deterministic_stripped_root_and_preserves_other_companions(tmp_path: Path) -> None:
    roots, tp2, originals = _fixture(tmp_path)
    before = {name: _inventory(root) for name, root in {**roots, "tp2": tp2}.items()}
    reports = []
    for suffix in ("one", "two"):
        destination = tmp_path / f"base-{suffix}"
        report = _build(roots, tp2, destination)
        reports.append(report)
        assert report["owned_cells"] == 19
        assert report["replaced_high_context_cells"] == 6
        for cell in report["cells"]:
            identity = (cell["eval_id"], cell["arm"])
            base = destination / cell["canonical_result_relative"]
            assert base.is_file() and not base.is_symlink()
            if identity in tool.HIGH_CONTEXT:
                assert base.read_bytes() == (tp2 / cell["canonical_result_relative"]).read_bytes()
                assert not list(base.parent.glob(f"{base.stem}.shard*.jsonl"))
                assert not (base.parent / f"{base.stem}.scores").exists()
            else:
                original = originals[identity]
                assert base.read_bytes() == original.read_bytes()
                assert base.with_name(f"{base.stem}.shard2.jsonl").is_file()
                assert (base.parent / f"{base.stem}.scores" / "exact@v1.jsonl").is_file()
        dev = destination / tool.HIGH_CONTEXT[("parity_longbench2_200@off", "map:task_deveval_qwen38_frozen")][1]
        assert len(dev.read_bytes().splitlines()) == 1
    assert reports[0] == reports[1]
    assert before == {name: _inventory(root) for name, root in {**roots, "tp2": tp2}.items()}


def test_missing_high_context_recovery_cell_is_replaced_exclusively_from_tp2(tmp_path: Path) -> None:
    roots, tp2, _ = _fixture(tmp_path)
    identity = ("parity_longbench2_200@off", "map:task_deveval_qwen38_frozen")
    result_key, relative = tool.HIGH_CONTEXT[identity]
    legacy_base = roots["B"] / relative
    legacy_base.unlink()
    legacy_base.with_name(f"{result_key}.shard2.jsonl").unlink()
    (legacy_base.parent / f"{result_key}.scores" / "exact@v1.jsonl").unlink()
    (legacy_base.parent / f"{result_key}.scores").rmdir()

    destination = tmp_path / "destination"
    report = _build(roots, tp2, destination)

    cell = next(cell for cell in report["cells"] if (cell["eval_id"], cell["arm"]) == identity)
    assert cell["source"] == "tp2-base-only"
    assert (destination / relative).read_bytes() == (tp2 / relative).read_bytes()


@pytest.mark.parametrize("mutation,match", [
    ("extra_tp2", "exactly the six"),
    ("noncanonical", "non-canonical owned base path"),
    ("bad_result_key", "identity mismatch"),
    ("symlink", "symlink"),
])
def test_fails_closed_for_invalid_inventory_paths_headers_and_symlinks(tmp_path: Path, mutation: str, match: str) -> None:
    roots, tp2, _ = _fixture(tmp_path)
    if mutation == "extra_tp2":
        (tp2 / "results" / "extra.jsonl").write_bytes(_line({"header": {"result_key": "extra"}}))
    elif mutation == "noncanonical":
        root_name, eval_id, arm = next(cell for cell in recovery.owned_cells() if (cell[1], cell[2]) not in tool.HIGH_CONTEXT)
        result_key = next(path.stem for path in (roots[root_name] / "results").rglob("*.jsonl")
                          if ".shard" not in path.name and json.loads(path.read_text().splitlines()[0])["header"].get("eval_id") == eval_id)
        relative = _result_relative(eval_id, arm, result_key)
        source = roots[root_name] / relative
        target = roots[root_name] / "results" / "wrong" / source.name
        target.parent.mkdir(parents=True)
        source.rename(target)
        source.with_name(f"{source.stem}.shard2.jsonl").rename(target.with_name(f"{target.stem}.shard2.jsonl"))
        source.parent.joinpath(f"{source.stem}.scores").rename(target.parent / f"{target.stem}.scores")
    elif mutation == "bad_result_key":
        path = next(tp2.rglob("*.jsonl"))
        payload = json.loads(path.read_text().splitlines()[0])
        payload["header"]["result_key"] = "wrong"
        path.write_bytes(_line(payload) + b"".join(path.read_bytes().splitlines(keepends=True)[1:]))
    else:
        path = next(tp2.rglob("*.jsonl"))
        real = path.with_suffix(".real")
        path.rename(real)
        path.symlink_to(real)

    destination = tmp_path / "destination"
    with pytest.raises((tool.StrippedRootError, recovery.RecoveryAssemblyError), match=match):
        _build(roots, tp2, destination)
    assert not destination.exists()
