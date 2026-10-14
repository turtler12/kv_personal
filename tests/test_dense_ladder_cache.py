from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pytest
import torch

from dense_ladder.cache import (
    CacheLoader,
    TEACHER_ANSWER_NORMALIZER,
    TEACHER_MAX_NEW_TOKENS,
    cache_path,
    finalize_artifacts,
    normalize_teacher_answer,
    validate_complete,
)
from dense_ladder.data import PROMPT_PROTOCOL
from dense_ladder.registry import NODES
from dense_latent_replication.train import sha256, write_json


def _row(identifier: str) -> dict[str, str]:
    return {"id": identifier, "question": f"question-{identifier}"}


def _write_cache(root: Path, node: str, split: str, row: dict[str, str]) -> Path:
    path = cache_path(root, node, split, row)
    path.parent.mkdir(parents=True, exist_ok=True)
    tensor = torch.ones(1, 1, 2, 2)
    torch.save(
        {
            "id": row["id"],
            "node": node,
            "revision": NODES[node].revision,
            "row_sha256": hashlib.sha256(
                json.dumps(row, sort_keys=True).encode()
            ).hexdigest(),
            "content": ((tensor, tensor.clone()),),
        },
        path,
    )
    return path


def _finalized_hybrid(root: Path) -> tuple[str, dict[str, str], Path]:
    node = "H0.6"
    sample_sha = "a" * 64
    out = root / node
    out.mkdir(parents=True)
    provenance = {
        "schema": "dense-ladder-cache.v1",
        "node": node,
        "model_revision": NODES[node].revision,
        "sample_manifest_sha": sample_sha,
        "prompt_protocol": PROMPT_PROTOCOL,
        "teacher_answer_normalizer": TEACHER_ANSWER_NORMALIZER,
        "teacher_max_new_tokens": TEACHER_MAX_NEW_TOKENS,
    }
    write_json(out / "manifest.json", provenance)
    rows = {split: _row(split) for split in ("phase1", "phase2", "eval")}
    for split, row in rows.items():
        _write_cache(root, node, split, row)
    traces = out / "traces.jsonl"
    traces.write_text(json.dumps({"id": "teacher", "trace_ids": [1, 2]}) + "\n")
    ledger_sha = finalize_artifacts(root, node)
    write_json(
        out / "complete.json",
        {**provenance, "teacher_count": 1, "artifacts_sha256": ledger_sha},
    )
    return sample_sha, rows, traces


def test_finalized_ledger_binds_cache_and_trace_artifacts(tmp_path: Path) -> None:
    sample_sha, rows, traces = _finalized_hybrid(tmp_path)
    receipt = validate_complete(tmp_path, "H0.6", sample_sha)
    ledger_path = tmp_path / "H0.6" / "artifacts.json"
    ledger = json.loads(ledger_path.read_text())
    assert receipt["artifacts_sha256"] == sha256(ledger_path)
    assert set(ledger["artifacts"]) == {
        f"{split}/{cache_path(tmp_path, 'H0.6', split, row).name}"
        for split, row in rows.items()
    } | {"traces.jsonl"}
    assert ledger["artifacts"]["traces.jsonl"] == sha256(traces)


def test_loader_lazily_detects_cache_mutation(tmp_path: Path) -> None:
    sample_sha, rows, _traces = _finalized_hybrid(tmp_path)
    validate_complete(tmp_path, "H0.6", sample_sha)
    loader = CacheLoader(tmp_path, "H0.6", "eval")
    assert loader(rows["eval"])["id"] == "eval"

    path = cache_path(tmp_path, "H0.6", "eval", rows["eval"])
    old_stat = path.stat()
    item = torch.load(path, map_location="cpu", weights_only=True)
    item["content"][0][0].add_(1)
    torch.save(item, path)
    os.utime(path, ns=(old_stat.st_atime_ns, max(path.stat().st_mtime_ns, old_stat.st_mtime_ns + 1)))
    with pytest.raises(ValueError, match="artifact hash mismatch"):
        loader(rows["eval"])


def test_validate_complete_eagerly_checks_teacher_trace(tmp_path: Path) -> None:
    sample_sha, _rows, traces = _finalized_hybrid(tmp_path)
    traces.write_text(traces.read_text() + json.dumps({"id": "tampered"}) + "\n")
    with pytest.raises(ValueError, match="teacher trace artifact hash mismatch"):
        validate_complete(tmp_path, "H0.6", sample_sha)


def test_partial_capture_must_explicitly_disable_ledger_requirement(tmp_path: Path) -> None:
    node = "B0.6"
    row = _row("eval")
    _write_cache(tmp_path, node, "eval", row)
    with pytest.raises(ValueError, match="artifact ledger is missing"):
        CacheLoader(tmp_path, node, "eval")
    assert CacheLoader(tmp_path, node, "eval", require_ledger=False)(row)["id"] == "eval"


@pytest.mark.parametrize(
    ("text", "gold", "accepted"),
    [
        ("Reasoning.\nAnswer: <answer>C</answer>", "C", "Reasoning.\nAnswer: C"),
        (
            "Reasoning.\nAnswer: <answer>B. Air pollution is produced.</answer>",
            "B",
            "Reasoning.\nAnswer: B. Air pollution is produced.",
        ),
        ("Reasoning.\nAnswer: <answer>A</answer>", "B", None),
        ("Answer: <answer>B</answer>\nMore reasoning.", "B", None),
        ("Reasoning.\nAnswer: <answer>B</answer", "B", None),
    ],
)
def test_teacher_answer_normalizer_is_terminal_and_score_gated(
    text: str, gold: str, accepted: str | None
) -> None:
    row = {"task": "arc_challenge", "gold_answer": gold}
    assert normalize_teacher_answer(text, row) == accepted


def test_teacher_answer_normalizer_preserves_raw_correct_output() -> None:
    text = "Reasoning.\nAnswer: B"
    row = {"task": "arc_challenge", "gold_answer": "B"}
    assert normalize_teacher_answer(text, row) == text
