"""A weights step is done only when every shard its safetensors index names is in the snapshot."""

from __future__ import annotations

import json
from pathlib import Path

import kvt.pipeline.steps as steps


def test_partial_snapshot_is_not_done(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    snap = tmp_path / "snap"
    snap.mkdir()
    (snap / "model.safetensors.index.json").write_text(json.dumps(
        {"weight_map": {"a": "model-00001-of-00002.safetensors", "b": "model-00002-of-00002.safetensors"}}))
    (snap / "model-00001-of-00002.safetensors").write_bytes(b"x")
    monkeypatch.setattr(steps, "fetch_weights", lambda spec, local_only=False: snap)
    body = steps.WeightsBody(spec=None)   # type: ignore[arg-type]
    assert steps.missing_shards(snap) == ["model-00002-of-00002.safetensors"] and not body.done()
    (snap / "model-00002-of-00002.safetensors").write_bytes(b"x")
    assert body.done()
    assert steps.missing_shards(tmp_path) == []   # no index (one-file model): nothing to check
