from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import pytest

from router.research.real_kv_transfer import prospective_voicebench as prospective


SCRIPT_PATH = (
    Path(__file__).parents[2]
    / "kv-transfer"
    / "ultravox_audio"
    / "evaluate_prospective_voicebench.py"
)
spec = importlib.util.spec_from_file_location("evaluate_prospective_voicebench", SCRIPT_PATH)
assert spec is not None and spec.loader is not None
runner = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = runner
spec.loader.exec_module(runner)


def _write_synthetic_parquet(root: Path, subset: str, rows: int = 70) -> Path:
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")

    audio = [{"bytes": f"synthetic-{index}".encode(), "path": None} for index in range(rows)]
    common: dict[str, Any] = {
        "audio": audio,
        "prompt": [f"synthetic prompt {index}" for index in range(rows)],
    }
    if subset == "mmsu":
        common.update(
            {
                "reference": ["A"] * rows,
                "question_id": list(range(rows)),
            }
        )
    elif subset == "bbh":
        common.update(
            {
                "reference": ["yes"] * rows,
                "id": [f"task-{index}" for index in range(rows)],
            }
        )
    else:
        common.update(
            {
                "key": list(range(rows)),
                "instruction_id_list": [["synthetic:instruction"]] * rows,
                "kwargs": [[{"keyword": "synthetic"}]] * rows,
            }
        )
    path = root / subset / "test-00000-of-00001.parquet"
    path.parent.mkdir(parents=True)
    pq.write_table(pa.Table.from_pydict(common), path, row_group_size=8)
    return path


def _manifest(data_root: Path) -> dict[str, Any]:
    subsets = {}
    for subset in prospective.SUBSETS:
        path = _write_synthetic_parquet(data_root, subset)
        relative = path.relative_to(data_root).as_posix()
        row_count = 70
        identities = [f"{relative}:{index}" for index in range(row_count)]
        selected = sorted(
            (
                {
                    "identity": identity,
                    "selection_sha256": prospective.selection_sha256(subset, identity),
                }
                for identity in identities
            ),
            key=lambda row: (row["selection_sha256"], row["identity"]),
        )[: prospective.ROWS_PER_SUBSET]
        subsets[subset] = {
            "available_rows": row_count,
            "selected_rows": selected,
            "files": [
                {
                    "path": relative,
                    "bytes": path.stat().st_size,
                    "rows": row_count,
                    "sha256": prospective.sha256_file(path),
                }
            ],
        }
    return {
        "schema_version": prospective.MANIFEST_SCHEMA,
        "materialized_at_utc": "2026-08-31T07:00:00+00:00",
        "content_opened": False,
        "metadata_only": True,
        "dataset_id": prospective.DATASET_ID,
        "dataset_revision": prospective.DATASET_REVISION,
        "selection_prefix": prospective.SELECTION_PREFIX,
        "rows_per_subset": prospective.ROWS_PER_SUBSET,
        "subsets": subsets,
    }


def _write_manifest(tmp_path: Path) -> tuple[Path, Path, dict[str, Any]]:
    data_root = tmp_path / "data"
    payload = _manifest(data_root)
    manifest = tmp_path / "frozen.json"
    manifest.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    return manifest, data_root, payload


def test_manifest_recomputes_selection_and_metadata_audit_uses_synthetic_files(
    tmp_path: Path,
) -> None:
    manifest, data_root, _ = _write_manifest(tmp_path)

    sample = prospective.load_frozen_sample(manifest)
    audit = prospective.audit_dataset_metadata(sample, data_root)

    assert len(sample.rows) == 192
    assert audit["metadata_only"] is True
    assert audit["selected_by_subset"] == {"mmsu": 64, "bbh": 64, "ifeval": 64}
    assert set(audit["schemas"]) == {
        "mmsu/test-00000-of-00001.parquet",
        "bbh/test-00000-of-00001.parquet",
        "ifeval/test-00000-of-00001.parquet",
    }


def test_metadata_audit_never_reads_parquet_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pq = pytest.importorskip("pyarrow.parquet")
    manifest, data_root, _ = _write_manifest(tmp_path)
    sample = prospective.load_frozen_sample(manifest)
    real_parquet_file = pq.ParquetFile

    class MetadataOnlyParquetFile:
        def __init__(self, path: Path) -> None:
            self._delegate = real_parquet_file(path)

        @property
        def metadata(self) -> Any:
            return self._delegate.metadata

        @property
        def schema_arrow(self) -> Any:
            return self._delegate.schema_arrow

        def read_row_group(self, *_: Any, **__: Any) -> Any:
            raise AssertionError("metadata audit attempted to read row content")

    monkeypatch.setattr(pq, "ParquetFile", MetadataOnlyParquetFile)

    audit = prospective.audit_dataset_metadata(sample, data_root)

    assert audit["metadata_only"] is True


def test_selected_row_reader_returns_only_requested_synthetic_identity(
    tmp_path: Path,
) -> None:
    manifest, data_root, _ = _write_manifest(tmp_path)
    sample = prospective.load_frozen_sample(manifest)
    row = sample.rows_for("mmsu")[17]

    record = prospective.read_selected_row(data_root, row)

    assert record["question_id"] == row.offset
    assert record["prompt"] == f"synthetic prompt {row.offset}"


def test_manifest_rejects_validly_hashed_but_nonselected_identity(tmp_path: Path) -> None:
    manifest, _, payload = _write_manifest(tmp_path)
    rows = payload["subsets"]["bbh"]["selected_rows"]
    selected_identities = {row["identity"] for row in rows}
    replacement = next(
        f"bbh/test-00000-of-00001.parquet:{index}"
        for index in range(70)
        if f"bbh/test-00000-of-00001.parquet:{index}" not in selected_identities
    )
    rows[-1] = {
        "identity": replacement,
        "selection_sha256": prospective.selection_sha256("bbh", replacement),
    }
    manifest.write_text(json.dumps(payload))

    with pytest.raises(ValueError, match="not the frozen deterministic selection"):
        prospective.load_frozen_sample(manifest)


def test_manifest_rejects_path_traversal_before_dataset_access(tmp_path: Path) -> None:
    manifest, _, payload = _write_manifest(tmp_path)
    payload["subsets"]["mmsu"]["files"][0]["path"] = "mmsu/../secret.parquet"
    manifest.write_text(json.dumps(payload))

    with pytest.raises(ValueError, match="unsafe or out-of-subset"):
        prospective.load_frozen_sample(manifest)


def test_metadata_audit_rejects_extra_parquet_file(tmp_path: Path) -> None:
    manifest, data_root, _ = _write_manifest(tmp_path)
    sample = prospective.load_frozen_sample(manifest)
    (data_root / "mmsu" / "unexpected.parquet").write_bytes(b"not parquet")

    with pytest.raises(ValueError, match="dataset file set mismatch"):
        prospective.audit_dataset_metadata(sample, data_root)


def test_scoring_is_explicitly_incomplete_across_tasks() -> None:
    mmsu = prospective.provisional_score("mmsu", "The answer is C.", {"reference": "C"})
    bbh = prospective.provisional_score("bbh", "  YES\n", {"reference": "yes"})
    ifeval = prospective.provisional_score("ifeval", "anything", {})

    assert mmsu["status"] == "scored" and mmsu["success"] is True
    assert bbh["status"] == "provisional" and bbh["success"] is True
    assert ifeval == {
        "status": "unscored",
        "metric": None,
        "success": None,
        "limitation": "official IFEval instruction registry is not integrated",
    }


def test_run_cli_requires_literal_open_once_confirmation(tmp_path: Path) -> None:
    base = [
        "--manifest",
        str(tmp_path / "manifest.json"),
        "--data-root",
        str(tmp_path / "data"),
        "run",
        "--execute-final",
        "yes",
        "--manifest-sha256",
        "0" * 64,
        "--mapper",
        str(tmp_path / "mapper.safetensors"),
        "--mapper-sha256",
        "1" * 64,
        "--output-dir",
        str(tmp_path / "output"),
    ]
    with pytest.raises(SystemExit):
        runner.parse_args(base)


def test_task_prompts_are_subset_specific_and_audio_only() -> None:
    class Tokenizer:
        def apply_chat_template(self, turns: Any, **_: Any) -> str:
            return json.dumps(turns)

    prompts = {
        subset: runner.task_prompt(Tokenizer(), subset)
        for subset in prospective.SUBSETS
    }
    assert len(set(prompts.values())) == 3
    assert all("<|audio|>" in prompt for prompt in prompts.values())
    assert all("synthetic prompt" not in prompt for prompt in prompts.values())


def test_mapper_source_base_residual_uses_transferred_mapper_features(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from router.research.real_kv_transfer import residual_rollout

    calls: dict[str, Any] = {}

    def feature_builder(cache: Any, **kwargs: Any) -> tuple[str, ...]:
        calls["feature_cache"] = cache
        calls["feature_kwargs"] = kwargs
        return ("features",)

    def apply(cache: Any, residual: Any, **kwargs: Any) -> tuple[str, ...]:
        calls["apply_cache"] = cache
        calls["residual"] = residual
        calls["apply_kwargs"] = kwargs
        return ("candidate",)

    monkeypatch.setattr(residual_rollout, "_residual_feature_cache", feature_builder)
    monkeypatch.setattr(residual_rollout, "apply_residual", apply)
    mapped = ("mapped",)
    transferred = ("source",)

    result = runner._apply_residual(
        mapped,
        "residual",
        feature_mode="mapper_source_base",
        transferred_source=transferred,
        mapper="mapper",
        positions="positions",
        source_rope="source-rope",
        target_rope="target-rope",
    )

    assert result == ("candidate",)
    assert calls["feature_kwargs"]["source_cache"] == transferred
    assert calls["feature_kwargs"]["artifact"] == "mapper"
    assert calls["apply_kwargs"]["feature_cache"] == ("features",)
