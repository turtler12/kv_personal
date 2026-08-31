from __future__ import annotations

import ast
import importlib.util
import inspect
import json
import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace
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

SCORER_PATH = (
    Path(__file__).parents[2]
    / "kv-transfer"
    / "ultravox_audio"
    / "score_prospective_voicebench.py"
)
scorer_spec = importlib.util.spec_from_file_location(
    "score_prospective_voicebench", SCORER_PATH
)
assert scorer_spec is not None and scorer_spec.loader is not None
scorer = importlib.util.module_from_spec(scorer_spec)
sys.modules[scorer_spec.name] = scorer
scorer_spec.loader.exec_module(scorer)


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
    mmsu = prospective.diagnostic_score("mmsu", "The answer is C.", {"reference": "C"})
    bbh = prospective.diagnostic_score("bbh", "  YES\n", {"reference": "yes"})
    ifeval = prospective.diagnostic_score("ifeval", "anything", {})

    assert mmsu["status"] == "diagnostic_only" and mmsu["success"] is True
    expected = {
        "status": "awaiting_official_postrun_scorer",
        "metric": None,
        "success": None,
        "limitation": "acceptance requires the hash-pinned official VoiceBench scorer",
    }
    assert bbh == expected
    assert ifeval == expected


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


def test_8b_to_1b_requires_exact_frozen_candidate_and_promotion(tmp_path: Path) -> None:
    base = [
        "--manifest", str(tmp_path / "manifest.json"),
        "--data-root", str(tmp_path / "data"),
        "--profile", "8b-to-1b",
        "run", "--execute-final", runner.EXECUTION_CONFIRMATION,
        "--manifest-sha256", "0" * 64,
        "--mapper", str(tmp_path / "mapper.safetensors"),
        "--mapper-sha256", runner.CAMPAIGNS["8b-to-1b"]["mapper_sha256"],
        "--output-dir", str(tmp_path / "output"),
    ]
    with pytest.raises(SystemExit):
        runner.parse_args(base)
    with pytest.raises(SystemExit):
        runner.parse_args([
            *base[:base.index("--mapper-sha256") + 1], "f" * 64,
            *base[base.index("--mapper-sha256") + 2:],
            "--promotion-record", str(tmp_path / "promotion.json"),
            "--promotion-record-sha256", "1" * 64,
        ])


def test_8b_to_1b_promotion_record_pins_models_arms_and_candidate(tmp_path: Path) -> None:
    campaign = runner.CAMPAIGNS["8b-to-1b"]
    mapper_hash = campaign["mapper_sha256"]
    payload = {
        "schema_version": runner.PROMOTION_SCHEMA,
        "status": "promoted",
        "profile": "8b-to-1b",
        "arms": list(campaign["arms"]),
        "models": {
            role: {"model": values[0], "revision": values[1]}
            for role, values in (("source", campaign["source"]), ("target", campaign["target"]))
        },
        "mapper_sha256": mapper_hash,
        "residual_sha256": None,
    }
    path = tmp_path / "promotion.json"
    path.write_text(json.dumps(payload, sort_keys=True))
    args = SimpleNamespace(
        promotion_record=path,
        promotion_record_sha256=prospective.sha256_file(path),
        profile="8b-to-1b",
        mapper_sha256=mapper_hash,
        residual_sha256=None,
    )
    assert runner._load_promotion(args, campaign)["sha256"] == prospective.sha256_file(path)
    payload["arms"] = ["native8", "native1", "wrong"]
    path.write_text(json.dumps(payload, sort_keys=True))
    args.promotion_record_sha256 = prospective.sha256_file(path)
    with pytest.raises(ValueError, match="does not exactly authorize"):
        runner._load_promotion(args, campaign)


def _residual_metadata(profile: str, mapper_digest: str = "mapper-digest") -> dict[str, Any]:
    campaign = runner.CAMPAIGNS[profile]
    layers, heads, head_dim = campaign["residual_geometry"]
    return {
        "format_version": "real-kv-residual-rollout-checkpoint-v5",
        "step": 7,
        "base_mode": "ridge",
        "feature_mode": "base",
        "mapper_digest": mapper_digest,
        "architecture": {
            "kind": "mlp",
            "layers": layers,
            "heads": heads,
            "head_dim": head_dim,
            "rank": 8,
        },
        "residual_scale": 1.0,
        "objective": "full_vocab_ce",
        "source_teacher_pin": f"{campaign['source'][0]}@{campaign['source'][1]}",
        "target_decoder_pin": f"{campaign['target'][0]}@{campaign['target'][1]}",
        "training_config": {"profile": profile},
    }


def _install_residual_loader(
    monkeypatch: pytest.MonkeyPatch, metadata: dict[str, Any]
) -> dict[str, Any]:
    from router.research.real_kv_transfer import residual_rollout

    observed: dict[str, Any] = {}

    def load(path: Path, **kwargs: Any) -> tuple[str, dict[str, Any]]:
        observed.update({"path": path, **kwargs})
        return "residual", metadata

    monkeypatch.setattr(residual_rollout, "load_residual_for_inference", load)
    return observed


@pytest.mark.parametrize("profile", ("70b-to-8b", "8b-to-1b"))
def test_residual_loader_dispatches_locked_profile_and_preserves_metadata(
    profile: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    metadata = _residual_metadata(profile)
    observed = _install_residual_loader(monkeypatch, metadata)
    fake_torch = SimpleNamespace(bfloat16="bfloat16")
    checkpoint = tmp_path / "checkpoint.pt"

    residual, loaded_metadata = runner._load_residual(
        checkpoint,
        torch=fake_torch,
        device="cuda:1",
        mapper_digest="mapper-digest",
        campaign=runner.CAMPAIGNS[profile],
    )

    assert residual == "residual"
    assert loaded_metadata is metadata
    assert observed == {
        "path": checkpoint,
        "torch": fake_torch,
        "device": "cuda:1",
        "dtype": "bfloat16",
        "base_mode": "ridge",
        "mapper_digest": "mapper-digest",
    }


@pytest.mark.parametrize("profile", ("70b-to-8b", "8b-to-1b"))
def test_residual_loader_rejects_cross_profile_checkpoint(
    profile: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    other = "8b-to-1b" if profile == "70b-to-8b" else "70b-to-8b"
    _install_residual_loader(monkeypatch, _residual_metadata(other))

    with pytest.raises(ValueError, match="source teacher pin"):
        runner._load_residual(
            tmp_path / "cross-profile.pt",
            torch=SimpleNamespace(bfloat16="bfloat16"),
            device="cuda:1",
            mapper_digest="mapper-digest",
            campaign=runner.CAMPAIGNS[profile],
        )


@pytest.mark.parametrize(
    ("mutation", "message"),
    (
        (("mapper_digest",), "mapper digest"),
        (("source_teacher_pin",), "source teacher pin"),
        (("target_decoder_pin",), "target decoder pin"),
        (("architecture", "layers"), "target geometry"),
        (("architecture", "heads"), "target geometry"),
        (("architecture", "head_dim"), "target geometry"),
        (("feature_mode",), "deployable residual feature modes"),
    ),
)
def test_residual_loader_rejects_mutated_profile_contract(
    mutation: tuple[str, ...],
    message: str,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    metadata = _residual_metadata("8b-to-1b")
    if len(mutation) == 1:
        metadata[mutation[0]] = "wrong"
    else:
        metadata[mutation[0]][mutation[1]] += 1
    _install_residual_loader(monkeypatch, metadata)

    with pytest.raises(ValueError, match=message):
        runner._load_residual(
            tmp_path / "mutated.pt",
            torch=SimpleNamespace(bfloat16="bfloat16"),
            device="cuda:1",
            mapper_digest="mapper-digest",
            campaign=runner.CAMPAIGNS["8b-to-1b"],
        )


def test_run_final_dispatches_profile_before_any_prospective_row_access() -> None:
    tree = ast.parse(textwrap.dedent(inspect.getsource(runner.run_final)))
    campaign_assignments = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "campaign" for target in node.targets)
        and isinstance(node.value, ast.Subscript)
        and isinstance(node.value.value, ast.Name)
        and node.value.value.id == "CAMPAIGNS"
    ]
    calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)]
    residual_calls = [
        node
        for node in calls
        if isinstance(node.func, ast.Name) and node.func.id == "_load_residual"
    ]
    row_calls = [
        node
        for node in calls
        if isinstance(node.func, ast.Name) and node.func.id == "read_selected_row"
    ]

    assert runner.PROSPECTIVE_RESIDUAL_PROFILE_SCHEMA == (
        "ultravox-prospective-residual-profiles/v1"
    )
    assert len(campaign_assignments) == len(residual_calls) == len(row_calls) == 1
    assert any(
        keyword.arg == "campaign"
        and isinstance(keyword.value, ast.Name)
        and keyword.value.id == "campaign"
        for keyword in residual_calls[0].keywords
    )
    assert campaign_assignments[0].lineno < residual_calls[0].lineno < row_calls[0].lineno


def test_prospective_evaluator_installs_autoawq_transformers_alias(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from transformers import activations, modeling_utils

    monkeypatch.delattr(activations, "PytorchGELUTanh", raising=False)
    monkeypatch.setattr(modeling_utils, "caching_allocator_warmup", lambda: "warm")

    runner.install_awq_transformers_compatibility()

    assert activations.PytorchGELUTanh is activations.GELUTanh


def test_prospective_evaluator_ignores_only_bnb_absmax_allocator_mismatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from transformers import modeling_utils

    def broken_warmup(*_: Any, **__: Any) -> None:
        raise AttributeError(
            "Parameter language_model.model.layers.0.self_attn.q_proj.weight.absmax "
            "not found in model"
        )

    monkeypatch.setattr(modeling_utils, "caching_allocator_warmup", broken_warmup)
    runner.install_awq_transformers_compatibility()

    assert modeling_utils.caching_allocator_warmup(object(), {}) is None
    assert getattr(modeling_utils.caching_allocator_warmup, "_ultravox_absmax_compat")


def test_prospective_evaluator_does_not_hide_other_allocator_failures(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from transformers import modeling_utils

    def broken_warmup(*_: Any, **__: Any) -> None:
        raise AttributeError("Parameter lm_head.weight not found in model")

    monkeypatch.setattr(modeling_utils, "caching_allocator_warmup", broken_warmup)
    runner.install_awq_transformers_compatibility()

    with pytest.raises(AttributeError, match="lm_head.weight"):
        modeling_utils.caching_allocator_warmup(object(), {})


def test_voicebench_audio_is_resampled_to_processor_rate() -> None:
    np = pytest.importorskip("numpy")
    pytest.importorskip("librosa")
    audio = np.sin(np.linspace(0, 100, 48_000, dtype=np.float32))
    processor = SimpleNamespace(
        audio_processor=SimpleNamespace(
            feature_extractor=SimpleNamespace(sampling_rate=16_000)
        )
    )

    assert runner._processor_sampling_rate(processor) == 16_000
    resampled = runner._resample_audio(audio, source_rate=48_000, target_rate=16_000)

    assert resampled.dtype == np.float32
    assert resampled.shape == (16_000,)
    assert np.isfinite(resampled).all()


def test_partial_resume_requires_exact_nonempty_manifest_prefix(tmp_path: Path) -> None:
    output = tmp_path / "partial"
    output.mkdir()
    metadata = {
        "schema_version": runner.SCHEMA_VERSION,
        "manifest": {"sha256": "a" * 64},
        "candidate": {"mapper_sha256": "b" * 64, "residual_sha256": "c" * 64},
        "contract": {
            "profile": "70b-to-8b",
            "source_quantization": "nf4",
            "forced_throughput_tokens": 128,
        },
        "models": {"source": {"revision": "source"}, "target": {"revision": "target"}},
    }
    (output / "RUN.json").write_text(json.dumps(metadata))
    rows = [
        SimpleNamespace(identity=f"mmsu/file:{index}", selection_sha256=str(index) * 64)
        for index in range(3)
    ]
    persisted = [
        {"identity": row.identity, "selection_sha256": row.selection_sha256}
        for row in rows[:2]
    ]
    (output / "rows.jsonl").write_text(
        "".join(json.dumps(record) + "\n" for record in persisted)
    )

    observed_metadata, observed_rows = runner._load_partial_prefix(
        output,
        sample=SimpleNamespace(rows=rows),
        expected_metadata=metadata,
    )

    assert observed_metadata == metadata
    assert observed_rows == persisted

    persisted[1]["selection_sha256"] = "f" * 64
    (output / "rows.jsonl").write_text(
        "".join(json.dumps(record) + "\n" for record in persisted)
    )
    with pytest.raises(ValueError, match="exact manifest prefix"):
        runner._load_partial_prefix(
            output,
            sample=SimpleNamespace(rows=rows),
            expected_metadata=metadata,
        )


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


def _generated_rows(arms: tuple[str, ...] = scorer.ARMS) -> list[dict[str, Any]]:
    rows = []
    for subset in prospective.SUBSETS:
        for index in range(prospective.ROWS_PER_SUBSET):
            metadata: dict[str, Any] = {"prompt": f"{subset} prompt {index}"}
            output = "A" if subset == "mmsu" else "yes"
            if subset == "mmsu":
                metadata["reference"] = "A"
            elif subset == "bbh":
                metadata.update({"reference": "yes", "id": "sports_understanding"})
            else:
                metadata.update(
                    {
                        "key": index,
                        "instruction_id_list": ["synthetic:instruction"],
                        "kwargs": [{}],
                    }
                )
                output = "followed"
            rows.append(
                {
                    "identity": f"{subset}/synthetic.parquet:{index}",
                    "subset": subset,
                    "row": metadata,
                    "arms": {
                        arm: {"quality": {"output": output}}
                        for arm in arms
                    },
                }
            )
    return rows


def test_official_8b_to_1b_acceptance_uses_native1_comparator(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    campaign = scorer.CAMPAIGNS["8b-to-1b"]
    rows = _generated_rows(campaign["arms"])
    result = {
        "manifest": {"sha256": "0" * 64},
        "rows_jsonl_sha256": "1" * 64,
        "candidate": {
            "mapper_sha256": campaign["mapper_sha256"],
            "mapper_digest": "synthetic",
            "residual_sha256": None,
        },
    }
    monkeypatch.setattr(scorer, "_runtime_packages", _runtime_versions)
    artifact = scorer.build_score_artifact(
        result, rows, _fake_evaluators(), campaign=campaign
    )
    assert artifact["contract"] == {
        "arms": ["native8", "native1", "transferred8to1"],
        "native_target_arm": "native1",
        "transfer_arm": "transferred8to1",
    }
    assert "paired_delta_transferred8to1_vs_native1" in artifact["acceptance"]


class _FakeMCQ:
    def extract_answer(self, response: str) -> str | None:
        return response if response in {"A", "B", "C", "D"} else None

    def evaluate(self, data: list[dict[str, Any]]) -> dict[str, float]:
        predictions = []
        for item in data:
            prediction = self.extract_answer(item["response"])
            predictions.append(prediction or scorer.random.choice(["A", "B", "C", "D"]))
        return {
            "acc": 100.0
            * sum(prediction == item["reference"] for prediction, item in zip(predictions, data))
            / len(data),
            "fail": 100.0 * sum(prediction is None for prediction in predictions) / len(data),
        }


class _FakeBBH:
    def extract_answer(self, response: str, _: str) -> int:
        return 1 if response == "yes" else 0

    def evaluate(self, data: list[dict[str, Any]]) -> dict[str, float]:
        correct = sum(
            self.extract_answer(item["response"], item["id"]) == 1 for item in data
        )
        return {"acc": 100.0 * correct / len(data)}


class _FakeIFEval:
    def evaluate(self, _: list[dict[str, Any]]) -> dict[str, float]:
        return {
            "strict-prompt": 1.0,
            "strict-instruction": 1.0,
            "loose-prompt": 1.0,
            "loose-instruction": 1.0,
            "final": 1.0,
        }


def _fake_evaluators() -> dict[str, Any]:
    def read_inputs(data: list[dict[str, Any]]) -> list[SimpleNamespace]:
        return [SimpleNamespace(prompt=item["prompt"]) for item in data]

    def read_responses(data: list[dict[str, Any]]) -> dict[str, str]:
        return {item["prompt"]: item["response"] for item in data}

    def evaluate_instruction(
        item: SimpleNamespace, responses: dict[str, str]
    ) -> SimpleNamespace:
        followed = responses[item.prompt] == "followed"
        return SimpleNamespace(
            follow_all_instructions=followed,
            follow_instruction_list=[followed],
        )

    return {
        "mmsu": _FakeMCQ(),
        "bbh": _FakeBBH(),
        "ifeval": _FakeIFEval(),
        "ifeval_read_inputs": read_inputs,
        "ifeval_read_responses": read_responses,
        "ifeval_strict": evaluate_instruction,
        "ifeval_loose": evaluate_instruction,
    }


def _runtime_versions() -> dict[str, str]:
    return {
        "python": "3.11-test",
        "numpy": "test",
        "loguru": "test",
        "absl-py": "test",
        "immutabledict": "test",
        "langdetect": "test",
        "nltk": "test",
    }


def test_postrun_official_scorer_builds_valid_identity_bound_artifact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rows = _generated_rows()
    result = {
        "manifest": {"sha256": "a" * 64},
        "rows_jsonl_sha256": "b" * 64,
        "candidate": {
            "mapper_sha256": "c" * 64,
            "mapper_digest": "d" * 64,
            "residual_sha256": None,
        },
    }
    monkeypatch.setattr(scorer, "_runtime_packages", _runtime_versions)

    artifact = scorer.build_score_artifact(result, rows, _fake_evaluators())
    path = tmp_path / "official-scores.json"
    path.write_text(json.dumps(artifact, sort_keys=True))
    validated = prospective.load_official_score_artifact(
        path,
        expected_sha256=prospective.sha256_file(path),
        manifest_sha256="a" * 64,
        rows_jsonl_sha256="b" * 64,
        generated_rows=rows,
    )

    assert artifact["acceptance"]["macro"]["transfer70to8"] == 1.0
    assert artifact["acceptance"]["acceptance_metric_available"] is True
    assert len(validated["rows"]) == 192
    assert all(
        arm["scoring_mode"].startswith("official_voicebench_")
        for row in validated["rows"]
        for arm in row["arms"].values()
    )


def test_official_score_artifact_rejects_response_or_evaluator_tampering(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rows = _generated_rows()
    result = {
        "manifest": {"sha256": "a" * 64},
        "rows_jsonl_sha256": "b" * 64,
        "candidate": {
            "mapper_sha256": "c" * 64,
            "mapper_digest": "d" * 64,
            "residual_sha256": None,
        },
    }
    monkeypatch.setattr(scorer, "_runtime_packages", _runtime_versions)
    artifact = scorer.build_score_artifact(result, rows, _fake_evaluators())
    artifact["rows"][0]["arms"]["native8"]["response_sha256"] = "0" * 64
    path = tmp_path / "tampered.json"
    path.write_text(json.dumps(artifact, sort_keys=True))

    with pytest.raises(ValueError, match="response hash mismatch"):
        prospective.load_official_score_artifact(
            path,
            expected_sha256=prospective.sha256_file(path),
            manifest_sha256="a" * 64,
            rows_jsonl_sha256="b" * 64,
            generated_rows=rows,
        )


def test_postrun_loader_rejects_candidate_provenance_mismatch(tmp_path: Path) -> None:
    rows = _generated_rows()
    result_dir = tmp_path / "result"
    result_dir.mkdir()
    rows_path = result_dir / "rows.jsonl"
    rows_path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    result = {
        "schema_version": scorer.RUN_SCHEMA,
        "status": "completed",
        "dataset": scorer.EXPECTED_DATASET,
        "models": scorer.EXPECTED_MODELS,
        "contract": {
            "selected_identities_only": True,
            "arms": list(scorer.ARMS),
        },
        "manifest": {"sha256": "a" * 64},
        "candidate": {"mapper_sha256": "c" * 64, "residual_sha256": None},
        "rows_jsonl_sha256": prospective.sha256_file(rows_path),
    }
    (result_dir / "RESULT.json").write_text(json.dumps(result))
    args = SimpleNamespace(
        result_dir=result_dir,
        expected_manifest_sha256="a" * 64,
        expected_mapper_sha256="e" * 64,
        expected_residual_sha256=None,
    )

    with pytest.raises(ValueError, match="promoted mapper"):
        scorer._load_completed_run(args)
