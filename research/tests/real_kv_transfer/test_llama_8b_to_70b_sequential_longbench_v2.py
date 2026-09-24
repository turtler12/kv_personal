from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from research.router.research.real_kv_transfer import (
    llama_8b_to_70b_sequential_longbench_v2 as runner,
)


def _config(
    cases_sha: str = "cases-sha",
    *,
    selected_token_fraction: float | None = None,
    category_selected_token_fractions: dict[str, float] | None = None,
    block_size: int = 2,
    selected_token_budget: int = 2,
) -> dict[str, object]:
    return runner.build_method_config(
        cases_sha256=cases_sha,
        block_size=block_size,
        selected_token_budget=selected_token_budget,
        category_selector_max_tokens=None,
        selected_token_fraction=selected_token_fraction,
        min_selected_token_budget=0,
        raw_head=1,
        raw_tail=0,
        attention_layer_count=1,
        prefill_chunk_size=4,
        attention_query_chunk_size=2,
        block_halo=0,
        selector_query_tail_tokens=0,
        selection_mode="mean",
        hybrid_lexical_weight=0.5,
        source_logit_weight=0.25,
        category_source_logit_weights=None,
        category_selection_modes=None,
        pilot_limit=None,
        case_ids=None,
        source_nf4=False,
        source_max_memory=None,
        category_selected_token_fractions=category_selected_token_fractions,
    )


def _case() -> dict[str, object]:
    return {
        "id": "case-1",
        "category": "Single-Document QA",
        "length_bucket": "short",
        "expected_answer": "A",
        "source_token_count": 5,
        "target_token_count": 5,
        "prefix": "ignored",
        "probe": " ",
    }


def _native_row(
    *,
    case: dict[str, object] | None = None,
    document: list[int] | None = None,
    query: list[int] | None = None,
) -> dict[str, object]:
    case = case or _case()
    document = document or [10, 11, 12, 13]
    query = query or [20]
    return runner._make_row(
        case=case,
        variant="target_native",
        prediction="A",
        choice_logits={"A": 4.0, "B": 1.0, "C": 0.0, "D": -1.0},
        ttft_ms=12.0,
        phase_timings_ms={
            "target_full_document_prefill": 10.0,
            "target_identical_query_and_choice_logits": 2.0,
        },
        document_ids=document,
        query_ids=query,
        selected_positions=(),
        selected_block_starts=(),
        selected_block_scores=(),
        mapper_sha256=None,
        selection_mode="mean",
        hybrid_lexical_weight=0.5,
        prefill_chunk_size=4,
        attention_query_chunk_size=2,
        effective_selected_token_budget=2,
        cache_mode="sparse_exact",
        block_halo=0,
        pre_halo_selected_token_count=0,
        selector_max_token_cap=2,
        selector_query_tail_tokens=0,
        source_selector_prefix_token_count=4,
        source_selector_query_token_count=1,
        source_logit_weight=0.25,
    )


def _case_two() -> dict[str, object]:
    return {
        **_case(),
        "id": "case-2",
        "category": "Code Repository Understanding",
    }


def test_compose_candidate_ttft_uses_both_nonresident_stages() -> None:
    assert runner.compose_candidate_ttft(
        {"source_prefill": 10.0, "selection": 2.5},
        {"selected_target_native_prefill": 7.0, "query": 1.5},
    ) == pytest.approx(21.0)
    with pytest.raises(ValueError, match="non-negative"):
        runner.compose_candidate_ttft({"source": -1.0}, {})


def test_source_device_map_tracks_configured_cuda_budgets() -> None:
    assert runner._source_device_map(None) == {"": "cuda:0"}
    assert runner._source_device_map({"1": "40GiB"}) == {"": "cuda:1"}
    assert runner._source_device_map({"0": "20GiB", "1": "20GiB"}) == "auto"


def test_category_selected_token_fraction_overrides_global_fraction() -> None:
    config = _config(
        selected_token_fraction=0.25,
        category_selected_token_fractions={"Single-Document QA": 0.40},
        block_size=10,
        selected_token_budget=100,
    )
    runner.validate_method_config(config)
    assert config["category_selected_token_fractions"] == {
        "Single-Document QA": 0.4
    }
    assert runner.selected_token_fraction_for_category(
        "Single-Document QA",
        selected_token_fraction=0.25,
        category_fractions={"Single-Document QA": 0.40},
    ) == pytest.approx(0.40)
    assert runner.effective_selected_token_budget(
        document_token_count=100,
        block_size=10,
        selected_token_budget=100,
        selected_token_fraction=runner.selected_token_fraction_for_category(
            "Single-Document QA",
            selected_token_fraction=0.25,
            category_fractions={"Single-Document QA": 0.40},
        ),
        min_selected_token_budget=0,
    ) == 40
    assert runner.selected_token_fraction_for_category(
        "Code Repository Understanding",
        selected_token_fraction=0.25,
        category_fractions={"Single-Document QA": 0.40},
    ) == pytest.approx(0.25)


@pytest.mark.parametrize(
    "raw",
    [
        '{"Unknown": 0.4}',
        '{"Single-Document QA": 0}',
        '{"Single-Document QA": 1.1}',
        '{"Single-Document QA": "0.4"}',
    ],
)
def test_category_selected_token_fraction_parser_rejects_invalid_values(
    raw: str,
) -> None:
    with pytest.raises(argparse.ArgumentTypeError):
        runner.parse_category_selected_token_fractions(raw)


def test_record_policy_rejects_tampered_category_fraction() -> None:
    config = _config(
        selected_token_fraction=0.25,
        category_selected_token_fractions={"Single-Document QA": 0.40},
        block_size=10,
        selected_token_budget=100,
    )
    record = {
        "selector_max_token_cap": 100,
        "effective_selected_token_budget": 40,
        "selected_token_fraction": 0.25,
        "selection_mode": "mean",
        "source_logit_weight": 0.25,
        "configured_attention_query_chunk_size": 2,
        "effective_attention_query_chunk_size": 2,
    }
    with pytest.raises(ValueError, match="selected token fraction"):
        runner._validate_record_policy(record, _case(), 100, config)


def test_source_artifact_identity_and_selection_tampering_fail_closed() -> None:
    config = _config()
    identity = runner.build_source_run_identity(
        cases_sha256="cases-sha",
        config=config,
        torch_version="2",
        transformers_version="4",
    )
    artifact = {
        "schema_version": runner.SOURCE_SCHEMA_VERSION,
        "complete": True,
        "cases_file": {"sha256": "cases-sha"},
        "method_config": config,
        "run_identity": identity,
        "case_ids": ["case-1"],
        "records": [{"case_id": "case-1"}],
    }
    runner.validate_source_artifact(
        artifact,
        cases_sha256="cases-sha",
        config=config,
        case_ids=["case-1"],
    )
    artifact["run_identity"] = identity | {"method_config_sha256": "tampered"}
    with pytest.raises(ValueError, match="config changed"):
        runner.validate_source_artifact(
            artifact,
            cases_sha256="cases-sha",
            config=config,
            case_ids=["case-1"],
        )

    changed_config = _config(
        selected_token_fraction=0.25,
        category_selected_token_fractions={"Single-Document QA": 0.40},
    )
    artifact["run_identity"] = identity
    with pytest.raises(ValueError, match="method configuration changed"):
        runner.validate_source_artifact(
            artifact,
            cases_sha256="cases-sha",
            config=changed_config,
            case_ids=["case-1"],
        )

    document = [10, 11, 12, 13]
    record = {
        "case_id": "case-1",
        "document_token_sha256": runner.token_ids_sha256(document),
        "query_token_sha256": runner.token_ids_sha256([20]),
        "selected_token_positions": [1, 1],
        "selected_position_sha256": runner.token_ids_sha256([1, 1]),
        "selected_token_sha256": runner.token_ids_sha256([11, 11]),
        "post_halo_selected_token_count": 2,
    }
    with pytest.raises(ValueError, match="duplicates"):
        runner._validate_source_record(record, document, [20])


def test_target_rows_match_single_process_sparse_exact_semantics(monkeypatch) -> None:
    case = _case()
    document = [10, 11, 12, 13]
    query = [20]
    config = _config()
    source_phase = {
        "source_full_document_prefill": 4.0,
        "source_query_attention_scoring": 3.0,
        "saliency_selection_and_materialization": 1.0,
    }
    record = {
        "case_id": "case-1",
        "document_token_sha256": runner.token_ids_sha256(document),
        "query_token_sha256": runner.token_ids_sha256(query),
        "selected_token_positions": [0, 2],
        "selected_position_sha256": runner.token_ids_sha256([0, 2]),
        "selected_token_sha256": runner.token_ids_sha256([10, 12]),
        "selected_block_starts": [0],
        "selected_block_scores": [0.8],
        "pre_halo_selected_token_count": 2,
        "post_halo_selected_token_count": 2,
        "selector_max_token_cap": 2,
        "effective_selected_token_budget": 2,
        "selection_mode": "mean",
        "source_logit_weight": 0.25,
        "source_choice_logits": {"A": 4.0, "B": 1.0, "C": 0.0, "D": -1.0},
        "source_selector_prefix_token_count": 4,
        "source_selector_query_token_count": 1,
        "configured_attention_query_chunk_size": 2,
        "effective_attention_query_chunk_size": 2,
        "source_phase_timings_ms": source_phase,
        "source_phase_total_ms": 8.0,
        "source_peak_cuda_allocated_bytes": {"cuda:0": 100},
    }
    model = SimpleNamespace(
        config=SimpleNamespace(max_position_embeddings=100), eval=lambda: None
    )
    monkeypatch.setattr(
        runner, "_case_tokens", lambda _case, _tokenizer: (None, document, query)
    )
    monkeypatch.setattr(runner, "_choice_token_ids", lambda _tokenizer: [1, 2, 3, 4])
    monkeypatch.setattr(
        runner,
        "_prefill_cache_chunked",
        lambda *_args, **_kwargs: SimpleNamespace(past_key_values="native"),
    )
    monkeypatch.setattr(
        runner,
        "prefill_selected_at_original_positions",
        lambda *_args, **_kwargs: SimpleNamespace(past_key_values="compact"),
    )
    monkeypatch.setattr(
        runner,
        "_state_with_first_token",
        lambda *_args, **_kwargs: ("native", None, None),
    )
    monkeypatch.setattr(
        runner,
        "_state_with_split_positions",
        lambda *_args, **_kwargs: ("candidate", None, None),
    )
    monkeypatch.setattr(
        runner,
        "_argmax_choice",
        lambda logits, _ids: (
            "A",
            (
                {"A": 5.0, "B": 1.0, "C": 0.0, "D": -1.0}
                if logits == "native"
                else {"A": 3.0, "B": 2.0, "C": 0.0, "D": -1.0}
            ),
        ),
    )
    timings = iter([10.0, 2.0, 6.0, 1.0])
    monkeypatch.setattr(
        runner, "_timed", lambda _torch, operation: (operation(), next(timings))
    )
    monkeypatch.setattr(runner, "reset_cuda_peak_allocated", lambda _torch: ())
    monkeypatch.setattr(
        runner, "read_cuda_peak_allocated", lambda _torch, _devices: {"cuda:0": 50}
    )

    rows = runner.run_target_cases(
        cases=[case],
        source_records=[record],
        target_model=model,
        target_tokenizer=object(),
        config=config,
    )
    native, candidate = rows
    assert native["ttft_ms"] == pytest.approx(12.0)
    assert candidate["ttft_ms"] == pytest.approx(15.0)
    assert candidate["selected_token_positions"] == [0, 2]
    assert candidate["choice_logits"] == {
        "A": 3.0,
        "B": 2.0,
        "C": 0.0,
        "D": -1.0,
    }
    assert candidate["source_choice_logits"] == record["source_choice_logits"]
    assert candidate["candidate_cache_token_count"] == 2
    assert candidate["query_original_position_start"] == 4
    assert candidate["query_cache_position_start"] == 2
    assert candidate["configured_attention_query_chunk_size"] == 2
    assert candidate["effective_attention_query_chunk_size"] == 2
    assert set(candidate["phase_timings_ms"]) == {
        *source_phase,
        "selected_target_native_prefill",
        "target_identical_query_and_choice_logits",
    }


@pytest.mark.parametrize(
    ("prefix_tokens", "configured_max", "expected"),
    [
        (14_000, 16, 16),
        (25_000, 16, 16),
        (25_001, 16, 15),
        (40_000, 16, 10),
        (100_000, 16, 4),
        (400_001, 16, 1),
        (14_000, 4, 4),
    ],
)
def test_effective_attention_query_chunk_size_is_deterministic(
    prefix_tokens: int, configured_max: int, expected: int
) -> None:
    assert (
        runner.effective_attention_query_chunk_size(
            prefix_token_count=prefix_tokens,
            configured_max_chunk_size=configured_max,
        )
        == expected
    )


def test_adaptive_query_chunk_preserves_source_selection_semantics(monkeypatch) -> None:
    import torch

    case = _case()
    document = [10, 11, 12, 13]
    query = [20]
    observed_chunks: list[int] = []
    monkeypatch.setattr(
        runner,
        "_case_tokens",
        lambda _case, _tokenizer: (None, document, query),
    )
    monkeypatch.setattr(runner, "_choice_token_ids", lambda _tokenizer: [1, 2, 3, 4])
    monkeypatch.setattr(
        runner,
        "_prefill_cache_chunked",
        lambda *_args, **_kwargs: SimpleNamespace(past_key_values="prefix"),
    )

    def score(*args, **_kwargs):
        observed_chunks.append(args[5])
        return [0.1, 0.9, 0.2, 0.3], "source-logits"

    monkeypatch.setattr(runner, "_score_prefix_attention_query_chunked", score)
    monkeypatch.setattr(
        runner,
        "_argmax_choice",
        lambda _logits, _ids: (
            "B",
            {"A": 1.0, "B": 4.0, "C": 0.0, "D": -1.0},
        ),
    )
    monkeypatch.setattr(runner, "_timed", lambda _torch, operation: (operation(), 1.0))
    monkeypatch.setattr(runner, "reset_cuda_peak_allocated", lambda _torch: ())
    monkeypatch.setattr(
        runner, "read_cuda_peak_allocated", lambda _torch, _devices: {"cuda:0": 1}
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    model = SimpleNamespace(eval=lambda: None)

    records = []
    for configured_max in (2, 16):
        config = _config()
        config["attention_query_chunk_size"] = configured_max
        records.append(
            runner.run_source_cases(
                cases=[case],
                source_model=model,
                source_tokenizer=object(),
                target_tokenizer=object(),
                config=config,
            )[0]
        )

    assert observed_chunks == [2, 16]
    for key in (
        "selected_token_positions",
        "selected_block_starts",
        "selected_block_scores",
        "source_choice_logits",
    ):
        assert records[0][key] == records[1][key]
    assert records[0]["configured_attention_query_chunk_size"] == 2
    assert records[0]["effective_attention_query_chunk_size"] == 2
    assert records[1]["configured_attention_query_chunk_size"] == 16
    assert records[1]["effective_attention_query_chunk_size"] == 16


def test_source_record_rejects_tampered_effective_attention_chunk() -> None:
    config = _config()
    record = {
        "selector_max_token_cap": 2,
        "effective_selected_token_budget": 2,
        "selection_mode": "mean",
        "source_logit_weight": 0.25,
        "configured_attention_query_chunk_size": 2,
        "effective_attention_query_chunk_size": 1,
        "selected_block_starts": [0],
        "selected_block_scores": [1.0],
        "pre_halo_selected_token_count": 2,
        "post_halo_selected_token_count": 2,
    }
    with pytest.raises(ValueError, match="effective attention chunk"):
        runner._validate_record_policy(record, _case(), 4, config)


def test_source_stage_never_requests_target_model(monkeypatch, tmp_path: Path) -> None:
    cases_path = tmp_path / "cases.jsonl"
    cases_path.write_text("{}\n", encoding="utf-8")
    cases_sha = runner.sha256_file(cases_path)
    config = _config(cases_sha)
    config["source_max_memory"] = {"0": "20GiB", "1": "20GiB"}
    monkeypatch.setattr(
        runner, "_selected_cases", lambda *_args: ([_case()], [_case()])
    )
    loaded: list[tuple[str, object, object]] = []
    monkeypatch.setattr(
        runner,
        "_load_model",
        lambda model_id, *_args, **kwargs: (
            loaded.append(
                (model_id, kwargs.get("device_map"), kwargs.get("max_memory"))
            )
            or object()
        ),
    )
    monkeypatch.setattr(runner, "run_source_cases", lambda **_kwargs: [])
    fake_tokenizer = SimpleNamespace(from_pretrained=lambda *_args, **_kwargs: object())
    fake_transformers = SimpleNamespace(
        __version__="test", AutoTokenizer=fake_tokenizer
    )
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)

    runner.run_source_stage(
        cases_path=cases_path,
        output_path=tmp_path / "source.json",
        config=config,
        resume=False,
    )
    assert loaded == [(runner.SOURCE_MODEL_ID, "auto", {0: "20GiB", 1: "20GiB"})]
    assert all(model_id != runner.TARGET_MODEL_ID for model_id, _, _ in loaded)


def test_target_stage_never_requests_source_model(monkeypatch, tmp_path: Path) -> None:
    cases_path = tmp_path / "cases.jsonl"
    cases_path.write_text("{}\n", encoding="utf-8")
    cases_sha = runner.sha256_file(cases_path)
    config = _config(cases_sha)
    case = _case()
    identity = runner.build_source_run_identity(
        cases_sha256=cases_sha,
        config=config,
        torch_version="test",
        transformers_version="test",
    )
    source_path = tmp_path / "source.json"
    source_path.write_text(
        json.dumps(
            {
                "schema_version": runner.SOURCE_SCHEMA_VERSION,
                "complete": True,
                "cases_file": {"sha256": cases_sha},
                "method_config": config,
                "run_identity": identity,
                "case_ids": ["case-1"],
                "records": [{"case_id": "case-1"}],
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(runner, "_selected_cases", lambda *_args: ([case], [case]))
    loaded: list[str] = []
    fake_model = SimpleNamespace(hf_device_map={"a": "cuda:0", "b": "cuda:1"})
    monkeypatch.setattr(
        runner,
        "_load_model",
        lambda model_id, *_args, **_kwargs: loaded.append(model_id) or fake_model,
    )
    monkeypatch.setattr(runner, "_target_cuda_shards", lambda _model: {0, 1})
    monkeypatch.setattr(runner, "run_target_cases", lambda **_kwargs: [])
    fake_tokenizer = SimpleNamespace(from_pretrained=lambda *_args, **_kwargs: object())
    fake_transformers = SimpleNamespace(
        __version__="test", AutoTokenizer=fake_tokenizer
    )
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)

    runner.run_target_stage(
        cases_path=cases_path,
        source_artifact_path=source_path,
        output_path=tmp_path / "target.json",
        target_max_memory={0: "1GiB", 1: "1GiB"},
        resume=False,
    )
    assert loaded == [runner.TARGET_MODEL_ID]
    assert runner.SOURCE_MODEL_ID not in loaded


def test_reused_native_rows_fail_closed_on_identity_and_token_hashes(
    monkeypatch,
) -> None:
    config = _config()
    identity = runner.build_native_baseline_identity(
        cases_sha256="cases-sha",
        case_ids=["case-1"],
        prefill_chunk_size=4,
        target_max_memory={0: "1GiB", 1: "2GiB"},
        torch_version="2",
        transformers_version="4",
    )
    artifact = {
        "schema_version": runner.SCHEMA_VERSION,
        "cases_file": {"sha256": "cases-sha"},
        "case_ids": ["case-1"],
        "run_identity": {
            "cases_sha256": "cases-sha",
            "target": identity["target"],
            "runtime": identity["runtime"],
        },
        # Deliberately different candidate policy: it must not affect native reuse.
        "repair_config": config | {"selected_token_budget": 999},
        "rows": [_native_row()],
    }
    monkeypatch.setattr(
        runner, "_case_tokens", lambda _case, _tokenizer: (None, [10, 11, 12, 13], [20])
    )
    assert (
        runner.load_reused_native_rows(
            artifact,
            expected_identity=identity,
            cases=[_case()],
            target_tokenizer=object(),
        )
        == artifact["rows"]
    )

    wrong_model = json.loads(json.dumps(artifact))
    wrong_model["run_identity"]["target"]["revision"] = "changed"
    with pytest.raises(ValueError, match="execution identity"):
        runner.load_reused_native_rows(
            wrong_model,
            expected_identity=identity,
            cases=[_case()],
            target_tokenizer=object(),
        )

    wrong_hash = json.loads(json.dumps(artifact))
    wrong_hash["rows"][0]["document_token_sha256"] = "changed"
    with pytest.raises(ValueError, match="document token hash"):
        runner.load_reused_native_rows(
            wrong_hash,
            expected_identity=identity,
            cases=[_case()],
            target_tokenizer=object(),
        )


def test_reused_native_rows_accept_ordered_superset_and_only_return_requested(
    monkeypatch,
) -> None:
    cases = [_case(), _case_two()]
    identity = runner.build_native_baseline_identity(
        cases_sha256="cases-sha",
        case_ids=["case-1"],
        prefill_chunk_size=4,
        target_max_memory={0: "1GiB", 1: "2GiB"},
        torch_version="2",
        transformers_version="4",
    )
    prior_identity = identity | {"case_ids": ["case-1", "case-2"]}
    artifact = {
        "schema_version": runner.SCHEMA_VERSION,
        "cases_file": {"sha256": "cases-sha"},
        "case_ids": ["case-1", "case-2"],
        "native_baseline_identity": prior_identity,
        "rows": [_native_row(), _native_row(case=_case_two())],
    }
    monkeypatch.setattr(
        runner, "_case_tokens", lambda _case, _tokenizer: (None, [10, 11, 12, 13], [20])
    )
    reused = runner.load_reused_native_rows(
        artifact,
        expected_identity=identity,
        cases=cases,
        target_tokenizer=object(),
        requested_case_ids=["case-1"],
    )
    assert [(row["case_id"], row["variant"]) for row in reused] == [
        ("case-1", "target_native")
    ]


def test_reused_native_rows_reject_reordered_missing_and_foreign_rows(
    monkeypatch,
) -> None:
    cases = [_case(), _case_two()]
    identity = runner.build_native_baseline_identity(
        cases_sha256="cases-sha",
        case_ids=["case-1", "case-2"],
        prefill_chunk_size=4,
        target_max_memory={0: "1GiB", 1: "2GiB"},
        torch_version="2",
        transformers_version="4",
    )
    monkeypatch.setattr(
        runner, "_case_tokens", lambda _case, _tokenizer: (None, [10, 11, 12, 13], [20])
    )

    reordered_identity = identity | {"case_ids": ["case-2", "case-1"]}
    reordered = {
        "schema_version": runner.SCHEMA_VERSION,
        "cases_file": {"sha256": "cases-sha"},
        "case_ids": ["case-2", "case-1"],
        "native_baseline_identity": reordered_identity,
        "rows": [_native_row(case=_case_two()), _native_row()],
    }
    with pytest.raises(ValueError, match="reordered"):
        runner.load_reused_native_rows(
            reordered,
            expected_identity=identity,
            cases=cases,
            target_tokenizer=object(),
        )

    missing = {
        "schema_version": runner.SCHEMA_VERSION,
        "cases_file": {"sha256": "cases-sha"},
        "case_ids": ["case-1", "case-2"],
        "native_baseline_identity": identity,
        "rows": [_native_row()],
    }
    with pytest.raises(ValueError, match="missing requested native rows"):
        runner.load_reused_native_rows(
            missing,
            expected_identity=identity,
            cases=cases,
            target_tokenizer=object(),
        )

    foreign_case = {**_case(), "id": "case-foreign"}
    foreign = {
        **missing,
        "rows": [
            _native_row(),
            _native_row(case=_case_two()),
            _native_row(case=foreign_case),
        ],
    }
    with pytest.raises(ValueError, match="foreign to artifact identity"):
        runner.load_reused_native_rows(
            foreign,
            expected_identity=identity,
            cases=cases,
            target_tokenizer=object(),
        )


def test_target_stage_reuses_native_rows_but_runs_fresh_candidate(
    monkeypatch, tmp_path: Path
) -> None:
    import torch

    cases_path = tmp_path / "cases.jsonl"
    cases_path.write_text("{}\n", encoding="utf-8")
    cases_sha = runner.sha256_file(cases_path)
    config = _config(cases_sha)
    case = _case()
    source_identity = runner.build_source_run_identity(
        cases_sha256=cases_sha,
        config=config,
        torch_version=str(torch.__version__),
        transformers_version="test",
    )
    source_path = tmp_path / "source.json"
    source_path.write_text(
        json.dumps(
            {
                "schema_version": runner.SOURCE_SCHEMA_VERSION,
                "complete": True,
                "cases_file": {"sha256": cases_sha},
                "method_config": config,
                "run_identity": source_identity,
                "case_ids": ["case-1"],
                "records": [{"case_id": "case-1"}],
            }
        ),
        encoding="utf-8",
    )
    target_memory = {0: "1GiB", 1: "1GiB"}
    baseline_identity = runner.build_native_baseline_identity(
        cases_sha256=cases_sha,
        case_ids=["case-1"],
        prefill_chunk_size=4,
        target_max_memory=target_memory,
        torch_version=str(torch.__version__),
        transformers_version="test",
    )
    reuse_path = tmp_path / "prior.json"
    reuse_path.write_text(
        json.dumps(
            {
                "schema_version": runner.SCHEMA_VERSION,
                "complete": False,
                "cases_file": {"sha256": cases_sha},
                "case_ids": ["case-1"],
                "run_identity": {
                    "cases_sha256": cases_sha,
                    "target": baseline_identity["target"],
                    "runtime": baseline_identity["runtime"],
                },
                "repair_config": config,
                "rows": [_native_row()],
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(runner, "_selected_cases", lambda *_args: ([case], [case]))
    monkeypatch.setattr(
        runner, "_case_tokens", lambda _case, _tokenizer: (None, [10, 11, 12, 13], [20])
    )
    fake_model = SimpleNamespace(hf_device_map={"a": "cuda:0", "b": "cuda:1"})
    monkeypatch.setattr(runner, "_load_model", lambda *_args, **_kwargs: fake_model)
    monkeypatch.setattr(runner, "_target_cuda_shards", lambda _model: {0, 1})
    observed: dict[str, object] = {}

    def fake_run_target_cases(**kwargs):
        observed["completed"] = kwargs["completed_rows"]
        # A newly produced candidate proves it was not imported from the baseline.
        return [
            *kwargs["completed_rows"],
            {"case_id": "case-1", "variant": "saliency_repaired_kv"},
        ]

    monkeypatch.setattr(runner, "run_target_cases", fake_run_target_cases)
    monkeypatch.setattr(runner, "score_rows", lambda *_args: {"fresh": True})
    fake_tokenizer = SimpleNamespace(from_pretrained=lambda *_args, **_kwargs: object())
    fake_transformers = SimpleNamespace(
        __version__="test", AutoTokenizer=fake_tokenizer
    )
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)

    result = runner.run_target_stage(
        cases_path=cases_path,
        source_artifact_path=source_path,
        output_path=tmp_path / "target.json",
        target_max_memory=target_memory,
        resume=False,
        reuse_native_from=reuse_path,
    )
    completed = observed["completed"]
    assert isinstance(completed, list)
    assert [(row["case_id"], row["variant"]) for row in completed] == [
        ("case-1", "target_native")
    ]
    assert result["native_baseline_reuse"]["reused_row_count"] == 1
    assert result["report"] == {"fresh": True}
