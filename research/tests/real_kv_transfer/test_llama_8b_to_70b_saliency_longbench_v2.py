from __future__ import annotations

import argparse
import math
from types import SimpleNamespace

import pytest

from research.router.research.real_kv_transfer import (
    llama_8b_to_70b_saliency_longbench_v2 as runner,
)
from research.router.research.real_kv_transfer.llama_8b_to_70b_saliency_longbench_v2 import (
    VARIANTS,
    _make_row,
    _prefill_cache_chunked,
    _state_with_split_positions,
    aggregate_query_attention_chunks,
    any_source_logit_weight_enabled,
    blend_choice_logprobs,
    build_run_identity,
    bm25_lexical_block_scores,
    build_parser,
    effective_selected_token_budget,
    expand_positions_with_halo,
    extend_selector_scores_with_zero_tail,
    parse_category_selector_max_tokens,
    parse_category_selection_modes,
    parse_category_source_logit_weights,
    parse_case_ids,
    normalized_category_source_logit_weights,
    robust_minmax_normalize,
    read_cuda_peak_allocated,
    reset_cuda_peak_allocated,
    score_prefix_with_query_attention_chunked,
    score_prefix_with_query_attention_coverage_chunked,
    score_prefix_with_query_attention_max_chunked,
    score_rows,
    select_pilot_cases,
    select_hybrid_lexical_attention_blocks,
    selector_max_tokens_for_category,
    selection_mode_for_category,
    source_logit_weight_for_category,
    split_selector_query_tail,
    validate_adaptive_budget_config,
    validate_category_selector_budgets,
    validate_category_selection_modes,
    validate_category_source_logit_weights,
    validate_candidate_selected_positions,
    validate_hybrid_lexical_weight,
    validate_selector_query_tail_config,
    validate_resume_artifact,
    validate_source_logit_weight,
    validate_source_logit_runtime,
)
from research.router.research.real_kv_transfer.longbench_v2 import CATEGORIES


def _cases() -> list[dict[str, object]]:
    return [
        {
            "id": f"case-{index:02d}",
            "category": CATEGORIES[index % len(CATEGORIES)],
            "prefix": (
                f"Instructions\n\nEvidence:\nevidence {index}"
                f"\n\nQuestion:\nquestion {index}?\n\n"
                "A. one\nB. two\nC. three\nD. four\n\nAnswer:"
            ),
            "probe": " ",
            "prompt_sha256": "hash",
            "expected_answer": "ABCD"[index % 4],
            "source_token_count": 100,
            "target_token_count": 100,
            "length_bucket": "short",
        }
        for index in range(60)
    ]


def test_score_rows_retains_saliency_repaired_kv_name_and_quality() -> None:
    cases = _cases()
    rows = []
    for index, case in enumerate(cases):
        expected = str(case["expected_answer"])
        for variant in VARIANTS:
            prediction = expected
            if variant == "saliency_repaired_kv" and index < 3:
                prediction = "B" if expected != "B" else "C"
            rows.append(
                {
                    "case_id": case["id"],
                    "variant": variant,
                    "prediction": prediction,
                    "ttft_ms": 100.0 if variant == "target_native" else 50.0,
                }
            )

    report = score_rows(cases, rows)
    assert set(report["variants"]) == {"target_native", "saliency_repaired_kv"}
    assert "attention_bridge" not in report["variants"]
    assert report["quality_retention"] == pytest.approx(0.95)
    assert report["ttft_speedup"] == pytest.approx(2.0)


def test_row_records_mapper_and_exact_repair_selection() -> None:
    case = _cases()[0]
    row = _make_row(
        case=case,
        variant="saliency_repaired_kv",
        prediction="A",
        choice_logits={"A": 4.0, "B": 3.0, "C": 2.0, "D": 1.0},
        ttft_ms=12.5,
        phase_timings_ms={"mapping_and_shard_transfer": 3.0},
        document_ids=[10, 11, 12, 13],
        query_ids=[20, 21],
        selected_positions=[0, 1],
        selected_block_starts=[0],
        selected_block_scores=[0.75],
        mapper_sha256="abc123",
        selection_mode="query_coverage",
        hybrid_lexical_weight=0.7,
        prefill_chunk_size=2048,
        attention_query_chunk_size=16,
        effective_selected_token_budget=1536,
        cache_mode="mapped_repair",
        block_halo=0,
        pre_halo_selected_token_count=2,
        selector_max_token_cap=4096,
        selector_query_tail_tokens=0,
        source_selector_prefix_token_count=4,
        source_selector_query_token_count=2,
    )
    assert row["mapped_document_token_count"] == 4
    assert row["exact_target_repair_token_count"] == 2
    assert row["selected_token_positions"] == [0, 1]
    assert row["mapper_sha256"] == "abc123"
    assert row["selection_mode"] == "query_coverage"
    assert row["hybrid_lexical_weight"] == pytest.approx(0.7)
    assert row["prefill_chunk_size"] == 2048
    assert row["attention_query_chunk_size"] == 16
    assert row["effective_selected_token_budget"] == 1536
    assert row["cache_mode"] == "mapped_repair"
    assert row["candidate_cache_token_count"] == 4
    assert row["full_mapped_cache_created"] is True
    assert row["pre_halo_selected_token_count"] == 2
    assert row["post_halo_selected_token_count"] == 2
    assert row["selector_query_tail_tokens"] == 0
    assert row["correct"] is True


def test_cli_exposes_mapper_repair_budget_layers_and_memory(tmp_path) -> None:
    args = build_parser().parse_args(
        [
            "--cases",
            str(tmp_path / "cases.jsonl"),
            "--mapper",
            str(tmp_path / "mapper.safetensors"),
            "--output",
            str(tmp_path / "out.json"),
            "--block-size",
            "32",
            "--selected-token-budget",
            "2048",
            "--selected-token-fraction",
            "0.15",
            "--category-selector-max-tokens",
            '{"Single-Document QA":1536}',
            "--min-selected-token-budget",
            "1536",
            "--raw-head",
            "64",
            "--raw-tail",
            "96",
            "--attention-layer-count",
            "6",
            "--prefill-chunk-size",
            "1024",
            "--attention-query-chunk-size",
            "8",
            "--block-halo",
            "16",
            "--selection-mode",
            "query_coverage",
            "--category-selection-mode",
            '{"Single-Document QA":"hybrid_lexical"}',
            "--hybrid-lexical-weight",
            "0.7",
            "--source-logit-weight",
            "0.25",
            "--category-source-logit-weight",
            '{"Single-Document QA":0.75,"Multi-Document QA":0.5}',
            "--pilot-limit",
            "3",
            "--source-nf4",
            "--source-max-memory",
            '{"0":"20GiB","cpu":"0GiB"}',
            "--target-max-memory",
            '{"0":"10GiB","1":"70GiB","cpu":"128GiB"}',
        ]
    )
    assert args.mapper.name == "mapper.safetensors"
    assert args.block_size == 32
    assert args.selected_token_budget == 2048
    assert args.selected_token_fraction == pytest.approx(0.15)
    assert args.category_selector_max_tokens == {"Single-Document QA": 1536}
    assert args.min_selected_token_budget == 1536
    assert args.raw_head == 64
    assert args.raw_tail == 96
    assert args.attention_layer_count == 6
    assert args.prefill_chunk_size == 1024
    assert args.attention_query_chunk_size == 8
    assert args.block_halo == 16
    assert args.selector_query_tail_tokens == 0
    assert args.cache_mode == "mapped_repair"
    assert args.selection_mode == "query_coverage"
    assert args.category_selection_mode == {
        "Single-Document QA": "hybrid_lexical"
    }
    assert args.hybrid_lexical_weight == pytest.approx(0.7)
    assert args.source_logit_weight == pytest.approx(0.25)
    assert args.category_source_logit_weight == {
        "Single-Document QA": 0.75,
        "Multi-Document QA": 0.5,
    }
    assert args.pilot_limit == 3
    assert args.source_nf4 is True
    assert args.source_max_memory == {0: "20GiB", "cpu": "0GiB"}
    assert args.target_max_memory[1] == "70GiB"


def test_source_nf4_is_optional_and_defaults_to_bf16(tmp_path) -> None:
    args = build_parser().parse_args(
        [
            "--cases",
            str(tmp_path / "cases.jsonl"),
            "--mapper",
            str(tmp_path / "mapper.safetensors"),
            "--output",
            str(tmp_path / "out.json"),
            "--selector-max-tokens",
            "3000",
        ]
    )
    assert args.source_nf4 is False
    assert args.source_max_memory is None
    assert args.selected_token_budget == 3000
    assert args.hybrid_lexical_weight == pytest.approx(0.5)
    assert args.source_logit_weight == pytest.approx(0.0)
    assert args.category_source_logit_weight is None

    disabled = build_parser().parse_args(
        [
            "--cases",
            str(tmp_path / "cases.jsonl"),
            "--mapper",
            str(tmp_path / "mapper.safetensors"),
            "--output",
            str(tmp_path / "out.json"),
            "--no-source-nf4",
        ]
    )
    assert disabled.source_nf4 is False


def test_sparse_exact_cli_does_not_require_mapper(tmp_path) -> None:
    args = build_parser().parse_args(
        [
            "--cases",
            str(tmp_path / "cases.jsonl"),
            "--output",
            str(tmp_path / "out.json"),
            "--cache-mode",
            "sparse_exact",
            "--case-ids",
            "case-03,case-01",
            "--selector-query-tail-tokens",
            "32",
            "--selection-mode",
            "hybrid_lexical",
        ]
    )
    assert args.cache_mode == "sparse_exact"
    assert args.mapper is None
    assert args.case_ids == ("case-03", "case-01")
    assert args.selector_query_tail_tokens == 32
    assert args.selection_mode == "hybrid_lexical"


def test_cli_accepts_query_max_selection_mode(tmp_path) -> None:
    args = build_parser().parse_args(
        [
            "--cases",
            str(tmp_path / "cases.jsonl"),
            "--output",
            str(tmp_path / "out.json"),
            "--cache-mode",
            "sparse_exact",
            "--selection-mode",
            "query_max",
            "--category-selection-mode",
            '{"Single-Document QA":"query_max"}',
        ]
    )
    assert args.selection_mode == "query_max"
    assert args.category_selection_mode == {"Single-Document QA": "query_max"}
    with pytest.raises(SystemExit):
        build_parser().parse_args(
            [
                "--cases",
                str(tmp_path / "cases.jsonl"),
                "--output",
                str(tmp_path / "out.json"),
                "--selection-mode",
                "not-a-mode",
            ]
        )


def test_sparse_exact_row_counts_only_compact_exact_cache() -> None:
    case = _cases()[0]
    row = _make_row(
        case=case,
        variant="saliency_repaired_kv",
        prediction="A",
        choice_logits={"A": 4.0, "B": 3.0, "C": 2.0, "D": 1.0},
        ttft_ms=8.0,
        phase_timings_ms={"selected_target_native_prefill": 2.0},
        document_ids=[10, 11, 12, 13],
        query_ids=[20],
        selected_positions=[0, 1],
        selected_block_starts=[0],
        selected_block_scores=[0.75],
        mapper_sha256=None,
        selection_mode="mean",
        hybrid_lexical_weight=0.5,
        prefill_chunk_size=2048,
        attention_query_chunk_size=16,
        effective_selected_token_budget=2,
        cache_mode="sparse_exact",
        block_halo=1,
        pre_halo_selected_token_count=1,
        selector_max_token_cap=2048,
        selector_query_tail_tokens=32,
        source_selector_prefix_token_count=100,
        source_selector_query_token_count=40,
        source_choice_logits={"A": 1.0, "B": 2.0, "C": 3.0, "D": 4.0},
        blended_choice_logprobs={
            "A": -0.1,
            "B": -0.2,
            "C": -0.3,
            "D": -0.4,
        },
        source_logit_weight=0.25,
        peak_cuda_allocated_bytes={"1": 456, "0": 123},
    )
    assert row["mapped_document_token_count"] == 0
    assert row["candidate_cache_token_count"] == 2
    assert row["full_mapped_cache_created"] is False
    assert row["mapper_sha256"] is None
    assert row["query_original_position_start"] == 4
    assert row["query_cache_position_start"] == 2
    assert row["block_halo"] == 1
    assert row["selector_query_tail_tokens"] == 32
    assert row["source_choice_logits"]["D"] == pytest.approx(4.0)
    assert row["blended_choice_logprobs"]["A"] == pytest.approx(-0.1)
    assert row["source_logit_weight"] == pytest.approx(0.25)
    assert row["peak_cuda_allocated_bytes"] == {"0": 123, "1": 456}


def test_pilot_limit_validates_full_freeze_then_selects_spread() -> None:
    cases = _cases()
    selected = select_pilot_cases(cases, 3)
    assert [case["id"] for case in selected] == [
        "case-00",
        "case-29",
        "case-59",
    ]
    with pytest.raises(ValueError, match="exactly 60"):
        select_pilot_cases(cases[:-1], 3)
    with pytest.raises(ValueError, match="between 1 and 60"):
        select_pilot_cases(cases, 0)


def test_case_id_filter_validates_full_freeze_and_preserves_frozen_order() -> None:
    cases = _cases()
    selected = select_pilot_cases(
        cases, None, ("case-40", "case-02", "case-19")
    )
    assert [case["id"] for case in selected] == [
        "case-02",
        "case-19",
        "case-40",
    ]
    with pytest.raises(ValueError, match="exactly 60"):
        select_pilot_cases(cases[:-1], None, ("unknown",))
    with pytest.raises(ValueError, match="unknown"):
        select_pilot_cases(cases, None, ("unknown",))
    with pytest.raises(ValueError, match="duplicates"):
        select_pilot_cases(cases, None, ("case-01", "case-01"))
    with pytest.raises(ValueError, match="non-empty"):
        select_pilot_cases(cases, None, ())
    with pytest.raises(ValueError, match="cannot be combined"):
        select_pilot_cases(cases, 2, ("case-01",))


def test_case_ids_csv_parser_rejects_empty_and_duplicate_values() -> None:
    assert parse_case_ids("case-03, case-01") == ("case-03", "case-01")
    with pytest.raises(argparse.ArgumentTypeError, match="non-empty"):
        parse_case_ids("")
    with pytest.raises(argparse.ArgumentTypeError, match="duplicates"):
        parse_case_ids("case-01,case-01")


def test_pilot_scoring_uses_selected_count() -> None:
    cases = _cases()[:2]
    rows = [
        {
            "case_id": case["id"],
            "variant": variant,
            "prediction": case["expected_answer"],
            "ttft_ms": 100.0 if variant == "target_native" else 50.0,
        }
        for case in cases
        for variant in VARIANTS
    ]
    report = score_rows(cases, rows)
    assert report["case_count"] == 2
    assert report["quality_retention"] == 1.0


def test_cuda_peak_helpers_reset_and_report_deterministically() -> None:
    class Cuda:
        def __init__(self) -> None:
            self.synchronized: list[int] = []
            self.reset: list[int] = []

        @staticmethod
        def is_available() -> bool:
            return True

        @staticmethod
        def device_count() -> int:
            return 3

        def synchronize(self, device: int) -> None:
            self.synchronized.append(device)

        def reset_peak_memory_stats(self, device: int) -> None:
            if device == 1:
                raise RuntimeError("device unavailable")
            self.reset.append(device)

        @staticmethod
        def max_memory_allocated(device: int) -> int:
            return {0: 300, 2: 100}[device]

    cuda = Cuda()
    fake_torch = SimpleNamespace(cuda=cuda)
    devices = reset_cuda_peak_allocated(fake_torch)
    assert devices == (0, 2)
    assert cuda.reset == [0, 2]
    assert read_cuda_peak_allocated(fake_torch, (2, 0, 2)) == {
        "0": 300,
        "2": 100,
    }


def test_cuda_peak_helpers_return_empty_without_cuda() -> None:
    cuda = SimpleNamespace(is_available=lambda: False)
    fake_torch = SimpleNamespace(cuda=cuda)
    assert reset_cuda_peak_allocated(fake_torch) == ()
    assert read_cuda_peak_allocated(fake_torch, ()) == {}


def test_prefill_cache_chunked_carries_cache_and_original_positions(
    monkeypatch,
) -> None:
    torch = pytest.importorskip("torch")
    calls: list[tuple[list[int], object, int]] = []

    def fake_prefill(model, ids, cache, *, position):
        del model
        tokens = [int(value) for value in ids[0].tolist()]
        calls.append((tokens, cache, position))
        prior = [] if cache is None else list(cache)
        return SimpleNamespace(past_key_values=tuple(prior + tokens))

    monkeypatch.setattr(runner, "_prefill_cache", fake_prefill)
    output = _prefill_cache_chunked(None, torch.tensor([[1, 2, 3, 4, 5]]), 2)
    assert [call[0] for call in calls] == [[1, 2], [3, 4], [5]]
    assert [call[2] for call in calls] == [0, 2, 4]
    assert calls[1][1] == (1, 2)
    assert output.past_key_values == (1, 2, 3, 4, 5)
    with pytest.raises(ValueError, match="positive"):
        _prefill_cache_chunked(None, torch.tensor([[1]]), 0)


def test_sparse_query_uses_original_rope_and_compact_cache_positions(
    monkeypatch,
) -> None:
    torch = pytest.importorskip("torch")
    observed: dict[str, object] = {}

    class Model:
        def __call__(self, **kwargs):
            observed.update(kwargs)
            logits = torch.tensor([[[0.0, 1.0, 2.0], [4.0, 3.0, 2.0]]])
            return SimpleNamespace(logits=logits, past_key_values="updated")

    monkeypatch.setattr(runner, "_model_input_device", lambda model: "cpu")
    logits, cache, token = _state_with_split_positions(
        Model(),
        torch.tensor([[7, 8]]),
        "compact-cache",
        original_position=100,
        compact_cache_position=3,
    )
    assert observed["past_key_values"] == "compact-cache"
    assert observed["cache_position"].tolist() == [3, 4]
    assert observed["position_ids"].tolist() == [[100, 101]]
    assert tuple(logits.shape) == (1, 3)
    assert cache == "updated"
    assert token == 0


def test_query_chunked_attention_is_chunk_size_invariant(monkeypatch) -> None:
    torch = pytest.importorskip("torch")

    class Attention:
        num_heads = 1
        head_dim = 2

        @staticmethod
        def q_proj(hidden):
            return hidden

    class Layer:
        self_attn = Attention()

    class Backbone:
        layers = [Layer()]

        def __init__(self):
            self.calls = 0

        def __call__(self, *, input_ids, past_key_values, **kwargs):
            del kwargs
            self.calls += 1
            hidden = torch.stack(
                (input_ids.float(), torch.ones_like(input_ids).float()), dim=-1
            )
            return SimpleNamespace(
                past_key_values=past_key_values,
                hidden_states=(hidden,),
                last_hidden_state=hidden,
            )

    class Rotary:
        def __init__(self, model):
            del model

        @staticmethod
        def apply_keys(query, positions, layer_index):
            del positions, layer_index
            return query

    head_inputs = []

    def lm_head(hidden):
        head_inputs.append(hidden.clone())
        return torch.tensor([[0.0, 1.0, 2.0, 3.0, 4.0]])

    model = SimpleNamespace(
        model=Backbone(),
        config=SimpleNamespace(num_attention_heads=1),
        lm_head=lm_head,
    )
    prefix_keys = torch.tensor([[[[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]]])
    prefix_values = torch.zeros_like(prefix_keys)
    prefix_cache = ((prefix_keys, prefix_values),)
    query_ids = torch.tensor([[1, 2, 3, 4]])
    monkeypatch.setattr(runner, "_model_input_device", lambda model: "cpu")
    monkeypatch.setattr(runner, "QwenRotaryAdapter", Rotary)

    mean_one = score_prefix_with_query_attention_chunked(
        model, query_ids, prefix_cache, 3, 1, 1
    )
    mean_all = score_prefix_with_query_attention_chunked(
        model, query_ids, prefix_cache, 3, 1, 4
    )
    coverage_one = score_prefix_with_query_attention_coverage_chunked(
        model, query_ids, prefix_cache, 3, 1, 1
    )
    coverage_all = score_prefix_with_query_attention_coverage_chunked(
        model, query_ids, prefix_cache, 3, 1, 4
    )
    max_one = score_prefix_with_query_attention_max_chunked(
        model, query_ids, prefix_cache, 3, 1, 1
    )
    max_all = score_prefix_with_query_attention_max_chunked(
        model, query_ids, prefix_cache, 3, 1, 4
    )
    assert mean_one == pytest.approx(mean_all)
    assert max_one == pytest.approx(max_all)
    assert max_one != pytest.approx(mean_one)
    assert len(coverage_one) == len(coverage_all)
    for actual, expected in zip(coverage_one, coverage_all, strict=True):
        assert actual == pytest.approx(expected)
    model.model.calls = 0
    scores_with_logits, source_logits = runner._score_prefix_attention_query_chunked(
        model,
        query_ids,
        prefix_cache,
        3,
        1,
        2,
        preserve_query_tokens=False,
        return_final_logits=True,
    )
    assert scores_with_logits == pytest.approx(mean_all)
    assert model.model.calls == 2
    assert len(head_inputs) == 1
    assert source_logits.tolist() == [[0.0, 1.0, 2.0, 3.0, 4.0]]


def test_query_attention_chunk_aggregation_max_differs_from_mean() -> None:
    chunks = [
        [[0.9, 0.1], [0.1, 0.8]],
        [[0.2, 0.2]],
    ]
    assert aggregate_query_attention_chunks(chunks, reduction="mean") == pytest.approx(
        [0.4, 1.1 / 3.0]
    )
    assert aggregate_query_attention_chunks(chunks, reduction="max") == pytest.approx(
        [0.9, 0.8]
    )
    split_differently = [[[0.9, 0.1]], [[0.1, 0.8], [0.2, 0.2]]]
    assert aggregate_query_attention_chunks(
        split_differently, reduction="max"
    ) == pytest.approx([0.9, 0.8])
    with pytest.raises(ValueError, match="mean.*max"):
        aggregate_query_attention_chunks(chunks, reduction="median")


def test_adaptive_budget_is_block_aligned_bounded_and_optional() -> None:
    assert effective_selected_token_budget(
        document_token_count=29_000,
        block_size=64,
        selected_token_budget=4096,
        selected_token_fraction=0.15,
        min_selected_token_budget=1536,
    ) == 4096
    assert effective_selected_token_budget(
        document_token_count=10_000,
        block_size=64,
        selected_token_budget=4096,
        selected_token_fraction=0.15,
        min_selected_token_budget=1536,
    ) == 1536
    assert effective_selected_token_budget(
        document_token_count=1000,
        block_size=64,
        selected_token_budget=4096,
        selected_token_fraction=None,
        min_selected_token_budget=0,
    ) == 1000


def test_category_selector_caps_override_exact_category_and_fallback() -> None:
    caps = {
        "Single-Document QA": 1536,
        "Code Repository Understanding": 3072,
    }
    assert selector_max_tokens_for_category(
        "Single-Document QA",
        selected_token_budget=4096,
        category_budgets=caps,
    ) == 1536
    assert selector_max_tokens_for_category(
        "Multi-Document QA",
        selected_token_budget=4096,
        category_budgets=caps,
    ) == 4096
    category_cap = selector_max_tokens_for_category(
        "Code Repository Understanding",
        selected_token_budget=4096,
        category_budgets=caps,
    )
    assert effective_selected_token_budget(
        document_token_count=29_000,
        block_size=64,
        selected_token_budget=category_cap,
        selected_token_fraction=0.15,
        min_selected_token_budget=1536,
    ) == 3072


def test_category_selector_budget_parser_is_strict() -> None:
    parsed = parse_category_selector_max_tokens(
        '{"Single-Document QA":1536,"Multi-Document QA":2048}'
    )
    assert parsed == {
        "Single-Document QA": 1536,
        "Multi-Document QA": 2048,
    }
    with pytest.raises(argparse.ArgumentTypeError, match="unknown"):
        parse_category_selector_max_tokens('{"single-document":1536}')
    with pytest.raises(argparse.ArgumentTypeError, match="positive integer"):
        parse_category_selector_max_tokens('{"Single-Document QA":true}')
    with pytest.raises(argparse.ArgumentTypeError, match="non-empty"):
        parse_category_selector_max_tokens("{}")


def test_category_selection_mode_overrides_exact_category_and_falls_back() -> None:
    modes = {
        "Single-Document QA": "hybrid_lexical",
        "Code Repository Understanding": "query_coverage",
    }
    assert selection_mode_for_category(
        "Single-Document QA", selection_mode="mean", category_modes=modes
    ) == "hybrid_lexical"
    assert selection_mode_for_category(
        "Multi-Document QA", selection_mode="mean", category_modes=modes
    ) == "mean"
    validate_category_selection_modes(modes)
    assert selection_mode_for_category(
        "Single-Document QA",
        selection_mode="mean",
        category_modes={"Single-Document QA": "query_max"},
    ) == "query_max"


def test_category_selection_mode_parser_is_strict() -> None:
    parsed = parse_category_selection_modes(
        '{"Single-Document QA":"hybrid_lexical",'
        '"Multi-Document QA":"query_coverage"}'
    )
    assert parsed == {
        "Single-Document QA": "hybrid_lexical",
        "Multi-Document QA": "query_coverage",
    }
    with pytest.raises(argparse.ArgumentTypeError, match="unknown"):
        parse_category_selection_modes('{"single-document":"mean"}')
    with pytest.raises(argparse.ArgumentTypeError, match="must be one of"):
        parse_category_selection_modes('{"Single-Document QA":"invalid"}')
    with pytest.raises(argparse.ArgumentTypeError, match="non-empty"):
        parse_category_selection_modes("{}")


def test_category_selector_caps_respect_minimum_and_boundary_reservations() -> None:
    validate_category_selector_budgets(
        {"Single-Document QA": 1536},
        min_selected_token_budget=1536,
        raw_head=128,
        raw_tail=128,
    )
    with pytest.raises(ValueError, match="at least 1536"):
        validate_category_selector_budgets(
            {"Single-Document QA": 1024},
            min_selected_token_budget=1536,
            raw_head=128,
            raw_tail=128,
        )


def test_block_halo_expands_regions_clips_deduplicates_and_sorts() -> None:
    assert expand_positions_with_halo(
        [0, 1, 5, 6, 9], token_count=10, block_halo=2
    ) == tuple(range(10))
    assert expand_positions_with_halo(
        [3, 4, 10, 11], token_count=16, block_halo=1
    ) == (2, 3, 4, 5, 9, 10, 11, 12)
    assert expand_positions_with_halo(
        [3, 4], token_count=8, block_halo=0
    ) == (3, 4)
    with pytest.raises(ValueError, match="non-negative"):
        expand_positions_with_halo([1], token_count=8, block_halo=-1)
    with pytest.raises(ValueError, match="must not be empty"):
        expand_positions_with_halo([], token_count=8, block_halo=1)


def test_candidate_selection_guard_rejects_invalid_and_full_positions() -> None:
    validate_candidate_selected_positions([0, 2], document_token_count=4)
    with pytest.raises(ValueError, match="must not be empty"):
        validate_candidate_selected_positions([], document_token_count=4)
    with pytest.raises(ValueError, match="duplicates"):
        validate_candidate_selected_positions([0, 0], document_token_count=4)
    with pytest.raises(ValueError, match="out of range"):
        validate_candidate_selected_positions([0, 4], document_token_count=4)
    with pytest.raises(ValueError, match="smaller than the full"):
        validate_candidate_selected_positions([0, 1, 2, 3], document_token_count=4)


def test_full_halo_is_rejected_before_candidate_target_prefill(monkeypatch) -> None:
    class Tokenizer:
        @staticmethod
        def encode(value, *, add_special_tokens):
            del add_special_tokens
            return [{"A": 10, "B": 11, "C": 12, "D": 13}[value]]

    class Model:
        config = SimpleNamespace(max_position_embeddings=128, num_hidden_layers=1)

        @staticmethod
        def eval():
            return None

    case = {
        "id": "case-full-halo",
        "category": CATEGORIES[0],
        "length_bucket": "short",
        "expected_answer": "A",
        "source_token_count": 5,
        "target_token_count": 5,
    }
    monkeypatch.setattr(
        runner,
        "parse_case",
        lambda value: SimpleNamespace(
            case_id=str(value["id"]), document_text="doc", query_text="query"
        ),
    )
    monkeypatch.setattr(
        runner, "_encode_boundary", lambda tokenizer, document, query: ([1, 2, 3, 4], [5])
    )
    monkeypatch.setattr(
        runner,
        "_prefill_cache_chunked",
        lambda model, ids, chunk_size: SimpleNamespace(past_key_values="source-cache"),
    )
    target_prefill_calls = 0

    def target_prefill(*args, **kwargs):
        nonlocal target_prefill_calls
        target_prefill_calls += 1
        raise AssertionError("target prefill must not run")

    monkeypatch.setattr(runner, "prefill_selected_at_original_positions", target_prefill)
    with pytest.raises(ValueError, match="smaller than the full"):
        runner.run_cases(
            cases=[case],
            source_model=Model(),
            target_model=Model(),
            source_tokenizer=Tokenizer(),
            target_tokenizer=Tokenizer(),
            mapper=None,
            mapper_sha256=None,
            block_size=1,
            selected_token_budget=1,
            category_selector_max_tokens=None,
            selected_token_fraction=None,
            min_selected_token_budget=0,
            raw_head=0,
            raw_tail=0,
            attention_layer_count=1,
            prefill_chunk_size=2,
            attention_query_chunk_size=1,
            block_halo=10,
            selector_query_tail_tokens=0,
            cache_mode="sparse_exact",
            attention_scorer=lambda *args: [1.0, 0.0, 0.0, 0.0],
            completed_rows=[
                {"case_id": "case-full-halo", "variant": "target_native"}
            ],
        )
    assert target_prefill_calls == 0


def test_selector_query_tail_split_preserves_exact_token_accounting() -> None:
    prefix, query = split_selector_query_tail(
        [1, 2, 3, 4, 5], [6, 7], selector_query_tail_tokens=2
    )
    assert prefix == [1, 2, 3]
    assert query == [4, 5, 6, 7]
    assert prefix + query == [1, 2, 3, 4, 5, 6, 7]
    unchanged = split_selector_query_tail(
        [1, 2, 3], [4], selector_query_tail_tokens=0
    )
    assert unchanged == ([1, 2, 3], [4])
    with pytest.raises(ValueError, match="leave at least one"):
        split_selector_query_tail([1, 2], [3], selector_query_tail_tokens=2)


def test_selector_score_extension_adds_zero_document_tail() -> None:
    mean = extend_selector_scores_with_zero_tail(
        [0.2, 0.8],
        prefix_token_count=2,
        selector_query_tail_tokens=2,
        preserve_query_tokens=False,
    )
    coverage = extend_selector_scores_with_zero_tail(
        [[0.2, 0.8], [0.6, 0.4]],
        prefix_token_count=2,
        selector_query_tail_tokens=2,
        preserve_query_tokens=True,
    )
    assert mean == [0.2, 0.8, 0.0, 0.0]
    assert coverage == [[0.2, 0.8, 0.0, 0.0], [0.6, 0.4, 0.0, 0.0]]


def test_hybrid_lexical_prioritizes_rare_query_term_block() -> None:
    document = [1, 5, 5, 5, 2, 9, 2, 2, 3, 5, 3, 3]
    lexical = bm25_lexical_block_scores(document, [5, 9], block_size=4)
    assert lexical[1] > lexical[0]
    selection = select_hybrid_lexical_attention_blocks(
        [0.0] * len(document),
        document,
        [5, 9],
        block_size=4,
        token_budget=4,
        raw_head=0,
        raw_tail=0,
    )
    assert selection.positions == (4, 5, 6, 7)
    assert selection.block_starts == (4,)
    assert selection.block_scores[0] > 0.0


def test_hybrid_all_zero_lexical_falls_back_to_attention() -> None:
    document = list(range(12))
    attention = [0.0] * 8 + [1.0] * 4
    assert bm25_lexical_block_scores(document, [999], block_size=4) == [
        0.0,
        0.0,
        0.0,
    ]
    selection = select_hybrid_lexical_attention_blocks(
        attention,
        document,
        [999],
        block_size=4,
        token_budget=4,
        raw_head=0,
        raw_tail=0,
    )
    assert selection.block_starts == (8,)
    assert selection.positions == (8, 9, 10, 11)


def test_hybrid_ties_are_deterministic_by_earliest_block() -> None:
    document = list(range(12))
    first = select_hybrid_lexical_attention_blocks(
        [0.0] * 12,
        document,
        [999],
        block_size=4,
        token_budget=4,
        raw_head=0,
        raw_tail=0,
    )
    second = select_hybrid_lexical_attention_blocks(
        [0.0] * 12,
        document,
        [999],
        block_size=4,
        token_budget=4,
        raw_head=0,
        raw_tail=0,
    )
    assert first == second
    assert first.block_starts == (0,)
    assert robust_minmax_normalize([2.0, 2.0, 2.0]) == [0.0, 0.0, 0.0]


def test_hybrid_lexical_weight_endpoints_select_single_signal() -> None:
    document = [1, 5, 5, 5, 2, 9, 2, 2, 3, 5, 3, 3]
    attention = [0.0] * 8 + [1.0] * 4
    lexical_only = select_hybrid_lexical_attention_blocks(
        attention,
        document,
        [5, 9],
        block_size=4,
        token_budget=4,
        raw_head=0,
        raw_tail=0,
        lexical_weight=1.0,
    )
    attention_only = select_hybrid_lexical_attention_blocks(
        attention,
        document,
        [5, 9],
        block_size=4,
        token_budget=4,
        raw_head=0,
        raw_tail=0,
        lexical_weight=0.0,
    )
    assert lexical_only.block_starts == (4,)
    assert attention_only.block_starts == (8,)


@pytest.mark.parametrize("weight", [-0.1, 1.1, float("nan"), float("inf")])
def test_hybrid_lexical_weight_validation_rejects_invalid_values(
    weight: float,
) -> None:
    with pytest.raises(ValueError, match=r"finite and in \[0, 1\]"):
        validate_hybrid_lexical_weight(weight)


def test_hybrid_lexical_weight_validation_accepts_endpoints() -> None:
    validate_hybrid_lexical_weight(0.0)
    validate_hybrid_lexical_weight(1.0)


def test_source_target_choice_logprob_blending_endpoints() -> None:
    target = {"A": 4.0, "B": 3.0, "C": 2.0, "D": 1.0}
    source = {"A": 1.0, "B": 2.0, "C": 3.0, "D": 4.0}
    target_only = blend_choice_logprobs(target, source, source_weight=0.0)
    source_only = blend_choice_logprobs(target, source, source_weight=1.0)
    balanced = blend_choice_logprobs(target, source, source_weight=0.5)
    assert max(target_only, key=target_only.__getitem__) == "A"
    assert max(source_only, key=source_only.__getitem__) == "D"
    assert balanced["A"] == pytest.approx(balanced["D"])
    assert sum(math.exp(value) for value in target_only.values()) == pytest.approx(1.0)
    assert sum(math.exp(value) for value in source_only.values()) == pytest.approx(1.0)


@pytest.mark.parametrize("weight", [-0.1, 1.1, float("nan"), float("inf")])
def test_source_logit_weight_validation_rejects_invalid_values(weight: float) -> None:
    with pytest.raises(ValueError, match=r"finite and in \[0, 1\]"):
        validate_source_logit_weight(weight)


def test_category_source_logit_weight_parser_and_fallback_are_strict() -> None:
    weights = parse_category_source_logit_weights(
        '{"Single-Document QA":0.75,"Multi-Document QA":0}'
    )
    assert weights == {
        "Single-Document QA": 0.75,
        "Multi-Document QA": 0.0,
    }
    assert source_logit_weight_for_category(
        "Single-Document QA",
        source_logit_weight=0.25,
        category_weights=weights,
    ) == pytest.approx(0.75)
    assert source_logit_weight_for_category(
        "Code Repository Understanding",
        source_logit_weight=0.25,
        category_weights=weights,
    ) == pytest.approx(0.25)
    with pytest.raises(argparse.ArgumentTypeError, match="unknown"):
        parse_category_source_logit_weights('{"not-a-category":0.5}')
    with pytest.raises(argparse.ArgumentTypeError, match="finite"):
        parse_category_source_logit_weights('{"Single-Document QA":true}')
    with pytest.raises(argparse.ArgumentTypeError, match=r"finite and in \[0, 1\]"):
        parse_category_source_logit_weights('{"Single-Document QA":1.1}')
    with pytest.raises(argparse.ArgumentTypeError, match="non-empty"):
        parse_category_source_logit_weights("{}")


def test_any_category_source_weight_enables_sparse_native_requirements() -> None:
    assert not any_source_logit_weight_enabled(0.0, None)
    assert any_source_logit_weight_enabled(
        0.0, {"Single-Document QA": 0.1}
    )
    validate_category_source_logit_weights({"Single-Document QA": 0.0})
    with pytest.raises(ValueError, match="numeric"):
        validate_category_source_logit_weights({"Single-Document QA": True})
    with pytest.raises(ValueError, match="sparse_exact"):
        validate_source_logit_runtime(
            source_logit_weight=0.0,
            category_weights={"Single-Document QA": 0.1},
            cache_mode="mapped_repair",
            custom_scorer=False,
        )
    with pytest.raises(ValueError, match="native"):
        validate_source_logit_runtime(
            source_logit_weight=0.0,
            category_weights={"Single-Document QA": 0.1},
            cache_mode="sparse_exact",
            custom_scorer=True,
        )


def test_category_source_weight_resume_identity_is_sorted_and_exact() -> None:
    first = normalized_category_source_logit_weights(
        {"Single-Document QA": 0.2, "Multi-Document QA": 0.1}
    )
    reordered = normalized_category_source_logit_weights(
        {"Multi-Document QA": 0.1, "Single-Document QA": 0.2}
    )
    changed = normalized_category_source_logit_weights(
        {"Multi-Document QA": 0.1, "Single-Document QA": 0.3}
    )
    assert first == reordered
    assert list(first or {}) == ["Multi-Document QA", "Single-Document QA"]
    assert first != changed


def test_run_identity_binds_case_file_bytes_and_runtime(tmp_path) -> None:
    original = tmp_path / "cases-a.jsonl"
    changed = tmp_path / "cases-b.jsonl"
    original.write_text('{"id":"same","prefix":"first"}\n', encoding="utf-8")
    changed.write_text('{"id":"same","prefix":"changed"}\n', encoding="utf-8")
    common = {
        "source_nf4": True,
        "source_max_memory": {0: "20GiB"},
        "target_max_memory": {1: "70GiB", 0: "10GiB"},
        "torch_version": "2.test",
        "transformers_version": "4.test",
    }
    first = build_run_identity(
        cases_sha256=runner.sha256_file(original), **common
    )
    second = build_run_identity(
        cases_sha256=runner.sha256_file(changed), **common
    )
    assert first != second
    assert first["source"]["model_id"] == runner.SOURCE_MODEL_ID
    assert first["target"]["revision"] == runner.TARGET_REVISION
    assert first["target"]["max_memory"] == {"0": "10GiB", "1": "70GiB"}
    assert first["runtime"] == {
        "torch_version": "2.test",
        "transformers_version": "4.test",
    }
    previous = {
        "schema_version": runner.SCHEMA_VERSION,
        "repair_config": {},
        "run_identity": first,
        "case_ids": ["same"],
        "mapper": {"sha256": None},
    }
    with pytest.raises(ValueError, match="run identity changed"):
        validate_resume_artifact(
            previous,
            config={},
            run_identity=second,
            case_ids=["same"],
            mapper_sha256=None,
        )


def test_selector_query_tail_validation_targets_sparse_exact() -> None:
    validate_selector_query_tail_config(
        selector_query_tail_tokens=64,
        raw_tail=128,
        cache_mode="sparse_exact",
    )
    with pytest.raises(ValueError, match="raw_tail"):
        validate_selector_query_tail_config(
            selector_query_tail_tokens=129,
            raw_tail=128,
            cache_mode="sparse_exact",
        )
    with pytest.raises(ValueError, match="only for sparse_exact"):
        validate_selector_query_tail_config(
            selector_query_tail_tokens=64,
            raw_tail=128,
            cache_mode="mapped_repair",
        )


@pytest.mark.parametrize("fraction", [0.0, -0.1, 1.1, float("nan"), float("inf")])
def test_adaptive_budget_rejects_invalid_fraction(fraction: float) -> None:
    with pytest.raises(ValueError, match="finite and in"):
        validate_adaptive_budget_config(
            selected_token_budget=4096,
            selected_token_fraction=fraction,
            min_selected_token_budget=1536,
            raw_head=128,
            raw_tail=128,
        )


def test_adaptive_budget_rejects_invalid_minimum() -> None:
    with pytest.raises(ValueError, match="cover"):
        validate_adaptive_budget_config(
            selected_token_budget=4096,
            selected_token_fraction=0.15,
            min_selected_token_budget=128,
            raw_head=128,
            raw_tail=128,
        )
    with pytest.raises(ValueError, match="must not exceed"):
        validate_adaptive_budget_config(
            selected_token_budget=1024,
            selected_token_fraction=0.15,
            min_selected_token_budget=1536,
            raw_head=128,
            raw_tail=128,
        )
