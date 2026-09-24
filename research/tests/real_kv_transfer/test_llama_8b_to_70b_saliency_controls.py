from __future__ import annotations

from pathlib import Path

import pytest

from research.router.research.real_kv_transfer.llama_8b_to_70b_saliency_controls import (
    VARIANTS,
    build_resume_identity,
    build_parser,
    controls_passed,
    permute_compact_cache_values,
    score_control_rows,
    shuffled_assignment,
    validate_resume_identity,
)


def test_shuffled_assignment_is_seeded_and_not_identity() -> None:
    first = shuffled_assignment([2, 8, 19], seed=7)
    assert first == shuffled_assignment([2, 8, 19], seed=7)
    assert sorted(first) == [0, 1, 2]
    assert first != (0, 1, 2)


@pytest.mark.parametrize("positions", [[], [3], [3, 3], [5, 2]])
def test_shuffled_assignment_rejects_invalid_selection(positions: list[int]) -> None:
    with pytest.raises(ValueError):
        shuffled_assignment(positions, seed=1)


def _rows() -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    cases = [
        {
            "id": "a",
            "task": "niah_single_2",
            "context_length": 4096,
            "expected_answer_atoms": ["1234567"],
        },
        {
            "id": "b",
            "task": "niah_single_2",
            "context_length": 4096,
            "expected_answer_atoms": ["7654321"],
        },
    ]
    responses = {
        "target_native": ["1234567", "7654321"],
        "saliency_repaired_kv": ["1234567", "7654321"],
        "no_context_target": ["0", "0"],
        "shuffled_repair": ["0", "0"],
    }
    rows = [
        {"case_id": case["id"], "variant": variant, "response": responses[variant][i]}
        for i, case in enumerate(cases)
        for variant in VARIANTS
    ]
    return cases, rows


def test_control_report_accepts_candidate_equal_to_native() -> None:
    cases, rows = _rows()
    report = score_control_rows(cases, rows)
    assert set(report["variants"]) == set(VARIANTS)
    assert report["variants"]["saliency_repaired_kv"]["f1"] == 1.0
    assert controls_passed(report)


def test_controls_passed_requires_candidate_margin_over_both_controls() -> None:
    report = {
        "variants": {
            "target_native": {"f1": 1.0},
            "saliency_repaired_kv": {"f1": 0.8},
            "no_context_target": {"f1": 0.2},
            "shuffled_repair": {"f1": 0.3},
        }
    }
    assert controls_passed(report, margin=0.1)
    assert not controls_passed(report, margin=0.51)


def test_controls_require_strict_improvement_at_zero_margin() -> None:
    report = {
        "variants": {
            "target_native": {"f1": 0.7},
            "saliency_repaired_kv": {"f1": 0.8},
            "no_context_target": {"f1": 0.8},
            "shuffled_repair": {"f1": 0.1},
        }
    }
    assert not controls_passed(report)


def test_sparse_exact_cli_does_not_require_mapper(tmp_path: object) -> None:
    args = build_parser().parse_args(
        [
            "--cases",
            "cases.jsonl",
            "--output",
            "out.json",
            "--cache-mode",
            "sparse_exact",
        ]
    )
    assert args.mapper is None
    assert args.cache_mode == "sparse_exact"
    assert args.block_halo == 0
    assert not args.source_nf4


def test_permute_compact_cache_values_rejects_non_permutation() -> None:
    with pytest.raises(ValueError, match="every compact cache index"):
        permute_compact_cache_values(object(), [0, 0])


def test_permute_compact_cache_values_keeps_keys_and_permutes_values(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch = pytest.importorskip("torch")
    from research.router.research.real_kv_transfer import cache_adapter

    monkeypatch.setattr(
        cache_adapter, "create_dynamic_cache", lambda layers: tuple(layers)
    )
    key = torch.tensor([[[[10.0], [20.0], [30.0]]]])
    value = torch.tensor([[[[1.0], [2.0], [3.0]]]])
    output = permute_compact_cache_values(((key, value),), (2, 0, 1))
    output_key, output_value = output[0]
    assert torch.equal(output_key, key)
    assert output_key.data_ptr() != key.data_ptr()
    assert torch.equal(output_value, value.index_select(-2, torch.tensor([2, 0, 1])))
    assert not torch.equal(output_value, value)


def _resume_identity(
    cases_path: Path,
    *,
    target_memory: str = "61GiB",
    torch_version: str = "2.8.0",
) -> dict[str, object]:
    return build_resume_identity(
        cases_path=cases_path,
        ordered_case_ids=["case-a"],
        control_config={
            "source_quantization": "none",
            "source_max_memory": {"0": "20GiB"},
            "target_max_memory": {"1": target_memory},
            "cache_mode": "sparse_exact",
        },
        mapper_sha256=None,
        runtime_identity={
            "torch_version": torch_version,
            "transformers_version": "4.56.2",
            "cuda_runtime_version": "12.8",
            "cuda_devices": [{"name": "H100", "total_memory": 85_000_000_000}],
        },
    )


def test_resume_identity_rejects_changed_cases_file_bytes(tmp_path: Path) -> None:
    cases = tmp_path / "cases.jsonl"
    cases.write_bytes(b'{"id":"case-a","value":1}\n')
    original = _resume_identity(cases)
    cases.write_bytes(b'{"id":"case-a","value":2}\n')
    changed = _resume_identity(cases)
    assert original["ordered_case_ids"] == changed["ordered_case_ids"]
    with pytest.raises(ValueError, match="execution identity changed"):
        validate_resume_identity({"resume_identity": original}, changed)


@pytest.mark.parametrize(
    ("target_memory", "torch_version"),
    [("60GiB", "2.8.0"), ("61GiB", "2.9.0")],
)
def test_resume_identity_rejects_memory_or_runtime_mismatch(
    tmp_path: Path, target_memory: str, torch_version: str
) -> None:
    cases = tmp_path / "cases.jsonl"
    cases.write_bytes(b'{"id":"case-a"}\n')
    original = _resume_identity(cases)
    changed = _resume_identity(
        cases, target_memory=target_memory, torch_version=torch_version
    )
    with pytest.raises(ValueError, match="execution identity changed"):
        validate_resume_identity({"resume_identity": original}, changed)
