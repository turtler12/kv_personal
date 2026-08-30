from __future__ import annotations

import argparse
from pathlib import Path
from types import SimpleNamespace

import pytest

from router.research.real_kv_transfer import qwen3_8b_to_32b_fp8_mc_quality as quality


def test_continuation_log_likelihood_scores_every_token_on_cpu() -> None:
    torch = pytest.importorskip("torch")

    class Model:
        def __call__(self, *, input_ids, **_kwargs):
            vocab = 16
            logits = torch.zeros((1, input_ids.shape[1], vocab))
            # Position i predicts the token supplied at i+1.
            for index, token in enumerate(input_ids[0, 1:]):
                logits[0, index, int(token)] = 4.0
            return SimpleNamespace(logits=logits)

    score = quality.continuation_log_likelihood(
        Model(),
        prefix_cache="fake-cache",
        prefix_length=2,
        boundary_token=3,
        continuation_ids=[5, 7, 9],
        torch=torch,
        device="cpu",
    )

    expected = 3 * (4.0 - torch.log(torch.exp(torch.tensor(4.0)) + 15.0)).item()
    assert score == pytest.approx(expected)


def _row(task: str, correct: dict[str, bool]) -> dict[str, object]:
    return {"task": task, "arms": {arm: {"correct": correct[arm]} for arm in quality.ARMS}}


def test_aggregate_reports_per_task_and_overall_accuracy() -> None:
    rows = [
        _row("hellaswag", {"native_8b": True, "mapped_32b_fp8": False, "native_32b_fp8": True}),
        _row("hellaswag", {"native_8b": False, "mapped_32b_fp8": True, "native_32b_fp8": True}),
        _row("piqa", {"native_8b": False, "mapped_32b_fp8": True, "native_32b_fp8": False}),
    ]

    result = quality.aggregate(rows)

    assert result["overall"]["native_8b"] == {"correct": 1, "count": 3, "accuracy": pytest.approx(1 / 3)}
    assert result["hellaswag"]["mapped_32b_fp8"]["accuracy"] == pytest.approx(0.5)
    assert result["piqa"]["native_32b_fp8"]["accuracy"] == 0.0


def test_cli_defaults_and_validation(tmp_path: Path) -> None:
    args = quality.build_parser().parse_args(["--mapper", "mapper.safetensors", "--output", str(tmp_path / "out.json")])
    assert args.config == Path("configs/kv-transfer/qwen3-8b-to-32b-fp8.yaml")
    assert args.mapping_mode == "ridge"
    assert args.repair_suffix_tokens == 0
    assert args.source_device == "cuda:0"
    assert args.target_device == "cuda:1"

    with pytest.raises(ValueError, match="non-negative"):
        quality.validate_args(argparse.Namespace(mapping_mode="ridge", repair_suffix_tokens=-1, dtype="bfloat16"))
    with pytest.raises(SystemExit):
        quality.build_parser().parse_args(["--mapper", "m", "--output", "o", "--mapping-mode", "blend"])


class Tokenizer:
    def __init__(self, delta: int = 0) -> None:
        self.delta = delta

    def encode(self, text: str, *, add_special_tokens: bool) -> list[int]:
        prefix = [1] if add_special_tokens else []
        return prefix + [ord(char) + self.delta for char in text]


def test_case_tokenization_enforces_exact_full_choice_parity() -> None:
    case = {"exact_id": "case-1", "prompt": "ab", "choices": [" c", " de"]}
    prompt, choices = quality.case_tokenization(case, Tokenizer(), Tokenizer())
    assert prompt == [1, ord("a"), ord("b")]
    assert choices == [[ord(" "), ord("c")], [ord(" "), ord("d"), ord("e")]]

    with pytest.raises(ValueError, match="tokenizer IDs differ"):
        quality.case_tokenization(case, Tokenizer(), Tokenizer(delta=1))


def test_frozen_case_records_exact_ids_and_self_verifying_hash() -> None:
    pin = SimpleNamespace(
        dataset_id="Rowan/hellaswag",
        revision="a" * 40,
        split="validation",
        text_key="ctx",
        id_key="ind",
    )
    rows = [{"ind": 8, "ctx": "A person", "endings": ["runs", "sleeps", "jumps", "sits"], "label": "2"}]

    cases = quality.freeze_task_cases("hellaswag", pin, rows, count=1)

    assert cases[0]["exact_id"].startswith("Rowan/hellaswag:validation:")
    assert cases[0]["choices"] == [" runs", " sleeps", " jumps", " sits"]
    quality.validate_cases(cases)
    cases[0]["label"] = 0
    with pytest.raises(ValueError, match="hash mismatch"):
        quality.validate_cases(cases)
