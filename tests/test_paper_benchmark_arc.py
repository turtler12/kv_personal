from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest


ROOT = Path(__file__).parents[1]
MODULE_PATH = ROOT / "research" / "paper_replication" / "benchmark_arc.py"
SPEC = importlib.util.spec_from_file_location("paper_benchmark_arc", MODULE_PATH)
assert SPEC and SPEC.loader
arc = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = arc
SPEC.loader.exec_module(arc)


def _source(index: int, *, source_id: bool = True) -> dict:
    row = {
        "question": f"Which choice is correct for item {index}?",
        "choices": {
            "label": ["A", "B", "C", "D"],
            "text": ["red", "blue", "green", "yellow"],
        },
        "answerKey": "B",
    }
    if source_id:
        row["id"] = f"arc-{index}"
    return row


def test_prepare_freezes_ids_choices_answers_and_smoke_scope() -> None:
    rows = [_source(index, source_id=index != 0) for index in range(4)]
    cases, audit = arc.prepare_cases(rows, resolved_revision="resolved", limit=3)
    assert audit == {
        "scope": "smoke",
        "limit": 3,
        "source_census": {
            "rows_seen": 4,
            "unique_ids": 4,
            "unique_content": 4,
            "choice_count_distribution": {"4": 4},
            "retained": 3,
        },
        "sampling_deviations": {"missing_id_used_hash": 1},
    }
    assert len(cases) == 3
    assert len({case["id"] for case in cases}) == 3
    assert {case["answer_label"] for case in cases} == {"B"}
    assert {case["source_revision"] for case in cases} == {"resolved"}
    assert all(case["case_sha256"] for case in cases)


def test_prepare_requires_full_1172_without_smoke_limit() -> None:
    with pytest.raises(ValueError, match="requested 1172"):
        arc.prepare_cases([_source(0)], resolved_revision="resolved")


def test_numeric_gold_maps_to_official_choice_label() -> None:
    assert arc.normalize_gold("2", ["A", "B", "C", "D"]) == "B"
    assert arc.normalize_gold("C", ["A", "B", "C", "D"]) == "C"
    with pytest.raises(ValueError, match="unsupported ARC answer"):
        arc.normalize_gold("E", ["A", "B", "C", "D"])


def test_prepare_retains_official_three_and_five_choice_rows_and_duplicate_content() -> None:
    three = _source(1)
    three["choices"] = {"label": ["A", "B", "C"], "text": ["x", "y", "z"]}
    three["answerKey"] = "3"
    five = _source(2)
    five["choices"] = {
        "label": ["A", "B", "C", "D", "E"],
        "text": ["a", "b", "c", "d", "e"],
    }
    five["answerKey"] = "E"
    duplicate_content = dict(five, id="arc-distinct-official-id")

    cases, audit = arc.prepare_cases(
        [three, five, duplicate_content], resolved_revision="resolved", limit=3
    )

    assert len(cases) == 3
    assert [case["answer_label"] for case in cases] == ["C", "E", "E"]
    assert audit["source_census"] == {
        "rows_seen": 3,
        "unique_ids": 3,
        "unique_content": 2,
        "choice_count_distribution": {"3": 1, "5": 2},
        "retained": 3,
    }
    assert audit["sampling_deviations"] == {"duplicate_content": 1}


def test_full_official_choice_count_census_retains_all_1172_rows() -> None:
    rows = [_source(index) for index in range(arc.EXPECTED_ROWS)]
    for row in rows[:4]:
        row["choices"] = {"label": ["A", "B", "C"], "text": ["x", "y", "z"]}
        row["answerKey"] = "C"
    for row in rows[4:7]:
        row["choices"] = {
            "label": ["A", "B", "C", "D", "E"],
            "text": ["a", "b", "c", "d", "e"],
        }
        row["answerKey"] = "E"

    cases, audit = arc.prepare_cases(rows, resolved_revision="resolved")

    assert len(cases) == 1172
    assert audit["source_census"] == {
        "rows_seen": 1172,
        "unique_ids": 1172,
        "unique_content": 1172,
        "choice_count_distribution": {"3": 4, "4": 1165, "5": 3},
        "retained": 1172,
    }


def test_parser_supports_variable_official_choice_counts() -> None:
    assert arc.parse_answer_label("3", ["A", "B", "C"])["label"] == "C"
    assert arc.parse_answer_label("Answer: E", ["A", "B", "C", "D", "E"])["label"] == "E"
    assert arc.parse_answer_label("5", ["A", "B", "C", "D"])["status"] == "unparsed"


def test_prompt_is_zero_shot_label_only_and_disables_thinking() -> None:
    class Tokenizer:
        def __init__(self):
            self.calls = []

        def apply_chat_template(self, messages, **kwargs):
            self.calls.append((messages, kwargs))
            return [10, 20, 30]

    case = arc.prepare_cases([_source(0)], resolved_revision="r", limit=1)[0][0]
    tokenizer = Tokenizer()
    assert arc.render_prompt_ids(tokenizer, case) == [10, 20, 30]
    messages, kwargs = tokenizer.calls[0]
    assert kwargs["enable_thinking"] is False
    assert kwargs["add_generation_prompt"] is True
    assert "Return only the answer label" in messages[0]["content"]
    assert all(marker not in messages[0]["content"].lower() for marker in ("example 1", "few-shot"))


@pytest.mark.parametrize(
    ("text", "expected", "status"),
    [
        ("B", "B", "parsed"),
        ("(b).", "B", "parsed"),
        ("Answer: 2", "B", "parsed"),
        ("The answer is C.", "C", "parsed"),
        ("Answer: A, but option B is plausible", None, "ambiguous"),
        ("I cannot determine it", None, "unparsed"),
    ],
)
def test_parser_is_lenient_but_ambiguity_is_fail_closed(
    text: str, expected: str | None, status: str
) -> None:
    parsed = arc.parse_answer_label(text)
    assert parsed["label"] == expected
    assert parsed["status"] == status


def _prediction(identifier: str, gold: str, native: str | None, mapped: str | None) -> dict:
    def parsed(label):
        return {
            "label": label,
            "status": "parsed" if label else "unparsed",
            "candidates": [label] if label else [],
        }

    return {
        "id": identifier,
        "answer_label": gold,
        "parsed": {"native": parsed(native), "mapped": parsed(mapped)},
    }


def test_accuracy_and_paired_bootstrap_are_deterministic() -> None:
    rows = [
        _prediction("1", "A", "A", "A"),
        _prediction("2", "B", "B", "A"),
        _prediction("3", "C", "A", "C"),
        _prediction("4", "D", None, "D"),
    ]
    first = arc.score_predictions(rows, bootstrap_samples=200, bootstrap_seed=9)
    second = arc.score_predictions(rows, bootstrap_samples=200, bootstrap_seed=9)
    assert first == second
    assert first["accuracy"] == {"native": 0.5, "mapped": 0.75}
    assert first["mapped_minus_native"] == 0.25
    low, high = first["mapped_minus_native_paired_bootstrap_95_ci"]
    assert low <= 0.25 <= high
    assert first["parse_status"]["native"]["unparsed"] == 1


def test_transfer_consumes_only_last_prompt_token_on_target_boundary() -> None:
    torch = pytest.importorskip("torch")

    class Tokenizer:
        eos_token_id = 99

        @staticmethod
        def apply_chat_template(_messages, **kwargs):
            assert kwargs["enable_thinking"] is False
            return [1, 2, 3, 4]

        @staticmethod
        def decode(_ids, **_kwargs):
            return "B"

    class Translator:
        @staticmethod
        def __call__(source):
            return source

    class Parameter:
        device = torch.device("cpu")

    class Model:
        config = object()
        generation_config = SimpleNamespace(eos_token_id=99)

        def __init__(self):
            self.native_inputs = []

        def parameters(self):
            yield Parameter()

        def __call__(self, *, input_ids, use_cache, **_kwargs):
            self.native_inputs.append(input_ids.flatten().tolist())
            logits = torch.zeros((1, 1, 100))
            logits[0, 0, 99] = 1
            return SimpleNamespace(logits=logits, past_key_values={"length": input_ids.numel()})

    class Core:
        def __init__(self):
            self.source_capture = None
            self.boundary = None

        def _prefix_capture(self, _source, ids):
            self.source_capture = ids.tolist()
            return [(torch.zeros((1, len(ids), 1)), torch.zeros((1, len(ids), 1)))], None

        @staticmethod
        def target_cache_pairs(_target, mapped, *, cache_length):
            assert cache_length == 3
            return mapped

        @staticmethod
        def dynamic_cache(_pairs, _config):
            return {"length": 3}

        def boundary_logits_with_cache(self, _target, boundary, cache, *, cache_length):
            self.boundary = (boundary.tolist(), cache_length)
            logits = torch.zeros((1, 1, 100))
            logits[0, 0, 99] = 1
            return logits, {"length": 4}

        @staticmethod
        def _logits_kwargs(_model, _keep):
            return {}

        @staticmethod
        def cache_sequence_length(cache):
            return cache["length"]

    case = arc.prepare_cases([_source(0)], resolved_revision="r", limit=1)[0][0]
    target, core = Model(), Core()
    result = arc.generate_pair(
        case, Model(), target, Tokenizer(), Translator(), core, max_new_tokens=1
    )
    assert core.source_capture == [1, 2, 3]
    assert core.boundary == ([4], 3)
    assert target.native_inputs == [[1, 2, 3, 4]]
    assert result["prefill_contract"] == {
        "native_target_context_tokens": 4,
        "mapped_source_context_tokens": 3,
        "mapped_target_context_prefill_tokens": 0,
        "mapped_target_boundary_tokens": 1,
    }


def test_directory_identity_changes_with_model_content(tmp_path: Path) -> None:
    model = tmp_path / "model"
    model.mkdir()
    weight = model / "model.safetensors"
    weight.write_bytes(b"first")
    first = arc.directory_identity(model)
    weight.write_bytes(b"second")
    second = arc.directory_identity(model)
    assert first["tree_sha256"] != second["tree_sha256"]


def test_cli_labels_limit_as_smoke_and_max_tokens_as_explicit() -> None:
    parser = arc.build_parser()
    prepared = parser.parse_args(
        ["prepare", "--output", "cases", "--manifest", "manifest", "--limit", "2"]
    )
    run = parser.parse_args(
        [
            "run", "--cases", "cases", "--manifest", "manifest",
            "--checkpoint", "translator.pt", "--source-model", "source",
            "--target-model", "target", "--output", "raw", "--report", "report",
            "--limit", "1", "--max-new-tokens", "3",
        ]
    )
    assert prepared.limit == 2
    assert run.limit == 1
    assert run.max_new_tokens == 3

    production = parser.parse_args(
        [
            "run", "--cases", "cases", "--manifest", "manifest",
            "--checkpoint", "translator.pt", "--source-model", "source",
            "--target-model", "target", "--output", "raw", "--report", "report",
        ]
    )
    assert production.max_new_tokens == 1024
    assert arc.PROMPT_BUDGET == 3072

    aggregate = parser.parse_args([
        "aggregate", "--reports", "r42", "r43", "r44", "--output", "aggregate.json",
    ])
    assert len(aggregate.reports) == 3


def _aggregate_fixture(tmp_path: Path, seeds=(42, 43, 44)) -> list[Path]:
    reports = []
    tmp_path.mkdir(parents=True, exist_ok=True)
    common_identity = {
        "schema": "kvlingo-arc-run-identity.v1",
        "code": {"benchmark_arc_sha256": "code", "kvlingo_helpers_sha256": "helper"},
        "models": {"source": {"tree_sha256": "s"}, "target": {"tree_sha256": "t"}},
        "data": {"cases": {"sha256": "cases"}, "manifest_sha256": "manifest",
                 "resolved_revision": "revision"},
        "protocol": {
            "prompt_version": arc.PROMPT_VERSION,
            "prompt_budget": arc.PROMPT_BUDGET,
            "max_new_tokens": arc.DEFAULT_MAX_NEW_TOKENS,
            "limit": None,
            "attention_backend": "sdpa",
            "evaluation_seed": 42,
            "decoding": "greedy",
        },
    }
    for seed in seeds:
        predictions = tmp_path / f"predictions-{seed}.jsonl"
        report_path = tmp_path / f"report-{seed}.json"
        rows = []
        for index in range(arc.EXPECTED_ROWS):
            native_correct = index % 2 == 0
            mapped_correct = (index + seed) % 3 != 0
            native_label = "B" if native_correct else "A"
            mapped_label = "B" if mapped_correct else "A"
            row = _prediction(str(index), "B", native_label, mapped_label)
            row.update({
                "case_sha256": f"case-{index}",
                "correct": {"native": int(native_correct), "mapped": int(mapped_correct)},
            })
            rows.append(row)
        predictions.write_text("".join(arc.canonical_json(row) + "\n" for row in rows))
        run_identity = {
            **common_identity,
            "checkpoint": {"sha256": f"checkpoint-{seed}", "training_seed": seed},
        }
        report_path.write_text(json.dumps({
            "identity": run_identity,
            "scope": "full-arc-challenge-test",
            "case_count": arc.EXPECTED_ROWS,
            "checkpoint_training_seed": seed,
            "predictions": arc.file_metadata(predictions),
        }))
        reports.append(report_path)
    return reports


def test_three_seed_aggregate_uses_item_standard_error_and_separate_seed_sd(
    tmp_path: Path,
) -> None:
    reports = _aggregate_fixture(tmp_path)
    aggregate = arc.aggregate_runs(reports, bootstrap_samples=100, bootstrap_seed=7)
    assert aggregate["training_seeds"] == [42, 43, 44]
    assert aggregate["case_count"] == 1172
    mapped = aggregate["scores"]["mapped"]
    assert set(mapped["per_seed_accuracy"]) == {"42", "43", "44"}
    assert mapped["seed_accuracy_sample_sd"] > 0

    item_means = [
        sum(int((index + seed) % 3 != 0) for seed in (42, 43, 44)) / 3
        for index in range(arc.EXPECTED_ROWS)
    ]
    assert mapped["item_mean_accuracy"] == pytest.approx(sum(item_means) / len(item_means))
    assert mapped["item_standard_error"] == pytest.approx(
        arc.item_standard_error(item_means))
    assert aggregate["paper_reference"]["mapped_item_standard_error"] == 0.012


def test_three_seed_aggregate_rejects_wrong_seeds_smoke_and_protocol_mismatch(
    tmp_path: Path,
) -> None:
    wrong_seed_reports = _aggregate_fixture(tmp_path / "wrong-seeds", seeds=(42, 43, 45))
    with pytest.raises(ValueError, match="42/43/44"):
        arc.aggregate_runs(wrong_seed_reports, bootstrap_samples=0, bootstrap_seed=1)

    reports = _aggregate_fixture(tmp_path / "protocol")
    metadata = json.loads(reports[1].read_text())
    metadata["identity"]["protocol"]["max_new_tokens"] = 8
    reports[1].write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="non-paper prompt/decode"):
        arc.aggregate_runs(reports, bootstrap_samples=0, bootstrap_seed=1)

    incomplete = _aggregate_fixture(tmp_path / "incomplete")
    report = json.loads(incomplete[0].read_text())
    predictions = Path(report["predictions"]["path"])
    rows = arc.read_jsonl(predictions)[:10]
    predictions.write_text("".join(arc.canonical_json(row) + "\n" for row in rows))
    report["predictions"] = arc.file_metadata(predictions)
    incomplete[0].write_text(json.dumps(report))
    with pytest.raises(ValueError, match="smoke, incomplete"):
        arc.aggregate_runs(incomplete, bootstrap_samples=0, bootstrap_seed=1)
