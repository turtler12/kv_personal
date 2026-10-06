"""CPU contract tests for the staged 8B-to-72B campaign."""

from __future__ import annotations

from argparse import Namespace
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest

from research.router.research.real_kv_transfer import cross_family_scale72
from research.router.research.real_kv_transfer.cross_family_scale72 import (
    _development_acceptance,
    _validate_model_pair,
    target_device_map,
)


def test_qwen72_device_map_is_complete_and_27_27_26() -> None:
    mapping = target_device_map(80)
    assert mapping["model.embed_tokens"] == 1
    assert mapping["model.norm"] == 3
    assert mapping["lm_head"] == 3
    assert [mapping[f"model.layers.{index}"] for index in range(80)] == (
        [1] * 27 + [2] * 27 + [3] * 26
    )
    assert len(mapping) == 84


@pytest.mark.parametrize(
    ("layers", "counts"),
    [(79, (27, 27, 25)), (80, (27, 27, 25))],
)
def test_qwen72_device_map_rejects_incomplete_geometry(
    layers: int, counts: tuple[int, int, int]
) -> None:
    with pytest.raises(ValueError, match="exactly 80 layers"):
        target_device_map(layers, layer_counts=counts)


def test_model_pair_accepts_full_attention_llama8b_qwen72() -> None:
    source = SimpleNamespace(model_type="llama", num_hidden_layers=32)
    target = SimpleNamespace(
        model_type="qwen2",
        num_hidden_layers=80,
        use_sliding_window=False,
        layer_types=["full_attention"] * 80,
    )
    _validate_model_pair(source, target)


def test_model_pair_rejects_hybrid_qwen72() -> None:
    source = SimpleNamespace(model_type="llama", num_hidden_layers=32)
    target = SimpleNamespace(
        model_type="qwen2",
        num_hidden_layers=80,
        use_sliding_window=False,
        layer_types=["full_attention"] * 79 + ["sliding_attention"],
    )
    with pytest.raises(ValueError, match="full attention"):
        _validate_model_pair(source, target)


def test_length_case_metadata_is_recomputed_from_actual_prefixes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class CharacterTokenizer:
        def encode(self, text, add_special_tokens=False):
            assert not add_special_tokens
            return [ord(character) for character in text]

    cases = [{"prefix": "abc", "wrong_prefix": "xyz"}]
    monkeypatch.setattr(
        cross_family_scale72,
        "expand_questions",
        lambda value: [{**value[0], "suffix": "?", "answer": "r"}],
    )
    tokenizer = CharacterTokenizer()
    cross_family_scale72._refresh_length_case_metadata(cases, tokenizer, tokenizer)
    assert cases[0]["source_tokens"] == 3
    assert cases[0]["target_prefix_tokens"] == 3
    assert cases[0]["source_token_hash"] != cases[0]["wrong_source_token_hash"]
    assert cases[0]["target_token_hash"] != cases[0]["wrong_target_token_hash"]


def test_length_case_metadata_rejects_counterfactual_geometry() -> None:
    class CharacterTokenizer:
        def encode(self, text, add_special_tokens=False):
            return list(text)

    with pytest.raises(ValueError, match="source counterfactual geometry"):
        cross_family_scale72._refresh_length_case_metadata(
            [{"prefix": "abc", "wrong_prefix": "longer"}],
            CharacterTokenizer(),
            CharacterTokenizer(),
        )


def test_optimized_pair_constructs_dense_and_sparse_wrappers(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    created = []

    class FakeRuntime:
        def __init__(self, base, config, **fingerprints):
            self.base = base
            self.config = config
            self.fingerprints = fingerprints
            created.append(self)

    class FakeAdapter:
        def __init__(self, runtime):
            self.runtime = runtime

    monkeypatch.setattr(cross_family_scale72, "OptimizedSerialRuntime", FakeRuntime)
    monkeypatch.setattr(cross_family_scale72, "_EvaluationAdapter", FakeAdapter)
    monkeypatch.setattr(
        cross_family_scale72, "_fingerprints", lambda source, target: ("s", "t", "r")
    )
    base = object()
    dense, sparse, dense_runtime, sparse_runtime = cross_family_scale72._optimized_pair(
        cast(Any, base),
        Namespace(source=tmp_path / "source", target=tmp_path / "target"),
    )
    assert len(created) == 2
    assert dense.runtime is dense_runtime
    assert sparse.runtime is sparse_runtime
    assert dense_runtime.config.alignment_mode == "dense"
    assert sparse_runtime.config.alignment_mode == "sparse"


def test_final_refuses_to_run_without_development_acceptance(tmp_path: Path) -> None:
    output = tmp_path / "campaign"
    output.mkdir()
    args = Namespace(output=output)
    with pytest.raises(ValueError, match="accepted development"):
        cross_family_scale72._final(args)


def test_development_refuses_to_run_without_training_completion(tmp_path: Path) -> None:
    output = tmp_path / "campaign"
    output.mkdir()
    args = Namespace(output=output)
    with pytest.raises(ValueError, match="completed training"):
        cross_family_scale72._development(args)


def _acceptance_fixture() -> tuple[dict, list[dict]]:
    controls = (
        "split_native",
        "wrong_source",
        "wrong_native",
        "source_zero",
        "target_zero",
        "no_context",
    )
    summary = {
        "gates": {
            "dense_sparse_generated_token_eos_exact": True,
            "all_timing_logits_finite": True,
        },
        "per_bucket": {},
    }
    rows = []
    for bucket in cross_family_scale72.LENGTHS:
        arms = {
            "native": {"accuracy": 1.0, "unique_case_count": 64},
            "sparse": {"accuracy": 0.95, "unique_case_count": 64},
            "wrong_source": {
                "accuracy": 0.0,
                "counterfactual_accuracy": 0.90,
                "unique_case_count": 64,
            },
            "wrong_native": {
                "accuracy": 0.0,
                "counterfactual_accuracy": 0.95,
                "unique_case_count": 64,
            },
            "source_zero": {"accuracy": 0.0, "unique_case_count": 64},
            "target_zero": {"accuracy": 0.0, "unique_case_count": 64},
            "no_context": {"accuracy": 0.0, "unique_case_count": 64},
        }
        summary["per_bucket"][str(bucket)] = {
            "arms": arms,
            "paired": {
                "sparse_vs_native": {"median_percent_saved": 1.0},
            },
        }
        case_id = f"case-{bucket}"
        common = {
            "case": case_id,
            "repeat": 0,
            "bucket": bucket,
            "generated_tokens": [7],
            "terminated": True,
            "finite_logits": True,
            "source_tokens": bucket,
            "target_prefix_tokens": bucket,
            "suffix_tokens": 4,
            "prefix_cache_tokens": bucket,
            "target_input_tokens": 4,
            "gold": "red",
            "counterfactual_gold": "blue",
            "counterfactual_answer_changed": True,
            "counterfactual_correct": True,
        }
        for index in range(64):
            rows.extend({**common, "case": f"{case_id}-{index}", "arm": arm}
                        for arm in ("native", "sparse", *controls))
    return summary, rows


def test_mixed_counterfactual_groups_cannot_hide_changed_answer_failures() -> None:
    summary, rows = _acceptance_fixture()
    for row in rows:
        index = int(row["case"].rsplit("-", 1)[1])
        if index >= 16:
            row["counterfactual_gold"] = row["gold"]
            row["counterfactual_answer_changed"] = False
    assert all(_development_acceptance(summary, rows).values())
    for row in rows:
        if row["bucket"] == 1024 and row["arm"] == "wrong_source" and int(
            row["case"].rsplit("-", 1)[1]
        ) < 2:
            row["counterfactual_correct"] = False
    summary["per_bucket"]["1024"]["arms"]["wrong_source"]["counterfactual_accuracy"] = 62 / 64
    gates = _development_acceptance(summary, rows)
    assert gates["length_1024_wrong_source_counterfactual_at_least_90pct"]
    assert not gates["length_1024_changed_wrong_source_accuracy_at_least_90pct"]


def test_final_all_changed_controls_remain_valid_and_require_correct_labels() -> None:
    summary, rows = _acceptance_fixture()
    assert all(_development_acceptance(summary, rows).values())
    rows[0]["counterfactual_answer_changed"] = False
    assert not _development_acceptance(summary, rows)["length_1024_counterfactual_labels_consistent"]


@pytest.mark.parametrize(
    ("mutation", "failed_gate"),
    [
        ("gap", "length_1024_native_sparse_gap_at_most_5pp"),
        ("control", "length_1024_wrong_source_counterfactual_at_least_90pct"),
        ("speed", "sparse_8k_paired_savings_positive"),
    ],
)
def test_development_rejects_quality_control_and_speed_failures(
    mutation: str, failed_gate: str
) -> None:
    summary, rows = _acceptance_fixture()
    if mutation == "gap":
        summary["per_bucket"]["1024"]["arms"]["sparse"]["accuracy"] = 0.94
    elif mutation == "control":
        summary["per_bucket"]["1024"]["arms"]["wrong_source"][
            "counterfactual_accuracy"
        ] = 0.89
    else:
        summary["per_bucket"]["8192"]["paired"]["sparse_vs_native"][
            "median_percent_saved"
        ] = 0.0
    gates = _development_acceptance(summary, rows)
    assert not gates[failed_gate]
    assert not all(gates.values())


def _train_cases(train_count: int) -> list[dict[str, Any]]:
    def prefix(base: int, *, wrong: bool) -> str:
        return "\n".join(
            f"The item{base}x{index} box is {'blue' if wrong and index == 0 else 'red'}."
            for index in range(8)
        )

    return [
        {
            "base_id": f"train-{base}",
            "bucket": bucket,
            "prefix": prefix(base, wrong=False),
            "wrong_prefix": prefix(base, wrong=True),
        }
        for base in range(train_count)
        for bucket in cross_family_scale72.TRAIN_BUCKETS
    ]


def _frozen_campaign(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, train_count: int = 64
) -> Namespace:
    output = tmp_path / "campaign"
    source = tmp_path / "source"
    target = tmp_path / "target"
    source.mkdir()
    target.mkdir()
    (source / "config.json").write_text("{}\n")
    (target / "config.json").write_text("{}\n")
    excluded = tmp_path / "excluded.json"
    excluded.write_text("[]\n")
    args = Namespace(
        output=output,
        source=source,
        target=target,
        excluded_identities=excluded,
        seed=202610030,
        rank=64,
        steps=512,
        ridge=0.01,
        lr=1e-5,
        mse_weight=0.05,
    )
    if train_count != 64:
        args.train_count = train_count
    monkeypatch.setattr(cross_family_scale72, "_source_hashes", lambda: {"driver": "fixed"})
    output.mkdir()
    data = output / "data"
    data.mkdir()
    (data / "train.json").write_text(json.dumps(_train_cases(train_count)) + "\n")
    for name in ("dev.json", "test.json", "warmup.json", "final.json"):
        (data / name).write_text("[]\n")
    hashes = {
        name: cross_family_scale72.sha(data / name)
        for name in ("train.json", "dev.json", "test.json", "warmup.json", "final.json")
    }
    (data / "hashes.json").write_text(json.dumps(hashes) + "\n")
    config = {
        "source": str(source.resolve()),
        "target": str(target.resolve()),
        "seed": args.seed,
        "rank": args.rank,
        "steps": args.steps,
        "ridge": args.ridge,
        "lr": args.lr,
        "mse_weight": args.mse_weight,
        "train_count": train_count,
        "model_config_sha256": {
            "source": cross_family_scale72.sha(source / "config.json"),
            "target": cross_family_scale72.sha(target / "config.json"),
        },
        "excluded_identities": {
            "path": str(excluded.resolve()),
            "sha256": cross_family_scale72.sha(excluded),
        },
        "source_code_sha256": {"driver": "fixed"},
    }
    (output / "config.json").write_text(json.dumps(config) + "\n")
    prepared = output / "prepare"
    prepared.mkdir()
    (prepared / "DONE.json").write_text(
        json.dumps(
            {
                "config_sha256": cross_family_scale72.sha(output / "config.json"),
                "data_hash_manifest_sha256": cross_family_scale72.sha(data / "hashes.json"),
                "excluded_identities_sha256": cross_family_scale72.sha(excluded),
            }
        )
        + "\n"
    )
    return args


def test_parser_supports_only_frozen_train_counts(tmp_path: Path) -> None:
    required = [
        "--source", str(tmp_path / "source"),
        "--target", str(tmp_path / "target"),
        "--output", str(tmp_path / "output"),
        "--excluded-identities", str(tmp_path / "excluded.json"),
        "--stage", "prepare",
    ]
    assert cross_family_scale72._parser().parse_args(required).train_count == 64
    assert (
        cross_family_scale72._parser().parse_args(required + ["--train-count", "128"]).train_count
        == 128
    )
    with pytest.raises(SystemExit):
        cross_family_scale72._parser().parse_args(required + ["--train-count", "96"])


def test_generate_splits_receives_128_train_bases(monkeypatch: pytest.MonkeyPatch) -> None:
    received: dict[str, Any] = {}

    def fake_generate(*args: Any, **kwargs: Any) -> dict[str, list[dict[str, Any]]]:
        received.update(kwargs)
        return {"train": [], "dev": [], "test": [], "warmup": []}

    monkeypatch.setattr(cross_family_scale72, "generate_splits", fake_generate)
    cross_family_scale72._generate_excluded_splits(
        object(), object(), seed=7, excluded=set(), train_count=128
    )
    assert received["train_count"] == 128


def test_existing_campaign_accepts_128_train_bases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    args = _frozen_campaign(tmp_path, monkeypatch, train_count=128)
    config = cross_family_scale72._validate_existing_campaign(args)
    assert config["train_count"] == 128


def test_counterfactual_training_uses_swapped_facts_without_mutating_input() -> None:
    class CharacterTokenizer:
        def encode(self, text, add_special_tokens=False):
            return [ord(character) for character in text]

    names = ("amber", "brass", "cedar", "dawn", "elm", "fern", "gold", "hazel")
    colors = ("red", "blue", "green", "yellow", "white", "black", "orange", "purple")
    original = "\n".join(f"The {name} box is {color}." for name, color in zip(names, colors))
    swapped_colors = (colors[1], colors[0], *colors[2:])
    wrong = "\n".join(f"The {name} box is {color}." for name, color in zip(names, swapped_colors))
    case = {"id": "training-case", "prefix": original, "wrong_prefix": wrong,
            "suffix": "What color is the amber box?", "answer": "red", "wrong_answer": "blue"}
    before = dict(case)
    tokenizer = CharacterTokenizer()
    counterfactual = cross_family_scale72._counterfactual_training_case(case, tokenizer, tokenizer)
    assert case == before
    assert counterfactual["prefix"] == wrong
    assert counterfactual["wrong_prefix"] == original
    questions = cross_family_scale72.expand_questions([counterfactual])
    assert [q["answer"] for q in questions] == list(swapped_colors)
    assert sum(q["answer"] != q["wrong_answer"] for q in questions) == 2
    assert counterfactual["source_token_hash"] != counterfactual["wrong_source_token_hash"]


def test_existing_campaign_binds_paired_training_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    args = _frozen_campaign(tmp_path, monkeypatch, train_count=128)
    args.paired_counterfactual_training = True
    with pytest.raises(ValueError, match="training_context_policy"):
        cross_family_scale72._validate_existing_campaign(args)
    config_path = args.output / "config.json"
    config = json.loads(config_path.read_text())
    config["training_context_policy"] = cross_family_scale72.PAIRED_TRAINING_POLICY
    config_path.write_text(json.dumps(config) + "\n")
    done_path = args.output / "prepare/DONE.json"
    done = json.loads(done_path.read_text())
    done["config_sha256"] = cross_family_scale72.sha(config_path)
    done_path.write_text(json.dumps(done) + "\n")
    assert cross_family_scale72._validate_existing_campaign(args)["training_context_policy"]["questions_per_update"] == 16
    args.paired_counterfactual_training = False
    with pytest.raises(ValueError, match="training_context_policy"):
        cross_family_scale72._validate_existing_campaign(args)


@pytest.mark.parametrize(
    ("mutation", "error"),
    [
        ("cardinality", "512 rows for 128 bases"),
        ("bucket", "each training bucket exactly once"),
    ],
)
def test_existing_campaign_rejects_train_geometry_mismatch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mutation: str,
    error: str,
) -> None:
    args = _frozen_campaign(tmp_path, monkeypatch, train_count=128)
    data = args.output / "data"
    train_path = data / "train.json"
    cases = json.loads(train_path.read_text())
    if mutation == "cardinality":
        cases.pop()
    else:
        cases[-1]["bucket"] = 128
    train_path.write_text(json.dumps(cases) + "\n")
    hashes_path = data / "hashes.json"
    hashes = json.loads(hashes_path.read_text())
    hashes["train.json"] = cross_family_scale72.sha(train_path)
    hashes_path.write_text(json.dumps(hashes) + "\n")
    prepared_path = args.output / "prepare" / "DONE.json"
    prepared = json.loads(prepared_path.read_text())
    prepared["data_hash_manifest_sha256"] = cross_family_scale72.sha(hashes_path)
    prepared_path.write_text(json.dumps(prepared) + "\n")
    with pytest.raises(ValueError, match=error):
        cross_family_scale72._validate_existing_campaign(args)


def test_existing_campaign_rejects_changed_data(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    args = _frozen_campaign(tmp_path, monkeypatch)
    (args.output / "data" / "train.json").write_text("[{}]\n")
    with pytest.raises(ValueError, match="data hashes"):
        cross_family_scale72._validate_existing_campaign(args)


def test_existing_campaign_rejects_changed_source_hashes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    args = _frozen_campaign(tmp_path, monkeypatch)
    monkeypatch.setattr(cross_family_scale72, "_source_hashes", lambda: {"driver": "changed"})
    with pytest.raises(ValueError, match="source_code_sha256"):
        cross_family_scale72._validate_existing_campaign(args)


def test_existing_campaign_binds_ridge_precision_between_stages(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    args = _frozen_campaign(tmp_path, monkeypatch)
    args.ridge_accumulation = "fp64"
    with pytest.raises(ValueError, match="ridge_fit_policy"):
        cross_family_scale72._validate_existing_campaign(args)
    config_path = args.output / "config.json"
    config = json.loads(config_path.read_text())
    config["ridge_fit_policy"] = dict(cross_family_scale72.FP64_RIDGE_POLICY)
    config_path.write_text(json.dumps(config) + "\n")
    prepared_path = args.output / "prepare/DONE.json"
    prepared = json.loads(prepared_path.read_text())
    prepared["config_sha256"] = cross_family_scale72.sha(config_path)
    prepared_path.write_text(json.dumps(prepared) + "\n")
    assert cross_family_scale72._validate_existing_campaign(args) == config
    args.ridge_accumulation = "fp32"
    with pytest.raises(ValueError, match="ridge_fit_policy"):
        cross_family_scale72._validate_existing_campaign(args)
