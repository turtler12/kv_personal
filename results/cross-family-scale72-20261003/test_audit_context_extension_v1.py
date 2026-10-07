"""Independent row/CPU geometry mutation tests; no network or model loads."""

from __future__ import annotations

import copy
import importlib.util
from pathlib import Path
from typing import Any

import pytest

import audit_context_extension_v1 as audit


def projection(split: str = "measured") -> list[dict[str, Any]]:
    count = 64 if split == "measured" else 1
    return [
        {
            "case_id": f"{split}-{index}-{bucket}",
            "split": split,
            "bucket": bucket,
            "base_id_sha256": audit.text_sha(f"{split}-{index}"),
            "original_identity_sha256": audit.text_sha(f"{split}-original-{index}"),
            "wrong_identity_sha256": audit.text_sha(f"{split}-wrong-{index}"),
            "original_answer_sha256": audit.text_sha("red"),
            "wrong_answer_sha256": audit.text_sha("blue"),
            "suffix_sha256": audit.text_sha(f"question-{index}"),
            "source_tokens": bucket - 20,
            "wrong_source_tokens": bucket - 20,
            "target_prefix_tokens": bucket - 12,
            "wrong_target_prefix_tokens": bucket - 12,
            "suffix_tokens": 4,
            "empty_tokens": 6,
            "unused_budget_tokens": 0,
            "next_padding_unit_tokens": 5,
            "filler_placement": index % 3,
            "question_index": index % 8,
            **{
                key: audit.text_sha(f"{key}-{index}-{bucket}")
                for key in (
                    "source_token_hash",
                    "target_token_hash",
                    "wrong_source_token_hash",
                    "wrong_target_token_hash",
                )
            },
        }
        for bucket in audit.LENGTHS
        for index in range(count)
    ]


def rows_fixture(
    split: str = "measured",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    cases, rows = projection(split), []
    for index, case in enumerate(cases):
        product = []
        for repeat in range(3):
            offset = (index + repeat) % 3
            product.extend(
                (repeat, arm, order)
                for order, arm in enumerate(audit.CORE[offset:] + audit.CORE[:offset])
            )
        product.extend((0, arm, index + 3) for index, arm in enumerate(audit.CONTROLS))
        for repeat, arm, order in product:
            target, suffix = case["target_prefix_tokens"], case["suffix_tokens"]
            if arm in audit.TRANSFER:
                initial, cached, inp, prefilled = [suffix], target, suffix, False
            elif arm == "split_native":
                initial, cached, inp, prefilled = [target, suffix], target, suffix, True
            elif arm == "no_context":
                initial, cached, inp, prefilled = [6], 0, 6, False
            else:
                initial, cached, inp, prefilled = (
                    [target + suffix],
                    0,
                    target + suffix,
                    True,
                )
            wrong = arm in ("wrong_source", "wrong_native")
            zero = arm in ("source_zero", "target_zero", "no_context")
            text, token = ("blue", 2) if wrong else ("none", 3) if zero else ("red", 1)
            core = arm in audit.CORE
            rows.append(
                {
                    "case": case["case_id"],
                    "bucket": case["bucket"],
                    "arm": arm,
                    "repeat": repeat,
                    "order_index": order,
                    "checkpoint_sha256": audit.CHECKPOINT_SHA256,
                    "experiment_schema_version": "cross-family-sparse-alignment-experiment/v1",
                    "experiment_stage": f"context_extension_{split}",
                    "selection": None,
                    "evaluator_arm": "mapped" if arm in ("dense", "sparse") else arm,
                    "gold": "red",
                    "counterfactual_gold": "blue",
                    "counterfactual_answer_changed": True,
                    "unchanged_counterfactual_allowed": False,
                    "measurement": "outer_boundary_cold_source_first_logit"
                    if core
                    else "quality_control_instrumented",
                    "timing_mode": "end_to_end_noninstrumented"
                    if core
                    else "instrumented_breakdown",
                    "stage_ms": None if core else {},
                    "finite_logits": True,
                    "total_first_logit_ms": 100.0 if arm == "native" else 50.0,
                    "decode_ms": 1.0,
                    "gold_first_token_nll": 0.1,
                    "generated_ids": [token],
                    "generated_tokens": [token],
                    "terminated": True,
                    "terminal_token_id": 99,
                    "eos_token_ids": [99],
                    "generated_ids_with_terminal": [token, 99],
                    "terminal_token_hook_bookkeeping_included_in_timing": True,
                    "terminal_token_argmax_outside_timing": True,
                    "answer": text,
                    "correct": text == "red",
                    "counterfactual_correct": text == "blue",
                    "source_tokens": case["source_tokens"]
                    if arm in audit.TRANSFER
                    else 0,
                    "target_prefix_tokens": target,
                    "suffix_tokens": suffix,
                    "target_input_tokens": inp,
                    "prefix_cache_tokens": cached,
                    "first_result_cache_tokens": cached + inp,
                    "final_cache_tokens": cached + inp + 1,
                    "target_context_prefilled": prefilled,
                    "target_forward_lengths": initial + [1],
                }
            )
    return rows, cases


class DecodeTokenizer:
    def decode(self, ids: list[int], *, skip_special_tokens: bool) -> str:
        assert skip_special_tokens
        return "".join({1: "red", 2: "blue", 3: "none"}[value] for value in ids)


def test_complete_2880_product_decode_and_actual_terminal_eos() -> None:
    rows, cases = rows_fixture()
    indexed = audit.check_rows(
        rows,
        cases,
        split="measured",
        eos_ids=[99],
        vocab_size=100,
        tokenizer=DecodeTokenizer(),
    )
    assert len(indexed) == 2880
    assert audit.sequence_sha256(rows) == audit.sequence_sha256(copy.deepcopy(rows))


@pytest.mark.parametrize(
    "fault",
    [
        "omission",
        "duplicate",
        "repeat_bool",
        "order",
        "checkpoint",
        "wrong_label",
        "correctness",
        "wrong_decode",
        "eos",
        "missing_eos",
        "eos_in_ids",
        "bad_alias",
        "bad_timing",
        "instrumented_core",
        "trace",
        "native_prefix",
        "split_prefix",
        "empty_plus_suffix",
        "source_length",
        "source_bool",
        "cache_overflow",
        "wrong_generation_length",
        "terminal_alias",
        "old_stage",
        "query_balance",
        "maximal_padding",
        "extra_private_key",
    ],
)
def test_raw_or_projection_mutations_refuse(fault: str) -> None:
    rows, cases = rows_fixture("smoke")
    native = next(row for row in rows if row["arm"] == "native")
    if fault == "omission":
        rows.pop()
    elif fault == "duplicate":
        rows[-1] = rows[0]
    elif fault == "repeat_bool":
        native["repeat"] = False
    elif fault == "order":
        native["order_index"] = 7
    elif fault == "checkpoint":
        native["checkpoint_sha256"] = "0" * 64
    elif fault == "wrong_label":
        native["gold"] = "blue"
    elif fault == "correctness":
        native["correct"] = False
    elif fault == "wrong_decode":
        native.update(answer="blue", correct=False, counterfactual_correct=True)
    elif fault == "eos":
        native["terminal_token_id"] = 98
    elif fault == "missing_eos":
        native["terminal_token_id"] = None
    elif fault == "eos_in_ids":
        native.update(generated_ids=[99], generated_tokens=[99])
    elif fault == "bad_alias":
        native["generated_tokens"] = [2]
    elif fault == "bad_timing":
        native["total_first_logit_ms"] = float("nan")
    elif fault == "instrumented_core":
        native["stage_ms"] = {}
    elif fault == "trace":
        native["target_forward_lengths"][-1] = 2
    elif fault == "native_prefix":
        native["prefix_cache_tokens"] = native["target_prefix_tokens"]
    elif fault == "split_prefix":
        next(row for row in rows if row["arm"] == "split_native")[
            "target_forward_lengths"
        ][0] -= 1
    elif fault == "empty_plus_suffix":
        next(row for row in rows if row["arm"] == "no_context")[
            "target_forward_lengths"
        ][0] += 4
    elif fault == "source_length":
        next(row for row in rows if row["arm"] == "sparse")["source_tokens"] += 1
    elif fault == "source_bool":
        native["source_tokens"] = False
    elif fault == "cache_overflow":
        native["final_cache_tokens"] = 32769
    elif fault == "wrong_generation_length":
        native["terminated"] = False
    elif fault == "terminal_alias":
        native["generated_ids_with_terminal"] = [1]
    elif fault == "old_stage":
        native["experiment_stage"] = "fresh_final"
    elif fault == "query_balance":
        cases[0]["question_index"] = 7
    elif fault == "maximal_padding":
        cases[0]["next_padding_unit_tokens"] = 0
    else:
        cases[0]["prefix"] = "private payload"
    with pytest.raises(ValueError):
        audit.check_rows(
            rows,
            cases,
            split="smoke",
            eos_ids=[99],
            vocab_size=100,
            tokenizer=DecodeTokenizer(),
        )


def load_preparation_test_helpers() -> Any:
    path = Path(__file__).with_name("test_prepare_context_extension_v1.py")
    spec = importlib.util.spec_from_file_location(
        "context_preparation_test_helpers", path
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_independent_exclusions_and_balanced_question_match_frozen_contract() -> None:
    helpers = load_preparation_test_helpers()
    registry, schedule, old_final = helpers.exclusion_fixture()
    assert (
        audit.audit_exclusions(registry, schedule, old_final)
        == helpers.prep.exclusion_union(registry, schedule, old_final)[0]
    )
    for slot in range(8):
        base = helpers.simple_base(3)
        actual, expected = (
            audit.independent_question(base, slot),
            helpers.prep.select_question(base, slot),
        )
        assert all(actual[key] == expected[key] for key in actual)
    schedule[128]["case"] = schedule[0]["case"]
    with pytest.raises(ValueError):
        audit.audit_exclusions(registry, schedule, old_final)


def test_independent_case_reconstruction_compares_real_generator_geometry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    helpers = load_preparation_test_helpers()
    # Same 65 bases/195 cases at shorter toy budgets keeps CPU fixture small.
    monkeypatch.setattr(audit, "LENGTHS", (256, 512, 768))
    monkeypatch.setattr(helpers.prep, "BUCKETS", (256, 512, 768))
    tokenizer, data = helpers.Tokenizer(), helpers.frozen_generator()
    exclusions = sorted(audit.text_sha(f"excluded-{index}") for index in range(2196))
    cases, metadata = helpers.prep.generate_cases(
        data, tokenizer, tokenizer, exclusions
    )
    projection = audit.audit_cases(
        cases, tokenizer, tokenizer, data, exclusions, [9999999999]
    )
    assert projection == metadata["case_projection"]
    assert (
        len(projection) == 195
        and len({row["base_id_sha256"] for row in projection}) == 65
    )
    saved_hash = cases["measured"][0].pop("source_token_hash")
    with pytest.raises(ValueError, match="stored token metadata"):
        audit.audit_cases(cases, tokenizer, tokenizer, data, exclusions, [9999999999])
    cases["measured"][0]["source_token_hash"] = saved_hash
    cases["measured"][0]["prefix"] += " bad padding"
    with pytest.raises(ValueError, match="padding arrangement"):
        audit.audit_cases(cases, tokenizer, tokenizer, data, exclusions, [9999999999])


def test_missing_terminal_fails_before_private_input_work(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        audit.verify_stage(tmp_path, "measured", {}, "a" * 64)


def test_source_pin_unresolved_refuses_before_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("CONTEXT_EXTENSION_MANIFEST_SHA256", raising=False)
    with pytest.raises(ValueError, match="unresolved"):
        audit.source_binding(tmp_path)


def test_noncanonical_cpu_entry_refuses_before_payload_read(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="original-host"):
        audit.audit(tmp_path, tmp_path / "audit")


def test_terminal_false_exit_is_not_zero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json

    campaign = tmp_path / audit.CAMPAIGN
    stage = campaign / "smoke"
    stage.mkdir(parents=True)
    (stage / "DONE.json").write_text(
        json.dumps(
            {
                "schema_version": "scale72-context-extension-stage/v1",
                "status": "complete",
                "stage": "context_extension_smoke",
                "protocol_passed": True,
                "checkpoint_sha256": audit.CHECKPOINT_SHA256,
                "raw_rows": 45,
                "cases": 3,
                "artifact_sha256": dict.fromkeys(
                    ("rows", "summary", "protocol_gates", "provenance", "warmup"),
                    "a" * 64,
                ),
            }
        )
    )
    (stage / "provenance.json").write_text("{}")
    (campaign / "smoke-exit.json").write_text(
        json.dumps({"exit_code": False, "stage": "smoke", "done_sha256": "a" * 64})
    )
    monkeypatch.setattr(audit, "sha", lambda _path: "a" * 64)
    with pytest.raises(ValueError, match="terminal binding"):
        audit.verify_stage(tmp_path, "smoke", {}, "a" * 64)


@pytest.mark.parametrize("lose_lock", [False, True])
def test_audit_lifecycle_rechecks_lock_and_preserves_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, lose_lock: bool
) -> None:
    import json
    import sys
    from types import SimpleNamespace

    root = tmp_path
    campaign = root / audit.CAMPAIGN
    prepare = campaign / "prepare"
    prepare.mkdir(parents=True)
    source = {
        "source_version": audit.SOURCE,
        "source_manifest_sha256": "a" * 64,
        "auditor_sha256": "b" * 64,
    }
    projection_all = projection("smoke") + projection("measured")
    bindings = {"target": {"path": str(root / "model"), "files_sha256": {}}}
    exclusions = ["fake"]
    generation = {
        "case_projection": projection_all,
        "case_projection_sha256": audit.hash_json(projection_all),
        "exclusions": {"excluded_identities_sha256": audit.hash_json(exclusions)},
        "tokenizer_bindings": bindings,
    }
    for filename, value in {
        "smoke-cases.json": [],
        "measured-cases.json": [],
        "generation-audit.json": generation,
    }.items():
        (prepare / filename).write_text(json.dumps(value))
    prepared = {
        "status": "complete",
        "validation_passed": True,
        "source_manifest_sha256": "a" * 64,
        "files": {path.name: audit.sha(path) for path in prepare.iterdir()},
    }
    (prepare / "DONE.json").write_text(json.dumps(prepared))
    for relative, value in {
        "expanded-facts-v1/config.json": {"target": str(root / "model")},
        "model/generation_config.json": {"eos_token_id": [99]},
        "model/config.json": {"vocab_size": 100},
        "training-identity-registry-v1/registry.json": [],
        "expanded-facts-v1/prepare/schedule.json": [],
        "expanded-facts-fresh-final-v1/audits-v1/final-cpu-audit.json": {
            "case_projection": []
        },
    }.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value))
    for split in ("smoke", "measured"):
        rows, _ = rows_fixture(split)
        folder = campaign / split
        folder.mkdir()
        (folder / "rows.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in rows)
        )
    real_sha = audit.sha

    def bound_sha(path: Path) -> str:
        relative = str(path.relative_to(root))
        if relative in audit.INPUT_SHA256:
            return audit.INPUT_SHA256[relative]
        if relative.endswith("step-00512.pt"):
            return audit.CHECKPOINT_SHA256
        return real_sha(path)

    monkeypatch.setattr(audit, "sha", bound_sha)
    monkeypatch.setattr(audit, "ROOT", root)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setattr(audit, "source_binding", lambda _root: source)
    monkeypatch.setattr(audit, "verify_stage", lambda *_args: {"rows": "a" * 64})
    monkeypatch.setattr(audit, "audit_exclusions", lambda *_args: exclusions)
    monkeypatch.setattr(audit, "audit_cases", lambda *_args: projection_all)
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(cuda=SimpleNamespace(is_initialized=lambda: False)),
    )
    with (root / "lock").open("w") as lock:
        host_calls = []

        def verify_host(_root: Path) -> int:
            host_calls.append(1)
            if lose_lock and len(host_calls) == 2:
                raise ValueError("inherited lock lost")
            return lock.fileno()

        preparer = SimpleNamespace(
            verify_host=verify_host,
            load_tokenizers=lambda *_args: (None, DecodeTokenizer(), bindings),
            production=lambda *_args: None,
        )
        monkeypatch.setattr(audit, "load_preparer", lambda _root: preparer)
        output = campaign / "audit"
        if lose_lock:
            with pytest.raises(ValueError, match="lock lost"):
                audit.audit(root, output)
            assert (output / "FAILED.json").is_file() and not (
                output / "DONE.json"
            ).exists()
        else:
            result = audit.audit(root, output)
            assert result["rows_checked"] == 2925
            assert (output / "CPU-proof.json").is_file() and (
                output / "DONE.json"
            ).is_file()
        assert len(host_calls) == 2
        before = {path.name: path.read_bytes() for path in output.iterdir()}
        with pytest.raises(ValueError, match="already attempted"):
            audit.audit(root, output)
        assert {path.name: path.read_bytes() for path in output.iterdir()} == before
