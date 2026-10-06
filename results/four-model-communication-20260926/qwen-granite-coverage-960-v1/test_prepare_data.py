from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any

import pytest


ROOT = Path(__file__).resolve().parent


def load_preparer() -> Any:
    spec = importlib.util.spec_from_file_location(
        "qwen_coverage_960_preparer_tested",
        ROOT / "prepare_data.py",
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def minimal_payload(module: Any) -> dict[str, Any]:
    rows = []
    for split, per in (
        ("training", module.TRAIN_PER_STRATUM),
        ("candidate_validation", module.DEV_PER_STRATUM),
    ):
        for bucket in module.BUCKETS:
            for stratum in module.STRATA:
                for index in range(per):
                    token = f"{split}:{bucket}:{stratum}:{index}"
                    rows.append(
                        {
                            "id": token,
                            "article_sha256": hashlib.sha256(
                                token.encode()
                            ).hexdigest(),
                            "study_split": split,
                            "prefix_bucket": bucket,
                            "granite_prefix_quantile_stratum": stratum,
                            "render_checks": {"qwen3": {"prefix_tokens": 1}},
                        }
                    )
    train = [row for row in rows if row["study_split"] == "training"]
    dev = [row for row in rows if row["study_split"] == "candidate_validation"]
    ordered_ids = sorted(
        (row["id"] for row in train),
        key=lambda case_id: (
            hashlib.sha256(
                f"{module.SELECTION_SEED}:training-order:{case_id}".encode()
            ).hexdigest(),
            case_id,
        ),
    )
    order = [
        {"step": index, "epoch": 1, "case_id": case_id}
        for index, case_id in enumerate(ordered_ids, 1)
    ]
    wrong: dict[str, str] = {}
    evidence = []
    for bucket in module.BUCKETS:
        bucket_rows = [row for row in dev if row["prefix_bucket"] == bucket]
        for index, row in enumerate(bucket_rows):
            donor = bucket_rows[(index + 1) % len(bucket_rows)]
            wrong[row["id"]] = donor["id"]
            evidence.append(
                {
                    "case_id": row["id"],
                    "case_article_sha256": row["article_sha256"],
                    "donor_case_id": donor["id"],
                    "donor_article_sha256": donor["article_sha256"],
                    "prefix_bucket": bucket,
                    "method": "cyclic_next_within_bucket",
                }
            )
    source_raw = module.SOURCE_CASES * 36 * 2048 * 4
    native_raw = module.DEV_CASES * 64 * 49159 * 4
    endpoint_raw = 278_282_560
    raw = source_raw + native_raw + endpoint_raw
    serialized = math.ceil(raw * 1.10) + module.NEW_TENSOR_FILES * (2 << 20)
    payload = {
        "schema": "qwen-granite-coverage-960-data-availability-audit/v1",
        "selection_seed": module.SELECTION_SEED,
        "runtime_seed": module.RUNTIME_SEED,
        "candidate_training_cases": train,
        "candidate_validation_cases": dev,
        "training_order": order,
        "training_order_sha256": module.canonical(order),
        "wrong_source_ids": wrong,
        "wrong_source_evidence": evidence,
        "selection_chronology": ["candidate_validation", "training"],
        "explicit_exposure_checks": {
            "accepted_fit_articles": 20,
            "accepted_fit_overlap": 0,
            "prior_generalization_articles": 64,
            "prior_generalization_overlap": 0,
            "accepted_extension_articles": 576,
            "accepted_extension_overlap": 0,
            "frozen_h_fresh_dev_articles": 64,
            "frozen_h_fresh_dev_overlap": 0,
            "all_recorded_studies_excluded": True,
        },
        "storage_projection": {
            "cases": module.SOURCE_CASES,
            "source_capture_files": module.SOURCE_CASES,
            "source_layers": 36,
            "source_width": 2048,
            "bytes_per_value": 4,
            "qwen_source_prefix_tokens": module.SOURCE_CASES,
            "source_capture_raw_bytes": source_raw,
            "minimum_prefix_tokens": 1,
            "maximum_prefix_tokens": 1,
            "native_reference_files": module.DEV_CASES,
            "native_reference_shape": [1, 64, 49159],
            "native_reference_raw_bytes": native_raw,
            "endpoint_checkpoint_files": 1,
            "endpoint_parameters": 69_079_040,
            "endpoint_checkpoint_raw_bytes": endpoint_raw,
            "optimizer_checkpoint_files": 0,
            "runtime_adamw_parameter_gradient_two_moment_bytes": 1_105_264_640,
            "new_tensor_files": module.NEW_TENSOR_FILES,
            "new_tensor_raw_bytes": raw,
            "serialized_tensor_bytes_upper_bound": serialized,
            "disk_reserve_bytes": module.DISK_RESERVE_BYTES,
            "minimum_free_bytes": serialized + module.DISK_RESERVE_BYTES,
        },
        "source_prefix_tokens_total": module.SOURCE_CASES,
        "projected_new_tensor_raw_bytes": raw,
        "availability_only": True,
        "selection_outcome_blind": True,
        "outcome_fields_read_for_selection": False,
        "model_forward_performed": False,
        "dev_evaluation_performed": False,
        "tensor_cache_read": False,
        "gpu_used": False,
        "network_used": False,
        **module.FLAGS,
    }
    payload["payload_sha256"] = module.canonical(payload)
    return payload


def test_identity_extractors_cover_plural_metadata(tmp_path: Path) -> None:
    module = load_preparer()
    value = {
        "article_sha256": "a" * 64,
        "candidate_article_sha256s": ["b" * 64],
        "nested": {"donor_article_sha256": "c" * 64},
    }
    assert module.article_identities(value) == {"a" * 64, "b" * 64, "c" * 64}
    path = tmp_path / "rows.jsonl"
    path.write_text(json.dumps(value) + "\n")
    assert module.identities_from_path(path) == {"a" * 64, "b" * 64, "c" * 64}


def test_validation_accepts_exact_960_plus_64_inventory() -> None:
    module = load_preparer()
    payload = minimal_payload(module)
    module.validate_selection(payload)
    assert len(payload["candidate_training_cases"]) == 960
    assert len(payload["candidate_validation_cases"]) == 64
    assert payload["training_order"][-1]["step"] == 960


@pytest.mark.parametrize(
    "mutation",
    ["duplicate", "unbalanced", "order", "donor", "scope", "storage", "digest"],
)
def test_validation_fails_closed(mutation: str) -> None:
    module = load_preparer()
    changed = copy.deepcopy(minimal_payload(module))
    if mutation == "duplicate":
        changed["candidate_validation_cases"][0]["article_sha256"] = changed[
            "candidate_training_cases"
        ][0]["article_sha256"]
    elif mutation == "unbalanced":
        changed["candidate_training_cases"][0]["granite_prefix_quantile_stratum"] = "q2"
    elif mutation == "order":
        changed["training_order"][0]["step"] = 2
    elif mutation == "donor":
        case_id = changed["candidate_validation_cases"][0]["id"]
        changed["wrong_source_ids"][case_id] = case_id
    elif mutation == "scope":
        changed["tensor_cache_read"] = True
    elif mutation == "storage":
        changed["storage_projection"]["new_tensor_files"] -= 1
    else:
        changed["payload_sha256"] = "0" * 64
    if mutation != "digest":
        changed["payload_sha256"] = module.canonical(
            {key: value for key, value in changed.items() if key != "payload_sha256"}
        )
    with pytest.raises(module.AuditError):
        module.validate_selection(changed)


def test_prefix_specific_pools_preserve_dev_first_chronology() -> None:
    module = load_preparer()
    calls: list[tuple[str, int, int]] = []

    class Original:
        BUCKETS = (
            ("approximately-256", 1200, 160, 360),
            ("approximately-512", 2400, 360, 720),
        )

        @staticmethod
        def _render_checks(*args: Any, **kwargs: Any) -> None:
            return None

    class Mesh:
        @staticmethod
        def load_wikitext_cases(*args: Any, **kwargs: Any) -> list[Any]:
            calls.append((kwargs["split"], kwargs["prefix_chars"], kwargs["count"]))
            return []

    coverage = SimpleNamespace(stratum=lambda row, proof: "q1")
    with pytest.raises(module.AuditError, match="insufficient candidate_validation"):
        module.select_candidates(
            coverage,
            proof={},
            parquet=[],
            pin_path=Path("pin"),
            mesh_data=Mesh,
            rendering=object(),
            tokenizers={},
            original_prepare=Original,
            unavailable=set(),
        )
    assert calls == [("dev", 1200, 3900)]


def test_prefix_specific_selector_uses_all_four_predeclared_pools() -> None:
    module = load_preparer()
    calls: list[tuple[str, int, int]] = []

    class Original:
        BUCKETS = (
            ("approximately-256", 1200, 160, 360),
            ("approximately-512", 2400, 360, 720),
        )

        @staticmethod
        def _render_checks(*args: Any, **kwargs: Any) -> dict[str, Any]:
            return {"qwen3": {"prefix_tokens": 1}}

    class Mesh:
        @staticmethod
        def load_wikitext_cases(*args: Any, **kwargs: Any) -> list[dict[str, Any]]:
            split = kwargs["split"]
            prefix = kwargs["prefix_chars"]
            calls.append((split, prefix, kwargs["count"]))
            per = module.DEV_PER_STRATUM if split == "dev" else module.TRAIN_PER_STRATUM
            return [
                {
                    "id": f"{split}:{prefix}:{stratum}:{index}",
                    "article_sha256": hashlib.sha256(
                        f"{split}:{prefix}:{stratum}:{index}".encode()
                    ).hexdigest(),
                    "test_stratum": stratum,
                }
                for index in range(per)
                for stratum in module.STRATA
            ]

    coverage = SimpleNamespace(stratum=lambda row, proof: row["test_stratum"])
    training, dev = module.select_candidates(
        coverage,
        proof={},
        parquet=[],
        pin_path=Path("pin"),
        mesh_data=Mesh,
        rendering=object(),
        tokenizers={},
        original_prepare=Original,
        unavailable=set(),
    )
    assert len(training) == module.TRAIN_CASES
    assert len(dev) == module.DEV_CASES
    assert calls == [
        ("dev", 1200, 3900),
        ("dev", 2400, 3900),
        ("train", 1200, 19436),
        ("train", 2400, 18604),
    ]


def test_only_selected_rows_are_reserved_across_prefix_buckets() -> None:
    module = load_preparer()
    historical = "historical"
    selected_short = "selected-short"
    discarded_short = "discarded-short"

    def row(article: str, short: str, long: str, suffix: str) -> dict[str, Any]:
        return {
            "id": f"{article}-{suffix}",
            "article_sha256": article,
            "labels": {1200: short, 2400: long},
        }

    pools = {
        1200: [
            row(historical, "q1", "q1", "history"),
            row(selected_short, "q1", "q1", "short-selected"),
            row(discarded_short, "q1", "q1", "short-surplus"),
            row(discarded_short, "q2", "q2", "short-duplicate"),
            row("short-q2", "q2", "q2", "short"),
            row("short-q3", "q3", "q3", "short"),
            row("short-q4", "q4", "q4", "short"),
        ],
        2400: [
            row(historical, "q1", "q1", "history"),
            row(selected_short, "q1", "q1", "chosen-short"),
            row(discarded_short, "q1", "q1", "available-long"),
            row("long-q2", "q2", "q2", "long"),
            row("long-q2", "q2", "q3", "long-duplicate"),
            row("long-q3", "q3", "q3", "long"),
            row("long-q4", "q4", "q4", "long"),
        ],
    }

    class Mesh:
        @staticmethod
        def load_wikitext_cases(*_args: Any, **kwargs: Any) -> list[dict[str, Any]]:
            return copy.deepcopy(pools[kwargs["prefix_chars"]])

    class Original:
        BUCKETS = (
            ("approximately-256", 1200, 0, 1),
            ("approximately-512", 2400, 0, 1),
        )

        @staticmethod
        def _render_checks(
            raw: dict[str, Any], *_args: Any, **_kwargs: Any
        ) -> dict[str, Any]:
            return {"qwen3": {"prefix_tokens": 1}, "id": raw["id"]}

    coverage = SimpleNamespace(
        stratum=lambda candidate, _proof: candidate["labels"][
            1200 if candidate["prefix_bucket"] == "approximately-256" else 2400
        ]
    )
    unavailable = {historical}
    selected = module.select_matched_prefix_pools(
        coverage,
        split="train",
        study_split="training",
        per_stratum=1,
        candidate_pools={1200: 7, 2400: 7},
        proof={},
        parquet=[],
        pin_path=Path("pin"),
        mesh_data=Mesh,
        rendering=object(),
        tokenizers={},
        original_prepare=Original,
        unavailable=unavailable,
    )
    by_bucket = {
        bucket: [
            item["article_sha256"]
            for item in selected
            if item["prefix_bucket"] == bucket
        ]
        for bucket in ("approximately-256", "approximately-512")
    }
    assert by_bucket["approximately-256"] == [
        selected_short,
        "short-q2",
        "short-q3",
        "short-q4",
    ]
    assert by_bucket["approximately-512"] == [
        discarded_short,
        "long-q2",
        "long-q3",
        "long-q4",
    ]
    selected_articles = {item["article_sha256"] for item in selected}
    assert historical not in selected_articles
    assert len(selected_articles) == 8
    assert unavailable == {historical, *selected_articles}


def test_availability_preflight_binds_all_prefix_specific_counts() -> None:
    module = load_preparer()
    calls = []

    class Mesh:
        @staticmethod
        def load_wikitext_cases(*args: Any, **kwargs: Any) -> list[Any]:
            split = kwargs["split"]
            prefix = kwargs["prefix_chars"]
            count = module.AVAILABLE_BY_SPLIT_PREFIX[split][prefix]
            calls.append((split, prefix, kwargs["count"]))
            raise ValueError(
                f"requested {count + 1} unique {split} articles, found {count}"
            )

    proof = module.verify_candidate_pool_availability(
        Mesh, parquet=[], pin_path=Path("pin")
    )
    assert proof["observed"] == {
        "dev": {"1200": 4126, "2400": 3940},
        "train": {"1200": 19436, "2400": 18604},
    }
    assert proof["train_candidate_count_by_prefix_chars"] == {
        "1200": 19436,
        "2400": 18604,
    }
    assert len(calls) == 4


def h_files(module: Any, tmp_path: Path) -> tuple[Path, Path]:
    cases = []
    for index in range(64):
        token = f"h-{index}"
        cases.append(
            {
                "id": token,
                "article_sha256": hashlib.sha256(token.encode()).hexdigest(),
                "split": "dev",
                "study_split": "candidate_validation",
                "prefix_bucket": module.BUCKETS[index // 32],
                "granite_prefix_quantile_stratum": module.STRATA[(index % 32) // 8],
            }
        )
    ids = [row["id"] for row in cases]
    candidate = {
        "schema": "olmo-granite-selected-layer-fresh-dev-preparation/v1",
        "selection_seed": 2026100304,
        "cases": cases,
        "case_ids": ids,
        "case_ids_sha256": module.canonical(ids),
        "article_sha256s": [row["article_sha256"] for row in cases],
        "article_sha256s_digest": module.canonical(
            [row["article_sha256"] for row in cases]
        ),
        "selection_outcome_blind": True,
        "availability_only": True,
        "model_forward_performed": False,
        "gpu_used": False,
        "network_used": False,
        "tensor_file_read": False,
        "source_or_native_values_loaded": False,
        "final_dev_frozen": False,
        **module.FLAGS,
    }
    candidate["payload_sha256"] = module.canonical(candidate)
    candidate_path = tmp_path / "fresh-dev-candidate-repair-v1.json"
    candidate_path.write_text(json.dumps(candidate))
    acceptance = {
        "schema": "olmo-granite-selected-layer-fresh-dev-independent-acceptance/v1",
        "verdict": "ACCEPT_FROZEN_FRESH_DEV_COHORT",
        "approved": True,
        "final_dev_frozen": True,
        "cases": 64,
        "candidate": module.binding(candidate_path),
        "ordered_case_ids_sha256": module.canonical(ids),
        **module.FLAGS,
    }
    acceptance_path = tmp_path / "fresh-dev-independent-acceptance-v1.json"
    acceptance_path.write_text(json.dumps(acceptance))
    return acceptance_path, candidate_path


def test_h_fresh_dev_gate_binds_exact_accepted_64(tmp_path: Path) -> None:
    module = load_preparer()
    acceptance, candidate = h_files(module, tmp_path)
    bindings, articles = module.validate_h_fresh_dev_prerequisite(acceptance, candidate)
    assert len(articles) == 64
    assert bindings["candidate"] == module.binding(candidate)
    changed = json.loads(acceptance.read_text())
    changed["final_dev_frozen"] = False
    acceptance.write_text(json.dumps(changed))
    with pytest.raises(module.AuditError, match="acceptance changed"):
        module.validate_h_fresh_dev_prerequisite(acceptance, candidate)


def test_actual_accepted_evidence_and_dependency_pins() -> None:
    module = load_preparer()
    inputs = json.loads((ROOT / "prospective-inputs-v1.json").read_text())
    accepted = module.validate_accepted_evidence(inputs)
    assert (
        accepted["training_result"]
        == inputs["accepted_evidence_bindings"]["training_result"]
    )
    assert (
        accepted["exact_pool_availability_failure"]
        == inputs["accepted_evidence_bindings"]["exact_pool_availability_failure"]
    )
    assert {
        name: module.binding(path)["sha256"]
        for name, path in module.dependency_paths().items()
    } == module.PINS
    original, dependencies, tokenizers, parquet, articles = (
        module.verified_data_dependencies()
    )
    assert original["corpus"]["pin"] == json.loads(
        (module.RESULTS / "data-scale-v1/corpus-pin.json").read_text()
    )
    assert set(tokenizers) == set(module.TOKENIZER_ALIASES)
    assert len(parquet) == 2
    assert {name: len(rows) for name, rows in articles.items()} == {
        "fit": 20,
        "generalization": 64,
        "extension": 576,
    }
    assert set(dependencies) == {
        *module.PINS,
        "original_cases",
        "accepted_qwen_granite_fit_cases",
        "accepted_qwen_granite_generalization_cases",
        "accepted_qwen_granite_coverage_extension_cases",
        "corpus_pin",
    }


def test_actual_prospective_review_and_h_exclusion_are_bound() -> None:
    module = load_preparer()
    observed = module.validate_prospective_inputs()
    assert observed["plan"]["sha256"] == module.PLAN_SHA256
    assert observed["prospective_inputs"]["sha256"] == module.INPUTS_SHA256
    assert observed["prospective_review"]["sha256"] == module.REVIEW_SHA256
    assert (
        observed["accepted_h_fresh_dev_acceptance"]["sha256"]
        == "776079277aba6691318cc461c82617f77d5695b664b11f4f2afc7601f7fbe966"
    )
    assert (
        observed["accepted_h_fresh_dev_candidate"]["sha256"]
        == "3725a03352df79184659cd400150652a9b7d19f89f7c9ba8d4db5ee0298fdb0b"
    )


def test_preparer_review_binds_new_study_and_exact_predecessor(
    tmp_path: Path,
) -> None:
    module = load_preparer()
    prospective = {
        "plan": module.binding(ROOT / "PLAN.md"),
        "prospective_inputs": module.binding(ROOT / "prospective-inputs-v1.json"),
        "prospective_review": {"path": "review", "bytes": 1, "sha256": "a" * 64},
        "accepted_initial_availability_failure": {"path": "initial", "bytes": 1, "sha256": "b" * 64},
        "accepted_exact_pool_availability_failure": {"path": "exact", "bytes": 1, "sha256": "c" * 64},
    }
    h_prerequisite = {
        "acceptance": {"path": "h-acceptance", "bytes": 1, "sha256": "d" * 64},
        "candidate": {"path": "h-candidate", "bytes": 1, "sha256": "e" * 64},
    }
    dependencies = {"mesh": {"path": "mesh", "bytes": 1, "sha256": "f" * 64}}
    tokenizers = {"qwen3": {"path": "tokenizer", "files": []}}
    parquet = [{"path": "corpus", "bytes": 1, "sha256": "1" * 64}]
    availability = {"schema": "availability", "selection_performed": False}
    observed = {
        "predecessor_preparer": module.binding(module.PREDECESSOR / "prepare_data_reservation_retry.py"),
        "predecessor_tests": module.binding(module.PREDECESSOR / "test_prepare_data_reservation_retry.py"),
        "predecessor_review": module.binding(module.PREDECESSOR / "data-preparer-reservation-retry-review-v1.json"),
        "predecessor_failure": module.binding(module.PREDECESSOR / "data-availability-reservation-retry-failure-v1.json"),
        "original_failure": module.binding(module.PREDECESSOR / "data-availability-failure-v1.json"),
        "repair_note": module.binding(module.PREDECESSOR / "SELECTION-RESERVATION-REPAIR.md"),
    }
    review = {
        "schema": "qwen-granite-coverage-960-data-preparer-review/v1",
        "verdict": "APPROVE_METADATA_ONLY_COVERAGE_960_PREPARER",
        "approved": True,
        "preparer": module.binding(ROOT / "prepare_data.py"),
        "tests": module.binding(ROOT / "test_prepare_data.py"),
        "plan": prospective["plan"],
        "prospective_inputs": prospective["prospective_inputs"],
        "prospective_plan_review": prospective["prospective_review"],
        "h_fresh_dev_acceptance": h_prerequisite["acceptance"],
        "h_fresh_dev_candidate": h_prerequisite["candidate"],
        "initial_availability_failure": prospective["accepted_initial_availability_failure"],
        "exact_pool_availability_failure": prospective["accepted_exact_pool_availability_failure"],
        "dependencies": dependencies,
        "tokenizers": tokenizers,
        "parquet_files": parquet,
        "candidate_pool_availability": availability,
        **observed,
        **module.FLAGS,
    }
    review_path = tmp_path / "review.json"
    review_path.write_text(json.dumps(review))
    review_binding, lineage = module.validate_preparer_review(
        review_path,
        prospective=prospective,
        h_prerequisite=h_prerequisite,
        dependencies=dependencies,
        tokenizers=tokenizers,
        parquet_files=parquet,
        availability=availability,
    )
    assert review_binding == module.binding(review_path)
    assert lineage == observed

    changed = copy.deepcopy(review)
    changed["predecessor_failure"]["sha256"] = "0" * 64
    review_path.write_text(json.dumps(changed))
    with pytest.raises(module.AuditError, match="preparer review changed"):
        module.validate_preparer_review(
            review_path,
            prospective=prospective,
            h_prerequisite=h_prerequisite,
            dependencies=dependencies,
            tokenizers=tokenizers,
            parquet_files=parquet,
            availability=availability,
        )


def test_fixed_960_counts_and_selected_row_algorithm_are_explicit() -> None:
    module = load_preparer()
    assert module.TRAIN_PER_STRATUM == 120
    assert module.TRAIN_CASES == 960
    assert module.SOURCE_CASES == 1024


def test_all_four_tokenizer_inventories_are_verified() -> None:
    module = load_preparer()
    original = json.loads(
        (module.RESULTS / "phi-granite-natural-pilot-v1/cases-v1.json").read_text()
    )
    observed = module.verify_tokenizers(original)
    assert set(observed) == set(module.TOKENIZER_ALIASES)


def test_publish_is_atomic_on_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = load_preparer()
    output = tmp_path / "data-audit-v1"
    original = module.write_once
    calls = 0

    def fail_second(path: Path, value: Any) -> None:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise OSError("forced")
        original(path, value)

    monkeypatch.setattr(module, "write_once", fail_second)
    with pytest.raises(OSError, match="forced"):
        module.publish_outputs(output, {"a": 1}, {"b": 2}, {"c": 3})
    assert not output.exists()
    assert not list(tmp_path.glob(".data-audit-v1-*"))
