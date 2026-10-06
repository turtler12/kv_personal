from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import pytest

HERE = Path(__file__).resolve().parent


def load(name: str = "repeat_pass_fresh_dev_test") -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, HERE / "prepare_fresh_dev.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def binding(path: Path) -> dict[str, object]:
    raw = path.read_bytes()
    return {
        "path": str(path.resolve()),
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def reviewed(module: ModuleType, path: Path) -> str:
    value = {
        "schema": "qwen-granite-repeat-pass-fresh-dev-preparer-review/v1",
        "verdict": "APPROVE_METADATA_ONLY_REPEAT_PASS_FRESH_DEV_PREPARER",
        "approved": True,
        "preparer": binding(HERE / "prepare_fresh_dev.py"),
        "tests": binding(HERE / "test_prepare_fresh_dev.py"),
        "plan": binding(HERE / "PLAN.md"),
        "prospective_inputs": binding(HERE / "prospective-inputs-v1.json"),
        "prospective_plan_review": binding(HERE / "prospective-plan-review-v1.json"),
        "qwen_preparer": binding(module.QWEN_PREPARER),
        "qwen_tests": binding(module.QWEN_TESTS),
        **module.FLAGS,
    }
    raw = (json.dumps(value, indent=2, sort_keys=True) + "\n").encode()
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def test_real_approved_plan_inputs_and_evidence_validate(tmp_path: Path) -> None:
    module = load("repeat_pass_real_inputs")
    review = tmp_path / "review.json"
    digest = reviewed(module, review)
    validated = module.validate_inputs(review, digest)
    assert validated["train"] == {
        "cases": 960,
        "training_order_sha256": module.TRAIN_ORDER_SHA256,
        "training_ids_sha256": validated["train"]["training_ids_sha256"],
    }
    assert len(validated["h_articles"]) == 64
    plan_review = json.loads(module.PLAN_REVIEW.read_bytes())
    prospective = json.loads(module.INPUTS.read_bytes())
    assert plan_review["schema"] == "qwen-granite-repeat-pass-plan-review/v1"
    assert prospective["schema"] == "qwen-granite-repeat-pass-prospective-inputs/v1"
    assert all(prospective[key] is False for key in module.FLAGS)


def test_single_dev_kernel_uses_new_seed_and_no_train_selection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = load("repeat_pass_single_kernel")
    calls: list[dict[str, object]] = []

    def select(*_args, **kwargs):
        calls.append(kwargs)
        return []

    qwen = SimpleNamespace(SELECTION_SEED=0, select_matched_prefix_pools=select)
    coverage = SimpleNamespace(
        SEED=0, reference_quartiles=lambda _original: {"proof": True}
    )
    original = {
        "tokenizers": {"qwen3": {"path": "/tokenizer"}},
        "corpus": {"pin": {"files": []}},
    }
    monkeypatch.setattr(
        module,
        "selection_dependencies",
        lambda _qwen: {
            "modules": {
                "coverage_prepare": coverage,
                "original_prepare": object(),
                "rendering": object(),
                "mesh_data": object(),
            },
            "original": original,
            "dependencies": {},
            "tokenizers_proof": {},
            "parquet_proof": [],
            "accepted_articles": {},
        },
    )
    fake_transformers = SimpleNamespace(
        AutoTokenizer=SimpleNamespace(from_pretrained=lambda *_args, **kwargs: kwargs)
    )
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    rows, _ = module.select_dev({"qwen": qwen}, {"exposed"})
    assert rows == [] and len(calls) == 1
    assert qwen.SELECTION_SEED == coverage.SEED == 2026100305
    assert calls[0]["split"] == "dev"
    assert calls[0]["study_split"] == "candidate_validation"
    assert calls[0]["per_stratum"] == 8
    assert calls[0]["candidate_pools"] == {1200: 3900, 2400: 3900}
    assert calls[0]["unavailable"] == {"exposed"}


def exposure_root(module: ModuleType, tmp_path: Path) -> Path:
    results = tmp_path / "results"
    for relative in module.EMPTY_RELATIVE_PATHS:
        path = results / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"")
    setattr(module, "RESULTS", results)
    setattr(module, "OUTPUT", results / "study/data-v1/fresh-dev-cases-v1.json")
    return results


def test_exposure_inventory_collects_cases_and_articles(
    tmp_path: Path,
) -> None:
    module = load("repeat_pass_exposure")
    results = exposure_root(module, tmp_path)
    article = "a" * 64
    (results / "exposure.json").write_text(
        json.dumps({"cases": [{"id": "case-1", "article_sha256": article}]})
    )
    articles, cases, inputs = module.exposure_inventory()
    assert articles == {article}
    assert cases == {"case-1"}
    assert len(inputs) == 1 + len(module.EMPTY_RELATIVE_PATHS)


def test_exposure_inventory_rejects_unknown_identity_and_unreviewed_empty(
    tmp_path: Path,
) -> None:
    module = load("repeat_pass_hostile_exposure")
    results = exposure_root(module, tmp_path)
    (results / "ambiguous.json").write_text(
        json.dumps({"article_candidate_hash": "a" * 64, "case_ids": ["case-1"]})
    )
    with pytest.raises(module.PreparationError, match="unknown article"):
        module.exposure_inventory()
    (results / "ambiguous.json").unlink()
    (results / "exposure.json").write_text(
        json.dumps({"article_sha256": "a" * 64, "case_id": "case-1"})
    )
    (results / "unknown-empty.jsonl").write_bytes(b"")
    with pytest.raises(module.PreparationError, match="unreviewed empty"):
        module.exposure_inventory()


@pytest.mark.parametrize(("suffix", "broken"), [(".json", False), (".jsonl", True)])
def test_exposure_inventory_rejects_relevant_symlinks(
    tmp_path: Path, suffix: str, broken: bool
) -> None:
    module = load("repeat_pass_symlink_exposure_" + suffix[1:])
    results = exposure_root(module, tmp_path)
    target = results / ("missing" + suffix)
    if not broken:
        target.write_text(json.dumps({"article_sha256": "a" * 64, "case_id": "case-1"}))
    (results / ("linked" + suffix)).symlink_to(target)
    with pytest.raises(module.PreparationError, match="symlink exposure metadata"):
        module.exposure_inventory()


def test_h_cohort_tamper_is_rejected() -> None:
    module = load("repeat_pass_h_tamper")
    candidate, candidate_binding = module.read_json(module.CURRENT_H_CASES)
    acceptance, _ = module.read_json(module.CURRENT_H_ACCEPTANCE)
    assert len(module.validate_h_cohort(candidate, acceptance, candidate_binding)) == 64
    changed = copy.deepcopy(candidate)
    changed["cases"][0]["article_sha256"] = "0" * 64
    with pytest.raises(module.PreparationError, match="H cohort"):
        module.validate_h_cohort(changed, acceptance, candidate_binding)


def test_train_order_or_source_manifest_tamper_is_rejected() -> None:
    module = load("repeat_pass_train_tamper")
    inputs = json.loads(module.INPUTS.read_bytes())["accepted_evidence_bindings"]
    cases = json.loads(Path(inputs["coverage_960_cases"]["path"]).read_bytes())
    manifest = json.loads(
        Path(inputs["coverage_960_source_manifest"]["path"]).read_bytes()
    )
    assert module.validate_train_contract(cases, manifest)["cases"] == 960
    changed = copy.deepcopy(cases)
    changed["training_order"][0]["case_id"] = "replacement"
    with pytest.raises(module.PreparationError, match="TRAIN order"):
        module.validate_train_contract(changed, manifest)


@pytest.mark.parametrize(
    ("missing", "message"),
    [
        ("fit", "accepted fit"),
        ("generalization", "accepted generalization"),
        ("extension", "accepted extension"),
        ("train", "fixed TRAIN960"),
        ("h", "current H cohort"),
    ],
)
def test_payload_rejects_authoritative_exposure_omission_before_selection(
    monkeypatch: pytest.MonkeyPatch, missing: str, message: str
) -> None:
    module = load("repeat_pass_payload_hostile")
    articles = {
        "fit": {"a" * 64},
        "generalization": {"b" * 64},
        "extension": {"c" * 64},
        "train": {"d" * 64},
        "h": {"e" * 64},
    }
    exposed = set().union(*articles.values()) - articles[missing]
    monkeypatch.setattr(
        module,
        "exposure_inventory",
        lambda: (exposed, {"historical-case"}, [{"path": "exposure"}]),
    )
    monkeypatch.setattr(
        module,
        "selection_dependencies",
        lambda _qwen: {
            "accepted_articles": {
                key: articles[key] for key in ("fit", "generalization", "extension")
            }
        },
    )

    def forbidden_selection(*_args, **_kwargs):
        raise AssertionError("selection must not run before exposure closure passes")

    monkeypatch.setattr(module, "select_dev", forbidden_selection)
    with pytest.raises(module.PreparationError, match=message):
        module.build_payload(
            {
                "h_articles": articles["h"],
                "train_articles": articles["train"],
                "qwen": object(),
                "train": {},
                "receipt": {},
            }
        )


def test_payload_rejects_selected_case_overlap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = load("repeat_pass_payload_case_overlap")
    required = {key: {key[0] * 64} for key in ("fit", "generalization", "extension")}
    train_articles = {"t" * 64}
    h_articles = {"h" * 64}
    exposed = set().union(*required.values(), train_articles, h_articles)
    row = {
        "id": "historical-case",
        "article_sha256": "z" * 64,
        "split": "dev",
        "study_split": "candidate_validation",
        "prefix_bucket": "approximately-256",
        "granite_prefix_quantile_stratum": "q1",
    }
    monkeypatch.setattr(
        module,
        "exposure_inventory",
        lambda: (exposed, {"historical-case"}, [{"path": "exposure"}]),
    )
    monkeypatch.setattr(
        module,
        "selection_dependencies",
        lambda _qwen: {"accepted_articles": required},
    )
    monkeypatch.setattr(module, "select_dev", lambda *_args: ([row] * 64, {}))
    with pytest.raises(module.PreparationError, match="fresh DEV identity"):
        module.build_payload(
            {
                "h_articles": h_articles,
                "train_articles": train_articles,
                "qwen": object(),
                "train": {},
                "receipt": {},
            }
        )


def test_write_once_is_exclusive_and_main_requires_explicit_action(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = load("repeat_pass_write_once")
    output = tmp_path / "data-v1/fresh-dev-cases-v1.json"
    monkeypatch.setattr(module, "OUTPUT", output)
    module.write_once(output, {"value": 1})
    with pytest.raises(module.PreparationError, match="already exists"):
        module.write_once(output, {"value": 2})
    with pytest.raises(SystemExit):
        module.main([])
