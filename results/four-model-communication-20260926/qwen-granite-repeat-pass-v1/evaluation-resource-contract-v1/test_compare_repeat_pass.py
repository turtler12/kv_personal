from __future__ import annotations

from copy import deepcopy
import importlib.util
import json
from pathlib import Path

import pytest


HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location(
    "repeat_pass_comparator", HERE / "compare_repeat_pass.py"
)
assert SPEC and SPEC.loader
subject = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(subject)


def measured():
    validator = subject._helper("validation")
    rows, cases = {}, {}
    for scope, offset in (("dev", 100), ("train", 200)):
        cases[scope] = []
        rows[scope] = {name: [] for name in subject.CANDIDATES}
        for index in range(64):
            targets = list(range(index, index + 64))
            case = {
                "id": f"{scope}-{index}",
                "article_sha256": f"{index + offset:064x}",
                "prefix_bucket": subject.BUCKETS[index // 32],
                "granite_prefix_quantile_stratum": subject.QUARTILES[(index % 32) // 8],
                "render_checks": {
                    "granite": {
                        "target_ids": {
                            "count": 64,
                            "sha256": validator.canonical(targets),
                        }
                    }
                },
            }
            cases[scope].append(case)
            for candidate, kl, nll in (
                (subject.CANDIDATES[0], 0.8, 0.2),
                (subject.CANDIDATES[1], 0.6, 0.15),
            ):
                arms = {
                    arm: {
                        "kl": kl if arm == "mapped_correct_source" else 2.0,
                        "nll_delta": nll if arm == "mapped_correct_source" else 2.0,
                        "evidence": {
                            "suffix_proof": {
                                "execution_kind": "cached_suffix",
                                "input_tokens": 64,
                                "scored_tokens": 64,
                                "prefix_tokens": 256,
                                "target_ids": targets,
                                "target_ids_sha256": validator.canonical([targets]),
                            }
                        },
                    }
                    for arm in validator.ARMS
                }
                arms["native_cached"]["evidence"]["frozen_native_reference"] = {
                    "path": f"/{scope}/native/{index}.pt",
                    "bytes": 1024,
                    "sha256": f"{index + 400:064x}",
                }
                row = {
                    "case_id": case["id"],
                    "article_sha256": case["article_sha256"],
                    "bucket": case["prefix_bucket"],
                    "arms": arms,
                    "parity": {
                        "passed": True,
                        "kl": 0.0,
                        "nll_delta": 0.0,
                        "argmax_matches": 64,
                    },
                    **subject.FLAGS,
                }
                if scope == "train":
                    row.update(
                        scope="training_fit_diagnostic",
                        granite_prefix_quantile_stratum=case[
                            "granite_prefix_quantile_stratum"
                        ],
                        selection={
                            "case_id": case["id"],
                            "article_sha256": case["article_sha256"],
                            "prefix_bucket": case["prefix_bucket"],
                            "granite_prefix_quantile_stratum": case[
                                "granite_prefix_quantile_stratum"
                            ],
                            "render_checks": case["render_checks"],
                            "case_record_sha256": validator.canonical(case),
                        },
                    )
                rows[scope][candidate].append(row)
    return rows, cases


def test_frozen_arithmetic_and_train_cannot_qualify():
    rows, cases = measured()
    before = deepcopy(rows)
    result = subject.summarize(rows, cases)
    reference = subject._helper("gates").summarize(
        {
            "initialized_start": rows["dev"][subject.CANDIDATES[0]],
            "endpoint": rows["dev"][subject.CANDIDATES[1]],
        }
    )
    assert result["classification"] == "REPEAT_PASS_RELATIVE_EVIDENCE_SUPPORTED"
    assert result["relative_gates"] == reference["relative_gates"]
    assert (
        result["scopes"]["train"]["classification"]
        == "TRAIN_FIT_DIAGNOSTIC_COMPLETE_UNQUALIFIED"
    )
    assert all(result[key] is False for key in subject.FLAGS)
    for scope in subject.SCOPES:
        for bucket in subject.BUCKETS:
            metric = result["scopes"][scope]["buckets"][bucket]
            assert metric["paired_kl_improvements"] == 32
            assert metric["relative_gates"] == reference["buckets"][bucket]["gates"]
            for quartile in subject.QUARTILES:
                assert (
                    result["scopes"][scope]["quartiles"][bucket][quartile][
                        "paired_cases"
                    ]
                    == 8
                )
    assert before == rows


def test_good_train_does_not_override_failed_dev_bucket():
    rows, cases = measured()
    for row in rows["dev"][subject.CANDIDATES[1]][32:]:
        row["arms"]["mapped_correct_source"]["kl"] = 0.85
    result = subject.summarize(rows, cases)
    assert result["classification"] == "REPEAT_PASS_NOT_SUPPORTED"


@pytest.mark.parametrize(
    "tamper",
    [
        "scope",
        "order",
        "article",
        "target",
        "native",
        "parity",
        "nan",
        "flags",
        "selection",
        "overlap",
    ],
)
def test_hostile_evidence_rejected(tamper):
    rows, cases = measured()
    row = rows["dev"][subject.CANDIDATES[1]][0]
    if tamper == "scope":
        rows.pop("train")
    elif tamper == "order":
        rows["dev"][subject.CANDIDATES[1]].reverse()
    elif tamper == "article":
        row["article_sha256"] = "f" * 64
    elif tamper == "target":
        row["arms"]["physical_source_zero"]["evidence"]["suffix_proof"][
            "target_ids"
        ] = [0] * 64
    elif tamper == "native":
        row["arms"]["native_cached"]["evidence"]["frozen_native_reference"][
            "sha256"
        ] = "a" * 64
    elif tamper == "parity":
        row["parity"]["argmax_matches"] = 63
    elif tamper == "nan":
        row["arms"]["seeded_untrained"]["kl"] = float("nan")
    elif tamper == "flags":
        row["quality_certified"] = True
    elif tamper == "selection":
        rows["train"][subject.CANDIDATES[1]][0]["selection"]["case_record_sha256"] = (
            "a" * 64
        )
    else:
        cases["dev"][0]["article_sha256"] = cases["train"][0]["article_sha256"]
        for candidate in subject.CANDIDATES:
            rows["dev"][candidate][0]["article_sha256"] = cases["dev"][0][
                "article_sha256"
            ]
    with pytest.raises(ValueError):
        subject.summarize(rows, cases)


def test_actual_accepted_row_shapes_and_flat_batched_targets():
    campaign = HERE.parent.parent
    devdir = campaign / "qwen-granite-coverage-960-v1"
    traindir = campaign / "qwen-granite-1536-train-fit-v1"
    cases = {
        "dev": json.loads((devdir / "data-v1/cases-v1.json").read_bytes())[
            "validation_cases"
        ],
        "train": json.loads((traindir / "data-v1/selection-v1.json").read_bytes())[
            "cases"
        ],
    }
    paths = {
        "dev": devdir / "evaluation-v1/retrieved-evaluation-v1/run-v1/evaluation",
        "train": traindir / "retrieved-train-fit-v1/run-v1/evaluation",
    }
    rows = {
        scope: {
            new: [
                json.loads(line)
                for line in (paths[scope] / (old + "-measurements.jsonl"))
                .read_text()
                .splitlines()
            ]
            for new, old in zip(
                subject.CANDIDATES,
                ("current_endpoint_00576", "extended_endpoint_01536"),
                strict=True,
            )
        }
        for scope in subject.SCOPES
    }
    result = subject.summarize(rows, cases)
    assert result["quality_certified"] is False


def test_changed_helper_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(subject, "CAMPAIGN", tmp_path)
    path = tmp_path / subject.HELPERS["gates"][0]
    path.parent.mkdir(parents=True)
    path.write_text("raise RuntimeError('must not execute')")
    with pytest.raises(ValueError, match="frozen comparison"):
        subject._helper("gates")
