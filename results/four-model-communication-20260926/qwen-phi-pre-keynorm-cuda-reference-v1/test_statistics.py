import copy
import importlib.util
from pathlib import Path

import pytest
import torch

spec = importlib.util.spec_from_file_location(
    "pre_keynorm_stats_test", Path(__file__).with_name("pre_keynorm_statistics.py")
)
assert spec and spec.loader
stats = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stats)
torch.set_num_threads(2)


def score(value, n):
    return {
        "documents": n,
        "samples_per_document": 8,
        "sse": (1 - value) * n,
        "total": float(n),
        "pooled_r2": value,
        "document_r2": [value] * n,
        "article_macro_r2": value,
    }


def layers(n=32):
    return [
        {
            arm: {"eval": {"k": score(k, n), "v": score(v, n)}}
            for arm, k, v in (
                ("A", 0.2, 0.2),
                ("C", 0.205, 0.2),
                ("T", 0.25, 0.2),
                ("R", 0.2, 0.2),
            )
        }
        for _ in range(32)
    ]


def test_positive_requires_both_splits_and_all_false_flags():
    selection = stats.summarize(layers(), torch, split="selection")
    outer = stats.summarize(layers(64), torch, split="outer")
    result = stats.classify_signal(selection, outer)
    assert result["classification"] == "NATIVE_PRE_KEYNORM_INFORMATION_LINEAR_SIGNAL"
    assert all(result[key] is False for key in stats.FLAGS)
    outer["passed"] = False
    assert stats.classify_signal(selection, outer)["classification"].endswith(
        "NOT_SUPPORTED"
    )


@pytest.mark.parametrize(
    "baseline,channel,value",
    [
        ("A", "k", 0.245),
        ("C", "k", 0.245),
        ("A", "v", 0.22),
        ("C", "v", 0.22),
        ("R", "k", 0.249),
    ],
)
def test_each_comparison_can_reject(baseline, channel, value):
    rows = layers()
    for row in rows:
        row[baseline]["eval"][channel] = score(value, 32)
    assert stats.summarize(rows, torch, split="selection")["passed"] is False


def test_article_bootstrap_rejects_uncertain_gain_and_reuses_indices():
    rows = layers()
    values = [-0.5] * 16 + [1.0] * 16
    for row in rows:
        s = row["T"]["eval"]["k"]
        s["document_r2"] = values
        s["article_macro_r2"] = 0.25
    result = stats.summarize(rows, torch, split="selection")
    assert result["comparisons"]["T_minus_A"]["k"]["mean"] > 0.02
    assert not result["criteria"]["T_minus_A_k_lower_positive"]
    assert (
        result["bootstrap"]["indices_sha256"]
        == stats.summarize(layers(), torch, split="selection")["bootstrap"][
            "indices_sha256"
        ]
    )


def test_positive_layer_requirement_is_independent_of_mean():
    rows = layers()
    for i, row in enumerate(rows):
        row["T"]["eval"]["k"] = score(0.4 if i < 19 else 0.2, 32)
    result = stats.summarize(rows, torch, split="selection")
    assert result["comparisons"]["T_minus_A"]["k"]["mean"] > 0.02
    assert not result["criteria"]["T_minus_A_k_positive_layers_ge_20"]


@pytest.mark.parametrize("mutation", ["nan", "macro", "pooled", "inventory", "seed"])
def test_invalid_evidence_rejected(mutation):
    rows = copy.deepcopy(layers())
    kw: dict = {"split": "selection"}
    if mutation == "nan":
        rows[0]["T"]["eval"]["k"]["document_r2"][0] = float("nan")
    elif mutation == "macro":
        rows[0]["T"]["eval"]["k"]["article_macro_r2"] += 0.1
    elif mutation == "pooled":
        rows[0]["T"]["eval"]["k"]["pooled_r2"] += 0.1
    elif mutation == "inventory":
        rows.pop()
    elif mutation == "seed":
        kw["bootstrap_seed"] = 3
    with pytest.raises(ValueError):
        stats.summarize(rows, torch, **kw)
