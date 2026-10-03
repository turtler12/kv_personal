"""Strict coverage, logit replay and descriptive TRAIN intervention summaries."""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch

ARMS = ("native", "mapped", "fact_hybrid", "nonfact_hybrid", "native_clone")
TOLERANCE = 1e-5


def schedule(cases: list[dict[str, Any]]) -> list[tuple[str, int, str]]:
    result = []
    for index, case in enumerate(cases):
        for repeat in range(2):
            offset = (index + repeat) % len(ARMS)
            for arm in ARMS[offset:] + ARMS[:offset]:
                result.append((case["id"], repeat, arm))
    return result


def summarize(values: list[float]) -> dict[str, Any]:
    array = np.asarray(values, dtype=np.float64)
    if not len(array) or not np.isfinite(array).all():
        raise ValueError("summary needs nonempty finite values")
    rng = np.random.default_rng(20261008)
    means = array[rng.integers(0, len(array), size=(10000, len(array)))].mean(axis=1)
    return {
        "cases": len(array), "mean": float(array.mean()), "median": float(np.median(array)),
        "positive": int((array > 0).sum()), "zero": int((array == 0).sum()),
        "negative": int((array < 0).sum()),
        "mean_percentile_95_ci": np.quantile(means, [0.025, 0.975]).tolist(),
    }


def score_rows(
    cases: list[dict[str, Any]], rows: list[dict[str, Any]], output: Path,
    *, expected_vocab: int,
) -> dict[str, Any]:
    if (len(cases) != 24 or len({case["base_id"] for case in cases}) != 24
            or len({case["id"] for case in cases}) != 24):
        raise ValueError("diagnostic requires the 24 distinct prepared bases")
    expected = schedule(cases)
    actual = [(row["case_id"], row["repeat"], row["arm"]) for row in rows]
    if actual != expected or len({row["execution_id"] for row in rows}) != 240:
        raise ValueError("diagnostic coverage/order/execution identity changed")
    by_id = {case["id"]: case for case in cases}
    cache: dict[tuple[str, int, str], tuple[dict[str, Any], torch.Tensor]] = {}
    paths: set[Path] = set()
    for row in rows:
        case = by_id[row["case_id"]]
        for field in ("base_id", "bucket", "placement"):
            if row[field] != case[field]:
                raise ValueError(f"row case metadata changed: {field}")
        if type(row["repeat"]) is not int or type(row["terminated"]) is not bool:
            raise ValueError("repeat/termination types changed")
        binding = row["logits"]
        path = (output / binding["path"]).resolve()
        if (not path.is_relative_to(output.resolve()) or path in paths
                or not path.is_file()):
            raise ValueError("logit path escapes output, repeats or is missing")
        paths.add(path)
        raw = path.read_bytes()
        if (len(raw) != binding["bytes"]
                or hashlib.sha256(raw).hexdigest() != binding["sha256"]):
            raise ValueError("saved logits binding changed")
        logits = torch.load(path, map_location="cpu", weights_only=True)
        if (not isinstance(logits, torch.Tensor) or list(logits.shape) != [expected_vocab]
                or logits.dtype != torch.float32 or not bool(torch.isfinite(logits).all())
                or binding["shape"] != [expected_vocab] or binding["dtype"] != "torch.float32"):
            raise ValueError("saved logits must be a finite CPU FP32 vocabulary vector")
        gold = row["first_gold_token_id"]
        if (type(gold) is not int or not 0 <= gold < logits.numel()
                or gold != case["gold_first_token_id"]):
            raise ValueError("gold token identity is invalid")
        nll = float(-torch.log_softmax(logits, -1)[gold])
        reported = row["gold_first_token_nll"]
        if not math.isfinite(reported) or abs(nll - reported) > 1e-7:
            raise ValueError("gold NLL does not replay from saved logits")
        if row["prefix_tokens"] != case["target_prefix_tokens"]:
            raise ValueError("prefix geometry changed")
        if row["suffix_tokens"] != case["target_suffix_tokens"]:
            raise ValueError("suffix geometry changed")
        cache[(case["id"], row["repeat"], row["arm"])] = row, logits

    parity = []
    for case in cases:
        comparisons = [((case["id"], 0, arm), (case["id"], 1, arm), "repeat")
                       for arm in ARMS]
        comparisons += [((case["id"], repeat, "native"),
                         (case["id"], repeat, "native_clone"), "native_clone")
                        for repeat in range(2)]
        for left, right, kind in comparisons:
            a, x = cache[left]
            b, y = cache[right]
            maximum = float((x - y).abs().max())
            nll_delta = abs(a["gold_first_token_nll"] - b["gold_first_token_nll"])
            passed = (maximum <= TOLERANCE and nll_delta <= TOLERANCE
                      and a["generated_ids"] == b["generated_ids"]
                      and a["generated_text"] == b["generated_text"]
                      and a["terminated"] == b["terminated"]
                      and a["first_gold_token_id"] == b["first_gold_token_id"])
            parity.append({"case_id": case["id"], "kind": kind, "left": list(left),
                           "right": list(right), "max_abs_logits": maximum,
                           "gold_nll_delta": nll_delta, "passed": passed})
    per_case = []
    for case in cases:
        nlls, exact = {}, {}
        for arm in ARMS:
            pair = [cache[(case["id"], repeat, arm)][0] for repeat in range(2)]
            nlls[arm] = sum(row["gold_first_token_nll"] for row in pair) / 2
            exact[arm] = sum(row["terminated"] and
                             row["generated_text"].strip().lower() == case["answer"]
                             for row in pair) / 2
        effects = {f"mapped_minus_{arm}": nlls["mapped"] - nlls[arm]
                   for arm in ("fact_hybrid", "nonfact_hybrid", "native_clone")}
        effects["nonfact_minus_fact"] = nlls["nonfact_hybrid"] - nlls["fact_hybrid"]
        per_case.append({"case_id": case["id"], "base_id": case["base_id"],
                         "bucket": case["bucket"], "placement": case["placement"],
                         "nll": nlls, "exact_eos": exact, "effects": effects})
    strata = {"all": per_case}
    strata.update({str(bucket): [row for row in per_case if row["bucket"] == bucket]
                   for bucket in (90, 256, 512, 1024)})
    summaries = {}
    for label, group in strata.items():
        summaries[label] = {
            "effects": {key: summarize([row["effects"][key] for row in group])
                        for key in per_case[0]["effects"]},
            "exact_eos_rate": {arm: sum(row["exact_eos"][arm] for row in group) / len(group)
                               for arm in ARMS},
        }
    return {
        "schema": "cross-family-mechanism-descriptive-score/v1",
        "rows": len(rows), "independent_bases": 24, "repeats": 2,
        "numerical_validity_passed": all(row["passed"] for row in parity),
        "parity": parity, "per_case": per_case, "summaries": summaries,
        "bootstrap_seed": 20261008, "bootstrap_resamples": 10000,
        "quality_certified": False, "route_qualification": False,
        "scope": "TRAIN-only oracle diagnostic; provenance/lifecycle reviewed separately",
    }
