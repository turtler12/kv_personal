"""Score the held-out boundary used by the repository's stage-one ridge recipe."""

import math
from collections import Counter
from pathlib import Path
from statistics import fmean

from scripts.inkling_day1_documents import FAMILIES
from scripts.inkling_ridge_capture import documents


def selection_cases(path: Path, *, length: int = 32768) -> list[dict]:
    """Map the first L−2 IDs, process the penultimate ID natively, predict the last."""
    if length < 3:
        raise ValueError("a selection document needs at least three tokens")
    rows = [r for r in documents(path, length=length) if r["split"] in {"select", "selection"}]
    if Counter(row["family"] for row in rows) != Counter(FAMILIES):
        raise ValueError("day-one selection requires one held-out document from each of the six families")
    cases = []
    for row in rows:
        ids = row["input_ids"]
        cases.append({"id": row["id"], "family": row["family"], "prompt_ids": ids[:-1],
                      "prefix_length": len(ids) - 2, "target_token_id": ids[-1],
                      "input_ids_sha256": row["input_ids_sha256"]})
    return cases


def boundary_score(case: dict, raw_logprobs: dict) -> dict:
    """Read an actual Small next-token logprob for the held-out token, including when it ranks below top-k."""
    token = case["target_token_id"]
    value = raw_logprobs.get(token)
    if value is None:
        raise ValueError("the model did not return the held-out token's log probability")
    value = float(value.logprob)
    if not math.isfinite(value) or value > 0:
        raise ValueError("invalid held-out token log probability")
    return {"id": case["id"], "family": case["family"], "input_ids_sha256": case["input_ids_sha256"],
            "prefix_length": case["prefix_length"], "target_token_id": token, "nll": -value}


def selection_report(cases: list[dict], native: list[dict], mapped: list[dict]) -> dict:
    """Pair six real native and translated NLLs; reject missing, duplicate or mismatched boundaries."""
    expected = {c["id"]: c for c in cases}
    if len(expected) != 6 or len(cases) != 6 or Counter(c["family"] for c in cases) != Counter(FAMILIES):
        raise ValueError("expected the frozen six selection documents")
    scores = []
    for arm in (native, mapped):
        entries = {r["id"]: r for r in arm}
        if len(arm) != len(expected) or set(entries) != set(expected):
            raise ValueError("incomplete or duplicate selection scores")
        for uid, record in entries.items():
            case = expected[uid]
            if any(record[k] != case[k] for k in ("family", "input_ids_sha256", "prefix_length", "target_token_id")):
                raise ValueError("selection document or boundary mismatch")
            if not math.isfinite(record["nll"]) or record["nll"] < 0:
                raise ValueError("invalid selection NLL")
        scores.append(entries)
    pairs = [{"id": uid, "family": case["family"], "input_ids_sha256": case["input_ids_sha256"],
              "native_small_nll": scores[0][uid]["nll"], "mapped_nll": scores[1][uid]["nll"]}
             for uid, case in expected.items()]
    native_mean = fmean(p["native_small_nll"] for p in pairs)
    mapped_mean = fmean(p["mapped_nll"] for p in pairs)
    return {"metric": "last-token negative log likelihood (nats)", "documents": pairs,
            "native_small_mean_nll": native_mean, "mapped_mean_nll": mapped_mean,
            "mapped_minus_small_nats": mapped_mean - native_mean}
