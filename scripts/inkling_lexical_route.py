"""Decide whether the selected verbatim evidence concentrates the query's lexical matches."""

import argparse
import hashlib
import json
import math
from pathlib import Path

POLICY = {
    "name": "bounded-lexical-concentration-v1",
    "min_context": 1024,
    "minimum_score_mass": 0.75,
    "minimum_density_lift": 1.5,
    "decision_before_any_model_forward": True,
}


def route(ranking, spans, head, end):
    if end - head < POLICY["min_context"]:
        return dict(route="native", reason="short")
    if not ranking or ranking[0]["range"][0] != head or ranking[-1]["range"][1] != end:
        raise ValueError("incomplete lexical ranking")
    lengths = [b - a for a, b in spans]
    if (
        not spans
        or any(a < head or a >= b or b > end for a, b in spans)
        or any(b > c for (_, b), (c, _) in zip(spans[:-1], spans[1:], strict=True))
    ):
        raise ValueError("invalid evidence spans")
    total, captured, previous, cursor = [], [], head, 0
    for row in ranking:
        a, b = row["range"]
        score = row["score"]
        if a != previous or b <= a or not math.isfinite(score) or score < 0:
            raise ValueError("invalid lexical cell")
        previous = b
        while cursor < len(spans) and spans[cursor][1] <= a:
            cursor += 1
        j, overlap = cursor, 0
        while j < len(spans) and spans[j][0] < b:
            overlap += min(b, spans[j][1]) - max(a, spans[j][0])
            j += 1
        captured.append(score * overlap)
        total.append(score * (b - a))
    mass = math.fsum(captured) / math.fsum(total) if math.fsum(total) else 0.0
    coverage = sum(lengths) / (end - head)
    lift = mass / coverage
    translated = mass >= POLICY["minimum_score_mass"] and lift >= POLICY["minimum_density_lift"]
    return dict(
        route="transfer" if translated else "native",
        reason="concentrated" if translated else "diffuse",
        lexical_score_mass=mass,
        evidence_fraction=coverage,
        density_lift=lift,
    )


def freeze(native, sources):
    from kvt_vllm.inkling_transfer import digest

    long_jobs = {j["uid"]: j for p in sources for j in p["items"]}
    if len(long_jobs) != sum(len(p["items"]) for p in sources):
        raise ValueError("overlapping source manifests")
    result = {}
    for j in native["items"]:
        b = j["boundary"]
        h, e = b["native_head_tokens"], j["prefix_length"]
        if e - h < POLICY["min_context"]:
            d = route([], [], h, e)
        else:
            other = long_jobs.pop(j["uid"])["selective"]
            if other["original_input_ids_sha256"] != digest(b["input_ids"]) or other["original_context"] != [h, e]:
                raise ValueError("original input mismatch")
            d = route(other["evidence_ranking"], other["small_native_evidence_spans"], h, e)
        result[j["uid"]] = dict(**d, input_tokens=len(b["input_ids"]), original_sha256=digest(b["input_ids"]))
    if long_jobs or len(result) != len(native["items"]):
        raise ValueError("source population mismatch")
    return dict(
        policy=POLICY,
        original_plan_sha256=native["plan_sha256"],
        source_plan_sha256=[p["plan_sha256"] for p in sources],
        routes=result,
        code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("long", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    record = freeze(json.loads(args.original.read_text()), [json.loads(p.read_text()) for p in args.long])
    with args.output.open("x") as f:
        json.dump(record, f, sort_keys=True, indent=2)
