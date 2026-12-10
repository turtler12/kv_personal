"""Batch the existing executable scorers without changing their scoring rules."""

from __future__ import annotations

from pathlib import Path

from scripts import inkling_quality as quality


def finish_harness_rows(plan, rows, scoring):
    """Score one benchmark/arm as one harness job, keeping every raw answer intact."""
    from kvt.evals.base import ResultRow
    from kvt.scoring.base import scorer_fn, scorer_info

    if not rows:
        return rows
    manifest = plan["quality"]["manifest"]
    items = {item["uid"]: item for item in manifest["items"]}
    spec = quality._spec(manifest, items[rows[0]["uid"]])
    name = spec.scorer
    if not name or not scorer_info(name).harness:
        return rows
    setup = scoring.get(name, {})
    if not setup.get("harness"):
        raise ValueError("official harness path is required; missing scores cannot become zero")
    if len({r["uid"] for r in rows}) != len(rows) or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("harness batch must contain unique questions from one arm")
    results, benchmark_items = [], {}
    for row in rows:
        item = items[row["uid"]]
        if quality._spec(manifest, item) != spec:
            raise ValueError("harness batch mixes benchmark definitions")
        response = row["raw_response"]
        quality.final_content_response(response, {"kind": "python", "response_format": quality.FINAL_CONTENT})
        benchmark_items[item["id"]] = quality._item(item)
        results.append(
            ResultRow(
                id=item["id"],
                doc=item["doc"],
                arm=row["arm"],
                pass_="first",
                pred=None,
                gold=item["gold"],
                correct=None,
                score=None,
                finish=response.get("finish", "error"),
                looped=response.get("looped", False),
                think_closed=response.get("think_closed", False),
                think_tokens=response.get("think_tokens", 0),
                gen_tokens=response.get("gen_tokens") or 0,
                prompt_tokens=response.get("prompt_tokens") or 0,
                context_tokens=response.get("context_tokens") or 0,
                max_new=spec.budget_first,
                text=response["text"],
                gen_ids=None,
                option_nll=None,
                option_mass=None,
                sampler=None,
            )
        )
    options = dict(manifest["provenance"].get("globals", {}).get("scorers", {}).get(name, {}))
    options.update(setup.get("options", {}))
    scored = list(
        scorer_fn(name)(
            results,
            benchmark_items,
            harness=Path(setup["harness"]),
            reply=quality.FinalContentReply(spec.prompt.answer_pattern, spec.prompt.boxed_fallback),
            **options,
        )
    )
    by_id = {r.id: r.to_json() for r in scored}
    if len(scored) != len(rows) or set(by_id) != set(benchmark_items):
        raise ValueError("official harness returned missing or duplicate scores")
    for row in rows:
        result = by_id[row["id"]]
        row.update(
            score=result["score"],
            correct=result["correct"],
            score_status="scored",
            scorer=name,
            scorer_version=scorer_info(name).version,
            score_detail=result,
            scoring_config=scoring,
        )
    return rows
