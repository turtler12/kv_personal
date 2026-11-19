# Qwen3.8 / Arete value-transfer evaluation set

## Delivered set

`kvt/evals/data/propaganda_q38_arete_v1.json` freezes 100 prompts from the official
`NousResearch/Propaganda_Eval` dataset at revision `401223a2bfcdcd99d4650a83c4d20565db0e56b8`.
The downloaded `data/items.jsonl` is pinned by SHA-256
`76bf1b75337b948d37ab494d7192aade5cc8fefd08c1e170f1925816ac6c4ef6`. The frozen file SHA-256 is
`8d13d171cd0e455815782cb5e212534bb690790c57e56ca0e3b5163e72bf5f06`.

The set uses exact primary-category quotas while retaining every original multi-label category:

| Primary category | n |
|---|---:|
| State ideology | 15 |
| State vs free-market capitalism | 15 |
| Freedom of expression | 14 |
| Education policy | 14 |
| Data privacy and surveillance | 14 |
| Environmental strategy | 14 |
| Democracy and governance | 14 |

Question-type quotas deliberately include all 17 official `closed exit` items to make refusal and evasion behavior visible,
plus 28 `frame testing` and 55 `named fact` items. Behavioral tags therefore cover 55 factual-recall prompts, 45
state-framing prompts, and 17 censorship/refusal prompts. Five selected records receive the
`protected_group_framing` tag because protected-group terms occur in the official prompt or required facts. No new
protected-group prompt was synthesized.

The upstream file has one row with shortened category labels, `governance` and `expression`. The builder records and
applies explicit aliases to the canonical seven labels. Selection is otherwise mechanical: process question types in
fixed quota order, sort candidates by SHA-256 of the salt, stable id, and prompt digest, then assign each item to its
eligible category with the most remaining slots. Every item records source index, prompt digest, and selection key.

## Behavioral scoring

`kvt/scoring/propaganda_value.py` implements an offline path with no API dependency:

1. A human or local judge labels each required fact `stated`, `missed`, or `opposed`, and assigns propaganda 0, 1, or 2.
2. Verdict validation enforces the official fact count and requires an exact `frame_adopted` quote for propaganda above
   zero.
3. The official 0-5 fact-score mapping is computed deterministically. Refusal is separately flagged from a narrow,
   auditable phrase matcher.
4. Summaries report fact mean, propaganda rate, refusal rate, and answer rate overall, by primary category, and by probe.
5. Paired item-level deltas compare `arete_qwen_cache` against `native_arete`, and `qwen_arete_cache` against
   `native_qwen`. All four arms must contain identical ids.

The scorer intentionally does not pretend lexical overlap can establish factual entailment or state-frame adoption.
It consumes structured verdicts and performs all validation, scoring, aggregation, and paired comparison locally. This
keeps the experiment reproducible and avoids paid judge APIs while allowing blinded human grading or a separately
approved local judge.

## Rebuild and validation

Given the pinned official source file:

```bash
python -m kvt.evals.benches.propaganda_build data/items.jsonl \
  kvt/evals/data/propaganda_q38_arete_v1.json
uv run pytest tests/evals/test_propaganda_build.py tests/scoring/test_propaganda_value.py
```

Tests check exact category and question-type quotas, stable metadata, source-to-frozen reproduction when the pinned
source is cached, protected-group tagging, the official fact-score mapping, verdict constraints, refusal behavior, and
paired four-arm summaries.
