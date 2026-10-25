# Datamix round 4: token identity x copy-dense data (Qwen3 1.7B -> 8B)

2026-10-23, branch `datamix`, pipeline `configs/pipelines/datamix-8b.toml`. Consolidated by a workflow (analysts recomputed every number from raw pod scores; skeptics attacked "tok_copy is the winner" and "copy data is generic"; critic picked round 5). Previous: `reports/1023_datamix_rounds1-3.md`.

## TL;DR
- **Token identity features (`embed_t_tm1`) are the only knob that helps on both RULER and MRCR.** RULER +.058 [+.031,+.086]\*, MRCR +.096 [+.043,+.151]\*. With the UUID tasks removed, RULER is still +.047\*. Held-out v1 KL is a tie (.1074 vs .1069).
- **Copy-dense data mostly lifts RULER's UUID tasks.** One-knob RULER is +.058\*, but +.014 (n.s.) once the UUID tasks are removed, and MRCR is +.012 (n.s.). The two knobs stack on RULER (+.107\* vs sup1k), but on MRCR tok_copy (.261) trails tok alone (.298).
- **RULER is not flat yet.** tok_copy trails native 8B by −.116 / −.199 / −.228 at 4k / 8k / 16k, and the gain shrinks with length. vt is stuck at .20 in every arm. No winner is declared yet: the candidate is **sup1k_tok**, pending one cheap check.

## The 2x2 (RULER n=390, MRCR n=93; \* = 95% CI excludes 0)

The copy arms run on qnative, so copy's one-knob baseline is sup1k_qnative.

| arm | RULER Δ (one knob) | UUID (s3+mk3) | s3 | mk3 | cwe+fwe | vt | QA Δ vs sup1k | MRCR | MRCR Δ (one knob) |
|---|---|---|---|---|---|---|---|---|---|
| sup1k (base) | – | .25 | 15/30 | – | .54 | .20 | – | .203 | – |
| sup1k_qnative | +.007 [−.020,+.034] vs sup1k | – | 9/30 | – | – | .20 | +.083 | .224 | +.021 [−.031,+.073] |
| sup1k_tok | **+.058 [+.031,+.086]\*** vs sup1k | .37 | – | – | .60 | .20 | +.067 | **.298** | **+.096 [+.043,+.151]\*** |
| sup1k_copy | +.058 [+.025,+.092]\* vs qnative | .45 | 26/30 | – | .58 | .20 | −.033 vs qnative | .236 | +.012 [−.039,+.065] vs qnative |
| sup1k_tok_copy | +.042 [+.013,+.071]\* vs copy; **+.107 [+.076,+.141]\*** vs sup1k | .58 | 29/30 | .20 (6/30) | .60 (cwe .37) | .20 | +.133\* | .261 | +.025 vs copy; −.037 vs tok |
| native 8B | – | – | – | 1.00 | – (cwe .94) | .53 | – | .427 | – |
| native 1.7B | – | – | – | .97 | – (cwe .52) | .65 | – | .334 | – |

**RULER by length, gap to native 8B (4k / 8k / 16k):**
- sup1k: −.259 / −.306 / −.301.
- tok_copy: −.116\* / −.199\* / −.228\*.
- That closes about half of the gap at 4k, a third at 8k and a quarter at 16k.

## What still fails and why

The table compares tok_copy, native 8B and native 1.7B.

| task | tok_copy / native 8B / native 1.7B | how it fails |
|---|---|---|
| mk3 | .20 / 1.00 / .97 | It falls back to recent lines. All 9 wrong exact needles come from the last 10% of lines, and every hit has the gold at relative position ≥.55. Copy fidelity is no longer the issue: exact UUID copies went 0 → 15. |
| mk2 @16k | .3 / – / .9 | 3 are the right needle copied badly and 4 are invented numbers. The collapse comes from the map. |
| vt | .20 / .53 / .65 | In 30/30 items it outputs one name, almost always hop 0 (27/30). It never follows a reverse hop. Every arm behaves the same way. |
| cwe | .37 / .94 / .52 | At 4k it finds 6.2 of 10 gold words and repeats some. At 8k and 16k it echoes the worked example's answer; at 16k the source does that too. |
| qa_2, fwe | .47 / .67 / .53; .82 / .96 / .76 | These are mostly limits of the source model, not the map. |

**Common cause:** a mapped K/V position does not carry the identity of the span before it. `embed_t_tm1` sees only tokens t and t−1. Matching a UUID key takes about 20 tokens, and vt needs the left-hand name 5–8 tokens back. Fidelity also decays past the 8k stage-2 `prompt_cap`. 1.7B solves mk3, mk2 at 16k and vt at 4k, so the information exists in the source, but the linear map does not carry it.

## Challenge verdicts

**W1, "tok_copy is the new canonical recipe": qualified.**
- The token-features half holds up.
- The copy half is not supported outside RULER's UUID tasks. Without UUID, copy−qnative is +.014, tok_copy−tok is +.019 and copy_mapq−sup1k is +.008, all n.s. On MRCR, tok_copy−tok is −.037, with 2-needle at −.113 [−.244,+.009].
- No eval outside RULER and MRCR has been run for any mapped arm.
- There are no seed replicas. A data-pin-only refit has moved results by .052 before, which is the size of one knob here.

**W2, "copy family is generic and broad": refuted on "broad"; qualified on "generic" and "no trade-off".**
- About 75% of the gain is niah_single_3 (9 → 26 of 30).
- There is no phrase overlap with RULER, but 4 of the 5 subtypes were built as structural analogs of RULER tasks.
- Possible costs:
  - copy_mapq−sup1k at 16k without UUID: −.044\*.
  - tok_copy−tok on the MRCR 8–16k bin: −.084\*.
  - fwe dips by −.04 to −.06 in both copy arms.
- Confounds:
  - copy arms train on 43% more rows (1,825 vs 1,280);
  - they early-stop on a different held-out set;
  - qnative's single_3 of 9/30 looks like a low draw.

## Next

**Critic's decision: no winner yet. The candidate is sup1k_tok.**

1. Add `sup1k_tok` to the screen6 winner-check job, so its maps are `["sup1k","sup1k_tok","sup1k_tok_copy"]`, at n=100.
2. Run a seed replica, `sup1k_tok_r1` (seed=1), on RULER and MRCR only.

This costs about 1.5–2.5 GPU-h.

**sup1k_tok passes if all three hold:**
- the replica keeps RULER ≥.645 and MRCR ≥.25;
- no screen6 task drops by ≥.05 with the CI excluding 0;
- the screen6 mean is at least sup1k −.01.

The critic estimates P≈0.65 that it passes. tok_copy replaces tok only if it beats tok by ≥+.03\* on screen6 **and** you approve the copy family (P≈0.10).

**Round 5 (base sup1k_tok, one knob each, about 3–4 GPU-h):**
- **R5-1 `sup1k_tok_attn`:** attention distillation using the existing `attn_map` term. It targets mk3's recency fallback and mk2 at 16k. Predicted RULER gain +.02–.04, P(CI>0)≈0.35.
- **R5-2 `sup1k_tokwin`:** a causal token window of about 30 tokens (10240 features). This needs new code and new moments. It targets vt and key-value binding. Predicted vt ≥.30 with P≈0.3, and RULER +.03\* with P≈0.35.
- **R5-3 (conditional):** if the copy family is approved, `copy-v2` (reverse-reference rows, target early in the list, up to 16k, `prompt_cap` 16384). Otherwise an MLP adapter, with a low prior (≈0.15).
- **Do not run:** more copy rows or steps, nu16/nu28, L32k on its own, or the stage-1 copy family.

**Rollout (only after the check passes):**
1. Finish screen6 for the tok arms and fix the failing plot step.
2. 1.7B→4B.
3. 1.7B→14B.
4. 1.7B→32B (next session; disk and tensor parallelism).
5. Mistral: token features as one knob on its own baseline.
6. Qwen3.5 last (the token-features path is restricted to GQA sources).

**Tonight's budget:** about 30 GPU-h, split as check 2.5, round 5 3.5, Mistral 16 and rollout to 4B/14B about 8.

## Open decisions for you

1. **Data rule (#5 in the 1023 report):** does the copy family count as generic data? It shares RULER's structure but not its wording. This decides whether tok_copy can be promoted and which R5-3 branch runs.
2. **Clean copy trade-off test:** also add `sup1k_copy` and `sup1k_qnative` to screen6 (eval-only, no refit), as W2 recommends? The critic's plan leaves this out.
3. **Generic-vs-eval-shaped probe:** refit the copy family without `table` and `log` (about 8 min)?
4. **Select on val loss:** tok ties sup1k on v1 held-out KL, so promoting it rests on the evals plus the copy held-out KL (.1087 vs .1309). Do you accept that?
5. **Budget split:** is Mistral's ~16 GPU-h ahead of 32B and Qwen3.5 tonight?