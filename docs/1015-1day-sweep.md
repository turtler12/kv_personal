# 1015 — 1-day sweep: best Qwen source → Qwen 72B KV-cache transfer (KVLingo)

**This is the operative plan (budget: 1 day on GPUs).** The original 5-day design it was cut from is
`docs/1015-72b-source-sweep-plan.md` (kept for the method details, decision criterion, and risk register).

Goal: find the best source model A whose KV cache, mapped by **KVLingo** (`ridge_distill`, exactly as on
branch `lily`, METHODS.md §4), lets **Qwen2.5-72B-Instruct** (B) answer long-context questions without
prefilling — which source, how it performs, and the TTFT advantage.

## The sweep in one table

| knob | choice | why |
|---|---|---|
| target B | `q25-72B` = Qwen2.5-72B-Instruct @ `495f3936…` (pinned on `medha-72b`) | Qwen3 dense stops at 32B; same 8-KV-head × 128 geometry |
| sources A | **q25-1.5B, q25-7B, q25-14B** | speedup spread ~48× / ~10× / ~5×; 3B≈1.5B, 32B's ~2.2× ceiling is a weak win |
| method | KVLingo generic (FineWeb, 1013 recipe) + ridge as cheap anchor | 1006 winner for QA; task maps deferred |
| eval mode | **letters (logit-scored, no generation) on all 9 benches**; generation only on the 2 largest-gap benches, n=50, arms B/Bq/A→B | generation on 72B is the cost driver |
| timing | TTFT at 4k and 32k, 10 reps, p50/p95, equal 72B hardware both arms | rule 6 |
| decision | smallest source with pooled Δ(A→B−B) CI lower bound ≥ −0.05, beating A and Bq | pre-registered in the 5-day doc §1 |

## Protocol (v2, owner decision 2026-10-14): KL-first source selection

Benchmark evals on every source were cut. **Source ranking uses held-out KL only; full evals run only on
the winner.** (Deviation from CLAUDE.md "never rank by held-out KL" — owner-approved; defensible because all
sources are scored as paired comparisons on the identical held-out docs, and the 1006 report showed the KL
and QA orderings agree across methods.)

1. **KL ladder** — per source (q25-1.5B, 7B, 14B): fit the KVLingo generic map (stage-1 base + distill,
   1013 recipe), record the distill val-KL curve, then score the **final map** on the same 100 held-out
   FineWeb docs: A prefills 896, B decodes 128, full-vocab KL(B native ‖ mapped). Also a **long-context KL
   probe**: same protocol at 8k and 16k prefixes (the eval contexts are long; maps can break with length).
   Ridge-map KL as a free anchor. Rank sources by (1k KL, long-context KL).
2. **Winner evals** — the image's benchmark table (letters mode all 9 benches, generation n=50 on the 2
   largest-gap benches, arms A / B / Bq / A→B) for the best source only; runner-up letters-only as sanity.
3. **Timing** — TTFT at 4k / 32k for the winner (both arms, equal 72B hardware); mapping-ms for all three.

## Hour-by-hour schedule (hosts: deepseek_host now INCLUDED — owner unlocked it)

| hours | deepseek_host (8×H100) | hannah (4×H100) | nipun (4×H100) | megha (2×H100) |
|---|---|---|---|---|
| 0–3 | setup; GPU smoke; **B-side capture** 200 docs × 32k (shared) | setup; A captures (1.5B, 7B) | setup; A captures (14B); B natives letters (all 9, cheap, reusable) | source natives (letters) |
| 3–9 | KVLingo distill **1.5B→72B** + **7B→72B** + **14B→72B** (three 2-GPU B instances, 2 GPUs spare) | ridge fits + ridge-KL anchors | Bq natives; held-out + long-context KL scoring as maps land | analysis |
| 9–12 | **KL ladder readout → pick winner** | — | — | plots |
| 12–18 | winner: letters evals (9 benches) + gen n=50 (2 benches) | winner: remaining arms | runner-up letters sanity | CIs |
| 18–20 | timing sweep | — | — | report |

Fallback: any distill running past ~5 h → use that source's ridge map in the eval wave, flag it.

## Cuts vs the 5-day design (accepted losses)

1. No task-specific maps (generic decides the source; task maps sharpen the winner later).
2. 3 sources instead of 5 (no 3B / 32B frontier points).
3. Generation results are pilot-grade: n=50, 2 benches, wider CIs.
4. No ablations — one pre-registered recipe per method.
5. Timing at 2 lengths instead of 5.

Deliverable unchanged: best source + per-bench accuracy table (image format) + TTFT speedup frontier.

## Status

- **Done (local):** `medha-72b` branch pushed (`00fa7cd7`): pinned q25 registry (verified vs HF configs),
  `tools/tok_gate.py` (live PASS for all 9 candidates vs q25-72B on adversarial texts), tests 3/3,
  macOS capstore fix. lily CPU suite triaged: remaining failures are local-env SSL + pre-existing fp tolerance.
- **Verified live:** hannah (192.222.53.65) and nipun (192.222.53.87) reachable, 4×H100 each, 11T NVMe,
  NFS `/lambda/nfs/kv-transfer` mounted but empty (fresh hosts — bootstrap needed).
- **Next (hour 0):** ship code (git bundle, repo is private), build venv, download pinned weights
  (72B ≈ 145 GB bf16 → NVMe), run the 2-example GPU smoke, then start the schedule above.
- **Open:** confirm Qwen2.5-72B-Instruct is the intended "72B"; Qwen2 content-space path (no k_norm) must be
  added pod-side before captures — it is the one real code risk.
