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

## Protocol (v3): KL screens, a cheap eval probe decides, full evals on the winner

Per-source full benchmark grids were cut, but the source decision is NOT made on KL alone (CLAUDE.md:
held-out KL selects checkpoints within a run, not across configs). Three tiers:

1. **KL ladder (screen + early stop)** — per source (q25-1.5B, 7B, 14B): fit the generic KVLingo map
   (1013 recipe; the distill already early-stops on held-out KL), then score the final map on the 100
   held-out FineWeb docs (A prefills 896, B decodes 128, full-vocab KL) **and a long-context KL probe at
   8k/16k prefixes** (eval contexts are long; maps can break with length). Ridge-map KL as anchor.
   A source is dropped here only if it is *unambiguously* dominated (worse KL at every length by a wide
   margin) or its map diverged.
2. **Eval probe (decides the ranking)** — for every surviving source, letters-mode transfer evals on
   **3 probe benches**: QuALITY (long QA), ContractNLI (long NLI), ARC-Challenge (short control) —
   n=150 docs each, arms A / B / Bq / A→B(kvlingo) / A→B(ridge), paired on identical sequences.
   Logit-scored, no generation: ~minutes per (source, bench) for A-side + mapping, B scores once per row.
   **Winner = best A→B probe accuracy** (pooled Δ vs B, doc-clustered CI), KL as tiebreak; the speedup
   ladder breaks remaining ties toward the smaller source.
3. **Winner full table** — the image's 9-bench letters grid + generation n=50 on the 2 largest-gap
   benches + Bq floors, winner only (runner-up letters-only as sanity). Then timing (TTFT 4k/32k).

## Hour-by-hour schedule (deepseek_host now INCLUDED — owner unlocked it)

| hours | deepseek_host (8×H100) | hannah (4×H100) | nipun (4×H100) | megha (2×H100) |
|---|---|---|---|---|
| 0–3 | setup; GPU smoke; **B-side capture** 200 docs × 32k (shared) | setup; A captures (1.5B, 7B) | setup; A captures (14B); B natives letters (probe benches first) | source natives (letters) |
| 3–9 | KVLingo distill **1.5B→72B** + **7B→72B** + **14B→72B** (three 2-GPU B instances) | ridge fits + ridge/KVLingo KL scoring (1k/8k/16k) as maps land | Bq natives; **eval probe: letters transfer on QuALITY/ContractNLI/ARC × every source** | analysis |
| 9–12 | probe readout → **pick winner** (accuracy first, KL tiebreak) | — | — | plots |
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
