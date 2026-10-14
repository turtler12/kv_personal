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

## Hour-by-hour schedule (hosts: deepseek_host excluded)

| hours | hannah (4×H100) | nipun (4×H100) | megha / david / lily (2×H100 each) |
|---|---|---|---|
| 0–3 | setup + GPU smoke (1.5B→72B learn/bridge/eval, 2 examples); B-side capture 200 docs × 32k (shared by all sources) | setup; **B natives, letters, all 9 benches**; full tok-gate (FineWeb 500 + bench texts) | A natives (3 sources, letters + gen n=50); A-side captures |
| 3–9 | KVLingo distill **1.5B→72B** and **7B→72B** (two 2-GPU B instances) | distill **14B→72B**; Bq natives; B gen n=50 on the 2 gap benches | ridge fits (3 × ~10 min); analysis prep |
| 9–16 | transfer evals, letters (9 benches × 3 sources) | transfer evals, gen n=50 (2 benches × 3 sources) | plots |
| 16–20 | timing sweep (fixed allocation) | overflow / retries | report + document-clustered bootstrap CIs |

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
