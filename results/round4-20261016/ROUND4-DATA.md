# ROUND 4 — W-DATA: generic corpus + 72B self-study generation (2026-10-16)

Owner: dromedary (W-DATA). Branch `round4-g2n8` @ 2355ede9 (port) / this commit. Build host: deepseek
(209.20.157.40), checkout `~/kv_r4data`, env `~/r4data_env.sh` (`KVT_GEN_RAW=/home/ubuntu/gen_raw`,
`KVT_ROOT=$HOME/kvt`, `HF_HOME=$HOME/hf`). Generation hosts: deepseek (2×4 H100), hannah (192.222.53.65,
4×H100), nipun (192.222.53.87, 4×H100). All tests: `test_generic_data.py` 16 passed (lily a10b9456) and
16 + `test_selfstudy_q25.py` 4 passed (round4-g2n8) on the deepseek venv (torch 2.9.1+cu128, tf 4.57.3).

## Artifacts (the fit workers' inputs)

| file | sha256 | where |
|---|---|---|
| `generic-mix-v1.jsonl` (G1 pool, 240 docs × ≥32,768 tok, 9,000,852 tok total) | `b446e0d3efd5…20bb4ec` | deepseek+hannah+nipun `~/hf/kvt-raw/domain/`; NFS below |
| `generic-mix-v1.json` (pool sidecar: strata, licenses, decontam, key check PASS) | `b94cbac4…` | same |
| `generic-selfstudy-v1.jsonl` (G2 prompts, 1,380 rows) | `41ee9cde…dca69cb4` — **byte-identical to lily's pinned rev** | deepseek `~/kvt/reasoning_corpus/` |
| `generic-selfstudy-q25-prompts-v1.jsonl` (generation prompts, 1,380) | `e29526e6…acfd2f99` | deepseek `~/kvt/reasoning_corpus/` |
| **`generic-selfstudy-q25-v1.jsonl` (THE stage-2 corpus, 1,380 rows w/ 72B responses)** | **`1e36695e00893413d8db5285e41caacef4aeca95b333c2e8a8e8cd7a1b676fa0`** — pinned in `kvt/reasoning_corpus.py` CORPORA | deepseek+hannah+nipun `~/kvt/reasoning_corpus/`; NFS below |
| `resp_all.jsonl` / `resp_final.jsonl` / `resp_regen_all.jsonl` (raw generations + regen candidates) | `f3697c6b…` / `8b587b61…` / `69d1cc63…` | NFS below |

NFS copies: `/lambda/nfs/host-deepseek-flash/round4-data/` (deepseek share: everything incl. raw
responses) and `/lambda/nfs/kv-transfer/round4-data/` (hannah/kv-transfer share: corpus + pool; nipun's
kv-transfer mount is read-only — artifacts staged directly at its local paths instead). This repo:
`results/round4-20261016/raw/` = all meta sidecars + a 10-row corpus sample + build logs (full corpora
not committed; 36M + 23M on NFS).

Data string for fits: `reasoning:generic-selfstudy-q25` (format localtext, continuation_source=next,
min_response 0). Base pool: `domain:generic-mix`.

## Sources (pinned; `python -m kvt.generic_data fetch`, all verified)

Same five families and pins as lily's G2n8 build (kvt/generic_data.py module doc): codeparrot/
github-code-clean @c48d40f9 shards 0–3, MeetingBank-transcript @f9666c25, FineWeb-long pool
rows250k-2250k (sha256 **matches WEB_SHA** a3eac51c), OpenThoughts-114k @bd093c39 shards 0/1/11,
K-and-K @2f685479, FLD.v2 @7ead9a04, AM-Qwen3-Distilled @49844817 (seed-1 stream, 6,000 rows, minus
the seed-0 corpora's rows). DevEval (1,825 items / 115 repos) + QMSum (232 meetings) fetched with sha
manifests for the decontamination texts.

## Decontamination (unit scan: 90,682 candidate units, 18 dropped)

Strict ZebraLogic 13-gram rule: 0 drops in every family. Refined rule: 18 code files dropped (all
deveval-flagged); dialogue/web/puzzle/chat 0. Code file filter: 32,213 Python files → 11,495
non-permissive-license and 168 DevEval-repo excluded. Side split (pool/selfstudy/stream) as lily's.
Response-side decontam (new in the q25 port): see "deviations" below.

## 72B self-study generation (the shared stage-2 responses)

- Prompts: v1's 1,380 rows, SAME text (the v1 user turn is already the exact Qwen2.5 chat-template
  user turn), ALL rows non-thinking. Tokenizer gate PASS: q25-72B token count == stored Qwen3 count on
  all 1,380 prompts (PLAN port decision 5 verified on all rows, not just 5 docs).
- Engine: vLLM 0.31.0, pinned snapshot Qwen2.5-72B-Instruct @495f3936, bf16, tp=4, max_model_len
  10,496. Four shards (deepseek GPUs 0-3 / 4-7, hannah, nipun; row i → shard i mod 4), ~10 min wall
  (continuous batching; the 1–2 h estimate assumed sequential decode).
- Sampling (per the port): t 0.7 / top-p 0.8 / top-k 20 (Qwen2.5-Instruct defaults), max_new 2,048,
  stop `<|im_end|>`. Per-row seed `int(sha256("selfstudy-q25-v1|" + row_id)[:8], 16)` — deterministic
  and shard-layout-independent (worker committed: `raw/gen_q25_worker.py`; regen: `raw/regen_q25.py` + `raw/final_pick.py`).
- Outcome: 1,380/1,380 unique; finish 1,327 stop / 53 length-cap (3.8%, vs lily's 2% at cap 4,096 for
  thinking-off rows — the whole corpus is thinking-off here). Response tokens p50/p90/max:
  code 1030/2039/2048, dialogue 412/707/1174, web 463/743/1315, puzzle 790/1265/2044, chat 475/962/2048.

## Deviations from lily's G2(n8) build (justifications)

1. **Pre-generated responses instead of in-fit policy sampling** (PLAN decision 3): lily's stage 2
   sampled the decode model during the fit (`continuation_source="policy"`). Round 4 fits THREE source
   pairs against the same 72B; pre-generating once (a) makes the supervised text identical for every
   pair (the arm differences are then exactly the source model and its map, not sampling noise),
   (b) runs the 72B decode once instead of 3+ times, and (c) lets the fit's teacher pass be memoized.
   Port: corpus format "localtext", `continuation_source="next"` (stallion's 2355ede9).
2. **All rows non-thinking** (PLAN decision 2): Qwen2.5 has no thinking mode; lily's thinking-ON
   puzzle/chat rows become plain generation. Cap 2,048 (not 4,096): their non-think median was 766.
3. **Response-side decontamination (extension):** lily screened prompts only; the 72B could still
   regurgitate eval text. Every response is checked against the eval 13-grams (DECONTAM set incl.
   quality/CNLI/longhealth/bamboo/longbench2). 4/1,380 hit; 3 cleaned by regenerating with bumped
   per-row seeds (seed+k, first clean attempt kept: attempts 1, 1, 4). The 4th
   (`chat:am:math:2765211727#0`, a standard "odd function and decreasing function" exercise) stayed
   dirty across 18 seeds: the hits are 3 grams of the mathematical DEFINITION of an odd function
   ("A function f(x) is odd if f(−x) = −f(x) for all …") shared with ONE longbench2_28k item — any
   correct answer states it. Kept (best candidate, 3 boilerplate-definition grams), recorded in the
   corpus meta `contaminated_responses`; flagged for the eval owners in case longbench2 rows touching
   that item need a sensitivity check.
4. **AM seed-0 corpora rebuilt:** `am-qwen3-{reasoning,chat}-…-s0-dc2.jsonl` (the exclusion lists for
   the seed-1 draw) existed only on lily's RunPod volume (pod down). Rebuilt deterministically
   (`kvt.reasoning_corpus build --n 1380 --seed 0`, seeded stream over the pinned HF revision).
   Validation: the final `generic-selfstudy-v1.jsonl` built from them is **byte-identical to lily's
   pinned sha256** (41ee9cde…), so the whole chain (s0 exclusions → seed-1 draw → scan → selfstudy)
   reproduced exactly.
5. **Checkout via git bundle:** deepseek/hannah/nipun have no GitHub auth; `~/kv_r4data` was cloned
   from a bundle of lily a10b9456 then fast-forwarded to round4-g2n8 by a second bundle. Same commits,
   verified by hash.

## B-side captures

Stallion confirmed the captures ARE needed (capstore keys per host; suffstats does not replace them)
and will be built on his deepseek fit bank. hannah/nipun warm their own via
`python -m kvt.capstore warm --model q25-72B --run-config <G1.json>` or the fits recapture (~2–3 h).
GPU hosts were released to the fit workers at 23:22 UTC.
