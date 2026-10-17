# ROUND 5 — W-DATA5: the XL self-study corpus + extended base pool (2026-10-17)

Owner: macaque (W-DATA5). Branch `round4-g2n8` (builders: 4492dad9 + pins d1f57489/this commit). Build host:
deepseek (209.20.157.40), checkout `~/kv_r4data` (fast-forwarded by bundle), env `~/r4data_env.sh`. Generation
hosts: deepseek (2×4 H100), hannah (192.222.53.65), nipun (192.222.53.87) — 4 vLLM shards. Tests:
`test_generic_data.py` 16 + `test_selfstudy_q25.py` 4 passed on the deepseek venv after the builder changes.

## Artifacts (the fit workers' inputs)

| file | sha256 | where |
|---|---|---|
| **`generic-selfstudy-q25-xl-v1.jsonl` (THE round-5 stage-2 corpus: 5,520 rows w/ 72B responses, held-out = first 400)** | **`9052ec4014bc9104bee6cc9b37cd27db60390c8d42b3b10917df9e5819abe173`** — pinned in `kvt/reasoning_corpus.py` CORPORA | deepseek+hannah+nipun `~/kvt/reasoning_corpus/`; both NFS shares |
| `generic-selfstudy-xl-v1.jsonl` (prompts, 5,520 rows, stream side) | `9d9b03e344301d09806b0eb7cf763710a4a33094e700f50b5ac2e826b885c4dc` — pinned | same |
| `generic-selfstudy-q25-xl-prompts-v1.jsonl` (generation prompts) | `c7dba294448e24ff4c6b725cbb4cbab937cd1ff6d6f4bedc7b7ba77880a55afc` | deepseek `~/kvt/reasoning_corpus/`; deepseek NFS |
| `generic-mix-600-v1.jsonl` (extended stage-1 pool: 600 docs × ≥32,768 tok, 22.46M tok, stream side) | `726ea6504f09a3eb0174b5704c3e491617250d92cda1387087b40ad3b5229e5b` (sidecar revision) | deepseek+hannah+nipun `~/hf/kvt-raw/domain/`; both NFS shares |
| `resp_all_xl.jsonl` / `resp_final_xl.jsonl` / `resp_regen_xl.jsonl` | raw generations / final picks / regen candidates | deepseek NFS |

NFS: `/lambda/nfs/host-deepseek-flash/round5-data/` (everything incl. raw responses) and
`/lambda/nfs/kv-transfer/round5-data/` (corpus + pool; nipun's kv-transfer mount is read-only — staged at its
local paths instead, round-4 pattern). This repo: `results/round5-20261017/raw/` = meta sidecars + 10-row
corpus sample + build logs.

Data string for fits: `reasoning:generic-selfstudy-q25-xl` (format localtext, continuation_source=next,
min_response 0, n_train 5120 + n_heldout 400). Optional stage-1 arm: `domain:generic-mix-600` (pool file +
pin only — fits decide whether to use it).

## Recipe (vs round 4: results/round4-20261016/ROUND4-DATA.md)

- SAME five families, instruction TEMPLATES, context cap 7,500 / prompt cap 8,192, decontam rules (strict
  ZebraLogic + refined DevEval/QMSum/longqa over the cached scan), q25 non-thinking template, response cap 2,048.
- 4× rows: 5,520 = 1,104/family, interleaved; held-out = first 400 (80/family), proportional to round-4's
  100/1,380.
- SCALING-STREAM side (`side_of == 'stream'`, the unused 80% of the group hash split): zero unit/repo/meeting
  overlap with the round-4 pool or selfstudy sides by construction. Verified at build: 0 shared ids and 0
  shared units vs the round-4 `generic-selfstudy-v1.jsonl` (direct manifest check), 0 shared parts vs
  `generic-mix-v1` and `generic-mix-600-v1`.
- Build order: generic-mix-600 FIRST (120 docs/family from the stream side), then the XL self-study excludes
  its 12,337 consumed units — the two round-5 consumers are disjoint from each other too.
- Tokenizer gate PASS: q25-72B token count == stored Qwen3 count on all 5,520 prompts.

## 72B generation

- Engine: vLLM 0.31.0 (`~/vllm-venv`, ninja on PATH — first launch failed on a PATH-less env), pinned snapshot
  Qwen2.5-72B-Instruct @495f3936, bf16, tp=4, max_model_len 10,496. Four shards (deepseek GPUs 0-3 / 4-7,
  hannah, nipun; row i → shard i mod 4), ~10 min wall.
- Sampling: t 0.7 / top-p 0.8 / top-k 20, max_new 2,048, stop `<|im_end|>`. Per-row seed
  `int(sha256("selfstudy-q25-xl-v1|" + row_id)[:8], 16)` — note the NEW salt (round 4: "selfstudy-q25-v1"),
  deterministic and shard-layout-independent. Worker/regen/picker scripts = round-4's
  (`results/round4-20261016/raw/gen_q25_worker.py` etc.), unchanged.
- Outcome: 5,520/5,520 unique; finish 5,326 stop / 194 length-cap (3.5%, vs round-4's 3.8%). Response tokens
  p10/p50/p90/max: code 642/1091/2039/2048, dialogue 211/400/679/1240, web 287/448/710/2040, puzzle
  436/803/1264/2034, chat 221/465/960/2042.
- Response-side decontam: 6/5,520 hit eval 13-grams; ALL SIX regenerated clean with bumped per-row seeds
  (first clean attempts 1, 1, 1, 3, 1, 5) — `contaminated_responses` is EMPTY (round 4 kept one dirty row;
  round 5 has none).

## generic-mix-600 (optional stage-1 data arm)

Same packing recipe as generic-mix at 120 docs/family from the stream side; strata: code 4.48M / dialogue
4.94M / web 4.68M / puzzle 3.97M (openthoughts 40, kk 40, fld 40) / chat 4.39M tokens. Selection keys
stratified (key order == file order, verified at build; any prefix is family-stratified — the round-4
in_first_200 bookkeeping applies to the 240-doc pool shape only). Registered as `domain:generic-mix-600`
in kvt/domain.py SOURCES; pool file + pin only, no fit obligation.
