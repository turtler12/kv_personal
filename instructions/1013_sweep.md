# 1013 — Overnight sweep: generic vs task-specific KV maps, 1.7B→8B then 8B→32B

You are the sweep agent. You start on a **fresh pod with an empty network volume**: no cached results, mappers, base fits,
corpora or raw data exist. Everything is rebuilt from the original sources and recomputed. Use the **latest commit of
branch `lily`** (it already contains the code agent's optimisations; read `instructions/1013_code_DONE.md` first for
what changed, measured speed, batch sizes, and anything not done).

Read before anything else: `CLAUDE.md` (hard rules; follow them, in particular rule 7 — every new code path gets a CPU
exactness test, then a 2-example GPU smoke, before the queue uses it), `BENCHMARKS.md` (every benchmark, prompt and
scoring rule used below). You ARE allowed to change code; section 4 lists what this sweep needs. Commit code changes to
`lily` with explicit paths and the trailer `Co-Authored-By: Claude Opus 5.5 (1M context) <noreply@anthropic.com>`; push
via `ssh://git@ssh.github.com:443/TrustAI-Inc/kv_cache.git lily`.

Everything below is decided. If something is genuinely impossible as written, do the closest thing, write down exactly
what you changed and why in the report, and do not silently substitute.

---------------------------------------------------------------------------------------------------------------------
## 0. Pod access (RunPod) 
SSH

Connect to your Pod using SSH. (No support for SCP & SFTP)

$
ssh mzif925lv9diqc-64411f17@ssh.runpod.io -i ~/.ssh/id_ed25519

SSH over exposed TCP

Connect to your Pod using SSH over a direct TCP connection. (Supports SCP & SFTP)

$
ssh root@213.181.104.59 -p 18155 -i ~/.ssh/id_ed25519

Web terminal

Connect to your Pod using a terminal directly in your browser
Enable web terminal
Direct TCP ports

Connect to your Pod using direct TCP connections to exposed ports.

SSH 213.181.104.59:18155

:22

This is 6 H200s. Make sure to save all data in workspace/ (there's a network volume)


How to work with the pod (you run on a separate machine and drive the pod over SSH):
- **Use the exposed-TCP command** for everything (it supports `scp`/`rsync`; the RunPod proxy does not, and the proxy
  needs a TTY: `ssh -tt`). Add `-o BatchMode=yes -o ServerAliveInterval=60` to non-interactive commands.
- **If the TCP login is refused ("Permission denied (publickey)")** while the proxy login works, the pod's
  `~/.ssh/authorized_keys` lacks your key: log in through the proxy (`ssh -tt … @ssh.runpod.io`) and append the contents
  of `~/.ssh/id_ed25519.pub` to `/root/.ssh/authorized_keys`, then retry TCP.
- **Git on the pod** (GitHub key never leaves this machine): `eval $(ssh-agent -s); ssh-add ~/.ssh/id_ed25519_github;
  ssh -A -p <PORT> -i ~/.ssh/id_ed25519 root@<IP> 'cd /opt/kv_cache && git pull --ff-only
  ssh://git@ssh.github.com:443/TrustAI-Inc/kv_cache.git lily'`; kill the agent afterwards (`ssh-agent -k`). Commit and
  push from this machine, then pull on the pod. Never edit code on the pod.
- **Setup** (once; also after any pod restart, because `/dev/shm` is wiped): pipe the script from this checkout:
  `ssh -A … 'KVT_ENV=/workspace/kvenv-gpu.sh bash -s 1.7B 8B 32B' < tools/setup_pod.sh` — clones `lily` to `/opt/kv_cache`,
  builds the venv in `/opt/kv-venv`, downloads the pinned weights to `/dev/shm/hf-hub`, writes the env file
  (`source /workspace/kvenv-gpu.sh` before every command on the pod). Check `df -h / /workspace /dev/shm`, `nproc`,
  `free -g`, `nvidia-smi` and record them in the report.
- **Long jobs:** start them detached on the pod (`nohup … > log 2>&1 < /dev/null & disown`) or through the queue
  (`tools/qmulti.py run --gpus 0,1,2,3,4,5,6` under nohup); never rely on an SSH session staying open. Poll with short
  SSH commands that read logs / `done.txt`; do not stream large outputs back.
- **Stopping a job:** by PID (`pgrep -fa <pattern>` to find it, then `kill <pid>`), or via the queue's STOP file. Never
  put `pkill -f <pattern>` inside an `ssh '...'` command line — the pattern matches the remote shell itself and kills
  your own command; if you must, use a bracketed pattern (`pkill -f "[t]ools/trajectory.py"`).
- **Where things live:** code `/opt/kv_cache` and venv `/opt/kv-venv` (local disk, 30 GB container disk — keep it
  small); model weights `/dev/shm` (RAM); results, mappers, corpora on the network volume `/workspace` (persistent);
  queue state `/root/q` (local; copy to `/workspace` before the pod stops). `/workspace` is a FUSE network volume: slow
  listing, no hard links/chmod (see CLAUDE.md §2); large scratch belongs in `/dev/shm` only if RAM allows.
- **ALL DATA MUST BE SAVED ON THE NETWORK VOLUME `/workspace`** — it is the only storage that survives the pod. The
  env file written by `tools/setup_pod.sh` already points every kvt root there (`LOT=/workspace/lambda_OT`):
  `HF_HOME=$LOT/hf` (benchmark datasets, `kvt-raw` corpora: FineWeb long pool, LongBench v2, BAMBOO, task corpora),
  `KVT_ROOT=$LOT/kvt` (reasoning results + traces under `$KVT_ROOT/reason`, task maps under `$KVT_ROOT/reason_mappers`),
  `KVT_MAPPER_ROOT` (mappers, base fits, selections, config records), `KVT_CACHE_ROOT` (every eval result),
  `KVT_RUN_ROOT`, `KVT_RUNCONFIG_ROOT` (default under the mapper root). Before the first job, verify with
  `source /workspace/kvenv-gpu.sh; env | grep -E "^(LOT|KVT_|HF_HOME)"` that every path except `HF_HUB_CACHE`
  (`/dev/shm`, re-downloadable weights) and `KVT_QUEUE_DIR` (`/root/q`, local for atomic queue ops) is under `/workspace`.
  Any output you create yourself (tool `--out` / `--out-dir` files, trajectories, analysis JSON, logs, the report) goes
  under `/workspace/lambda_OT/...` too, never `/root` or `/tmp`. Copy `/root/q` (queue state + job logs) to
  `/workspace/lambda_OT/kvt/q1013/` every few hours and at the end. Large scratch that is cheap to recompute (capture
  caches in `/dev/shm`) may stay off the volume.
- **Data out:** copy reports/small result files back with `scp -P <PORT>` (TCP only); large artifacts stay on `/workspace`.
- **Before the pod stops:** copy the queue state and logs to `/workspace`, make sure every result is on `/workspace`,
  commit + push code and the report.

---------------------------------------------------------------------------------------------------------------------
## 1. What the sweep measures

A **mapper** turns the small model's KV cache of a document into the big model's KV space; the big model then reads the
question and answers. Three methods, each fitted two ways:

| | stage 1 (closed form) | stage 2 (learned, early-stopped) |
|---|---|---|
| **ridge** | ridge regression from the top-k source layers (k picked from {1,2,4}) | none |
| **HeteroFold** | Recolor (moment matching, fixed 3-layer neighbourhood) | attention-output calibration (rank 16) |
| **KVLingo** | relative-depth ridge init (band nu=2) | low-rank adapter distilled by logit KL (rank 16) |

- **Generic mapper:** both stages on FineWeb-Edu text. One per method per pair (3 per pair).
- **Task-specific mapper:** both stages on ONE benchmark's own training data; it never sees FineWeb. Same method recipe,
  only the data changes (plus two declared differences: stride 1 in stage 1, and stage 2 on thinking traces — see §3.2).
  One per method per benchmark that is evaluated with reasoning on (6 benchmarks × 3 methods = 18 per pair).

Arms on every evaluated question: **A** = small model alone, **B** = big model alone, **Bq** = big model with the document
replaced by a placeholder (question-only floor), and **A→B** with each relevant mapper (prefill of the document on A,
question + answer/reasoning on B; `--transfer-split ctx` / the reason arm `A->B@<cfg>`).

Pairs: **P1 = 1.7B→8B**, **P2 = 8B→32B** (registry names `1.7B`, `8B`, `32B`; pinned revisions in `kvt/registry.py`).

---------------------------------------------------------------------------------------------------------------------
## 2. Benchmarks (all defined in BENCHMARKS.md)

| regime | benchmark id (thinking off / on) | eval questions | mappers evaluated | task map? |
|---|---|---|---|---|
| short QA, off | `hellaswag`, `piqa`, `arc_challenge` (option-text scoring) | 500 each | generic | no |
| short QA, on | `zebralogic` | first 100, then 200 (its canonical set) | generic + task | yes |
| long QA, off | `quality_d50q10`, `contractnli_d50q10`, `bamboo_paperqa_16k`, `longhealth_test` (§4.5), `longbench2_28k` (letters, `--option-format letters --transfer-split ctx`) | ALL rows (500 / 500 / 84 / 200 / 97) | generic | no |
| long QA, on | `quality_d50q10_think`, `contractnli_d50q10_think`, `bamboo_paperqa_16k_think`, `longhealth_test_think` (§4.5), `longbench2_28k_think` (§4.4) | first 100 (round-robin over documents), then all (500 / 500 / 84 / 200 / 97) | generic + task | yes |

Rules:
- **Thinking off scores ALL rows in the first pass** (cheap: one document prefill per document, letter logits).
  Thinking on scores the first 100 items first (their order is round-robin over documents), then the rest.
- **"arc2" = `arc_challenge`.**
- **Every document any model sees (eval and training) is ≤ 32,768 tokens and is never truncated** (evidence must be
  inside). Eval sets already satisfy this (LongBench v2 is capped at 28,000 to leave room for question + reasoning).
- **Thinking budget:** every arm of every thinking-on benchmark first runs at `--max-new 4096` (ZebraLogic included).
  Then, per arm, re-run ONLY the items whose outcome is `out_of_budget` at `max_new = min(8192, 32768 − prompt_tokens)`;
  the reported result per item is the retry when the first attempt ran out of budget (code agent provides the retry +
  merge; if not, add it). Report out-of-budget rates before and after the retry.
- Sampling for thinking on: Qwen3 settings (temperature 0.6, top-p 0.95, top-k 20), `--seed 0`, one sample per item.
  Use the per-(model, benchmark) batch sizes in `1013_code_DONE.md`; a benchmark's batch size must be the same for its
  first-100 run and its extension (the batch size is part of the sampling RNG stream).
- Thinking-off scoring: letters (`_abcd`) for long QA, option-text continuation for short QA, exactly as BENCHMARKS.md.

---------------------------------------------------------------------------------------------------------------------
## 3. Mapper configurations (pin every field; express each as a typed `RunConfig` saved to JSON and registered as `rc-<hash>`)

### 3.1 Generic mappers (FineWeb-Edu `HuggingFaceFW/fineweb-edu` config `sample-10BT` rev `87f09149`; per pair)

**Stage 1 — identical documents for all three methods and both pairs** (doc selection depends only on the tokenizer,
which all Qwen3 sizes share):
- `BaseFit(corpus="fineweb", n_train=200, n_select=32, context_len=32768, stride=16, draw_len=0, scan_limit=160000,
  extra_pool="rows250k-2250k", reseed=0, chat_wrap=False, dedupe=False)` — docs that reach ≥32,768 tokens, truncated to
  32,768; drawn from the primary window rows [0,160k) then the long-doc pool rows [250k, 2.25M) (rows [200k,250k) are
  reserved for needle haystacks and never used). ~830 eligible docs exist; 232 are used.
- `n_select=32`: ridge's k is chosen from {1,2,4} by the canonical rule (CLAUDE.md §1.3) on these 32 selection docs.
  HeteroFold and KVLingo do not use selection docs (fixed neighbourhood / fixed band).
- `ridge_lambda=0.01`, `k_candidates=(1,2,4)` (ridge); `kv_nu=2`, `kv_center_ridge=False` (KVLingo).
- Fit device: GPU for all three (the code agent's streamed sufficient-statistics path; float-tolerance equal to the CPU
  fit). The ridge layer scorer uses the fixed fp32 sum of squares (declared scheme change in the code agent's work).

**Stage 2 — documents:** FineWeb docs reaching ≥1,024 tokens, truncated to 1,024, in the fixed selection-key order; the
first **100** are the held-out set, the next **up to 1,280** the training docs; each training doc is used at most once
(no repeats). Stage-2 docs MAY coincide with stage-1 docs (no exclusion — see §4.1); HeteroFold and KVLingo must get the
**identical** held-out and training doc lists.

**Stage 2 — early stopping (identical rule for both methods, matched in documents seen):**
- metric: end-to-end held-out continuation KL — on each held-out doc, A prefills the first 896 tokens, the current map
  converts the cache, B predicts the last 128 tokens; KL(B on the real doc ‖ B on the mapped cache), full vocabulary,
  averaged over positions and the 100 docs. Step 0 (the untrained stage-1 map) is always a candidate.
- a check every **40 training documents**; stop after **4** consecutive checks without a new best (no minimum
  improvement); hard cap **1,280 training documents** (one pass); keep the best checkpoint.
- learning rate constant after a 5% warmup.

| field | HeteroFold `CalibStage` | KVLingo `DistillStage` |
|---|---|---|
| n_train / n_heldout | 1280 / 100 | 1280 / 100 |
| context_len | 1024 | 1024 (draw_len 0) |
| budget | `epochs=1` (1,280 per-layer steps, batch 1 — HeteroFold's native batch) | `steps=160`, `eff_batch=8` (KVLingo's native batch) |
| stopping | `stopping="early_stop"`, `es_eval_every=40`, `es_patience=4`, `es_min_delta=0.0`, `es_continuation=128` | `stopping="early_stop"`, `eval_every=5`, `es_patience=4`, `es_min_delta=0.0`, `lr_schedule="constant"`, `warmup_frac=0.05`, `continuation=128` |
| rank / lr / wd / clip | 16 / 3e-4 / 1e-4 / 1.0 | 16 / 3e-4 / 0.0 / 1.0 |
| other | `tail_window=64`, `init_std=0.02`, `key_kl_weight=1`, `key_out_weight=1`, `value_eps=1e-6` | `init_std=0.02`, `loss_kl=1`, other losses 0, `teacher_topk=None`, `train_means=False` |

`RunConfig(seed=0, ridge_lambda=0.01)` for HeteroFold and KVLingo; ridge is closed form (seed has no effect; leave it
`None` so it uses the canonical slot). Record each map's selected step, stop step and KL curve (the artifact metadata
`calib_es_*` / `distill_es_*` holds them).

### 3.2 Task-specific mappers (per benchmark; P1 tonight)

Same method recipe as §3.1, with only these differences:
- **corpus:** the benchmark's own training documents/items (table below), never FineWeb, never an eval document;
- **stage 1:** all training documents at their natural length (≤32k, no length filter, no truncation), **stride 1**
  for all three methods; token cap = the generic stage-1 token count (200 × 32,768 = 6,553,600 tokens) — no benchmark
  reaches it, so in practice all training documents are used. Ridge's k selection uses the benchmark's **val**
  documents (below) instead of 32 FineWeb docs;
- **stage 2:** trained on the **big model's thinking traces** for training items in the thinking-on eval format
  (question + options + the think-then-answer instruction, BENCHMARKS.md), first **1,024 trace tokens**; the document is
  the prefill span (mapped), the question and trace are B's;
  - KVLingo: rank-16 adapter, logit KL over the trace tokens (`kvt/reason_distill.py` recipe);
  - HeteroFold: its own attention-output calibration, with the loss at the **trace token positions** (queries = B's
    trace positions attending over the mapped document + native question/trace keys) instead of the last 64 positions
    of a FineWeb doc (new code, §4.3);
  - ridge: no stage 2 (as generic);
- **stage 2 early stopping:** metric = KL over the 1,024 trace tokens of the **val** items through the current map (B's
  own trace logits as teacher); check every **40 training items**, patience **4**, cap **1,280 item-views** (repeats
  allowed when a benchmark has fewer than 1,280 training items — report passes per item), constant lr after 5% warmup,
  rank 16, lr 3e-4, KVLingo batch 8 / HeteroFold batch 1, seed 0;
- **training item order:** seeded random (seed 0), not length-sorted.
- **val split:** 10% of the training items, at least 4, at most 100, chosen **by document** (all items of a val document
  are val), never overlapping training documents or eval documents.

| benchmark | training documents / items (all ≤32k, disjoint from eval documents) | approx. size | flag |
|---|---|---|---|
| zebralogic | `zebralogic_train` (517 puzzles of the non-eval grid sizes, one question each) | 517 items, ~0.15M tokens | — |
| quality | QuALITY native train (150 articles) + the validation articles NOT in `quality_d50q10`'s 50 eval articles (65) | ~3,700 questions / 215 articles, ~1.4M tokens | rebuild items against `quality_d50q10` (the old `quality_think_train` excludes a different eval set) |
| contractnli | ContractNLI `contractnli_b` train + validation contracts, deduplicated against the test contracts by text (the same contract text can appear in several splits) | ~8,000 hypotheses / ~480 contracts, ~1M tokens | question text = `contractnli_d50q10` format (no "Answer Yes, No, or Not mentioned.") |
| longhealth | the 8 **train** patients of the LongHealth split (§4.5) | 160 questions / 8 records, ~0.09M tokens | tiny; ~8 passes at the cap |
| bamboo | BAMBOO `paperqa_4k.jsonl` (74 clean questions / 25 papers, all ≤4k tokens, no overlap with the 22 eval papers) | 74 items, ~0.07M tokens | tiny; ~17 passes at the cap — run anyway, flag |
| longbench2 | LongBench v2 questions NOT in `longbench2_28k` whose whole context is ≤32,768 tokens (no shared document with the eval set) | ~19 items | tiny; ~67 passes at the cap — run anyway, flag |

Traces: generate with B (P1: 8B) on the training + val items only, thinking on, `max_new = 1024 + 64`, seed 0, the same
prompt format as the eval; generate only as many training items as can be used (≤1,280 in the seeded order) plus val.

### 3.3 Not tonight
P2 task-specific mappers (32B traces dominate the cost). P2 runs generic mappers only.

---------------------------------------------------------------------------------------------------------------------
## 4. Code this sweep needs (you implement; CPU test + 2-example GPU smoke each; hash-stable config fields: a new field
equal to its default must not change existing run hashes — follow `RunConfig.seed` and the `stopping`/`es_*` fields)

1. **Stage-2 docs may overlap stage-1 docs** (one sampling path for generic and task): a learned-stage option that draws
   the held-out + training docs from the corpus in key order WITHOUT excluding the stage-1 docs
   (`kvt/calibration.py disjoint_docs` currently excludes them by identity). Default stays "exclude" (old runs unchanged).
2. **Early stopping exists** (commit `a306a5fd`: `stopping="early_stop"`, `es_*` fields, `lr_schedule`; tests in
   `tests/kvt/test_early_stop.py`). Use it as configured in §3.1; do not change its rule.
3. **Task-specific stage 1 on variable-length documents at stride 1** (`select_calibration_tokens` currently requires
   every doc to reach one fixed length) and **task-specific HeteroFold stage 2 on trace positions** (attention
   calibration where the query positions are B's trace tokens; mapped document K/V + native question/trace K/V), plus
   **early stopping in `kvt/reason_distill.py`** (constant lr, patience rule over val-item trace KL, cap in item-views),
   and the same early-stop rule for task HeteroFold.
4. **`longbench2_28k_think`:** register like the other `_think` benchmarks (`kvt/reason_benches.py`, the `_qb` tuple).
5. **LongHealth split:** register `longhealth_test` (letters) and `longhealth_test_think` = the 10 TEST patients' 200
   questions; the split is by patient, deterministic: order patients by sha256 of `"longhealth-split-v1\0" + patient_id`;
   first 8 = train, next 2 = val, last 10 = test. Write the patient ids into BENCHMARKS.md.
6. **Training-item builders** (thinking-on eval format, IDs, documents) for quality (vs `quality_d50q10`), contractnli
   (vs `contractnli_d50q10`, deduplicated), longhealth (train/val patients), bamboo (`paperqa_4k`), longbench2 (≤32k
   non-eval), and the matching task stage-1 document corpora (`kvt/evalmatched.py` style). zebralogic has
   `zebralogic_train`.
7. **Reasoning analysis tool:** paired, document-clustered bootstrap CIs for thinking-on results (today only
   `tools/reason_plot.py`, per-item bootstrap). Thinking-off: `tools/sweep1006.py qadelta` (document-clustered).

---------------------------------------------------------------------------------------------------------------------
## 5. Setup on the fresh pod

1. Code: clone `lily` to local disk (`tools/setup_pod.sh` does this), venv on local disk, weights:
   `bash /opt/kv_cache/tools/setup_pod.sh 1.7B 8B 32B` (pinned revisions into `/dev/shm`; check `df -h /dev/shm`).
2. Data (with network; set `HF_DATASETS_OFFLINE=0` only for this step, `1` afterwards):
   - FineWeb long-doc pool: `python -m kvt.fineweb_long build rows250k-2250k` (CPU, streams 2M rows; resumable), then
     `python -m kvt.fineweb_long stats rows250k-2250k`; confirm ≥ 232 docs reach 32,768 tokens across the primary window +
     pool (the pool stats JSON reports `qwen3_docs_reaching_tokens`).
   - Benchmarks (each loader downloads its pinned source on first use): load the rows of every benchmark id in §2 once
     (thinking-off ids with `--option-format letters/text`, thinking-on ids via `kvt.reason` item loaders). LongBench v2
     downloads a 465 MB `data.json`; BAMBOO raw JSONL from GitHub; ContractNLI / LongHealth parquet from the Hub.
   - Token-count cache: `python -m kvt.tokcache warm --jobs-file <your jobs file>`.
   - Task corpora and training items: build with the §4.6 builders; print their counts and check them against §3.2.
3. Queue: `tools/qmulti.py run --gpus 0,1,2,3,4,5,6` with explicit dependencies and host-RAM budgets (code agent);
   `touch $KVT_QUEUE_DIR/ARTIFACTS_READY` on the fresh queue.

---------------------------------------------------------------------------------------------------------------------
## 6. Order of work

**Phase 1 — P1 (1.7B→8B)**
1. Natives first, every benchmark: thinking off (`tools/native_eval.py --models 1.7B 8B --benchmarks <b> <b>_qonly`,
   letters/text as §2, all rows); thinking on (`python -m kvt.reason --bench <b> --prefill 1.7B --decode 8B --arms B A Bq
   --examples 100 --max-new 4096 --seed 0`), then the out-of-budget retry.
2. **Native gate:** a benchmark where B − A has a paired, document-clustered 95% CI that includes 0 moves to LAST
   priority for both its mapped scoring and its task-specific training (still run if time remains; flag "no headroom").
3. Generic mappers (3): stage 1 once per pair (shared capture / statistics), then each method's stage 2.
4. Task traces (8B) for the training + val items of the 6 benchmarks; then task mappers (18).
5. Score: thinking off — every generic mapper on every thinking-off benchmark, all rows. Thinking on — generic + matching
   task mapper on the first 100 items (zebralogic: first 100), then the out-of-budget retry.
6. **P1 report at n=100** (section 8) before starting Phase 2.

**Phase 2 — P2 (8B→32B), generic only:** natives (as Phase 1 step 1, with 8B as A and 32B as B; reuse the 8B native
results by model if the code agent keyed them per model), generic mappers, the same scoring at n=100 (thinking on) /
all rows (thinking off), P2 report.

**Phase 3 — extend both pairs:** thinking-on to every eval item (500 / 500 / 84 / 200 / 97; zebralogic 200), same seed,
same batch size, same budget + retry; update both reports.

GPU allocation is yours; keep the big first-stage passes from overlapping beyond the host-RAM budget, and keep one GPU on
natives/traces while fits run.

---------------------------------------------------------------------------------------------------------------------
## 7. Monitoring

- **OOM** (especially every 32B job): on OOM, lower only that job's evaluation batch size, log it, and keep the new batch
  size for the whole benchmark (rerun its finished rows at the new size if the first-100 run used another size); never
  change training batch sizes (they are part of the recipe). Smoke every 32B code path at maximum length before queueing.
- **Thinking-on health per arm** (outcome classes): if looped + unparseable > 30% after 100 items, stop that arm and
  report; if B native is out of budget on > 10% even after the retry, report it.
- **Fits:** NaN/inf → abort that fit, report. A map whose early stopping selects step 0 is reported as "stage 1 only".
- Every fit, eval and failure goes in the queue's `done.txt`; summarise failures in the report.

---------------------------------------------------------------------------------------------------------------------
## 8. Report (`reports/1013_sweep.md`, plus a short summary at the top of each update)

Per pair × regime (thinking off / on):
- table per benchmark: A, B, Bq, each generic map, each task map (thinking on) — accuracy, and for each map the paired
  difference vs A, vs B, and the gap closed (map − A)/(B − A) where B − A is significant; 95% CIs by bootstrap over
  **documents** (patients for LongHealth, papers for BAMBOO, puzzles for ZebraLogic), paired on identical questions;
- method vs method (paired): KVLingo − HeteroFold, KVLingo − ridge, HeteroFold − ridge;
- task − generic per method (thinking on);
- thinking-on outcome breakdown per arm: correct / wrong / unparseable / looped / out_of_budget, before and after retry;
- ContractNLI: confusion matrix and balanced accuracy for every arm (a one-class predictor scores ≈ the majority rate);
- per-map training card: slug, run hash, stage-1 docs/rows, stage-2 docs or items seen, selected step, stop step,
  KL at step 0 vs selected, wall time, fit device;
- for task maps: training items, val items, passes per item, the tiny-data flags (longhealth, bamboo, longbench2);
- label every thinking-on number from the first pass "n=100 (screen)"; differences inside the CI are ties; one
  training seed is used (measured seed noise on comparable maps: about ±1.5 points on QA).
Do not compare these numbers against older runs (different recipe and eval sets).
