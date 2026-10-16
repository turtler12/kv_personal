# CLAUDE.md — guidance for agents in this repo

Cross-model **KV-cache transfer** inside the Qwen3 family: model **A** prefills a prompt, its KV cache is
**mapped** into model **B**'s KV space by a learned linear map, and **B** answers without prefilling. The toolkit is
**`kvt/`**; `research/router/research/real_kv_transfer/` is the original staged pipeline (kvt must match its protocol).

**Edit in the main checkout — never a git worktree** (pinned via `.claude/settings.local.json`,
`worktree.bgIsolation: none`; recreate it if a fresh checkout re-enables worktree isolation).

---------------------------------------------------------------------------------------------------------------------
## 1. Hard rules (do not deviate without the user saying so)

1. **Nothing about a run is ever assumed.** Every run-defining parameter is explicit: corpus, train docs, held-out
   docs, tokens per doc, **capture stride**, draw length, scan window, pool, method, every learned-stage
   hyperparameter. Build runs as typed configs (`kvt/runconfig.py`, §3). `kvt learn` / `evaluate-benchmark` require
   `--map-method` + `--calibration` (or `--run-config`); `CalibrationSpec` has no defaults for docs/length/stride/scan.
2. **One knob at a time.** A contrast changes exactly one field (plus couplings the design requires, declared and
   printed): more docs ⇒ same epochs / passes per doc (KVLingo steps scale with docs); same stride; same context.
   Use `kvt/sweeps.py` (`Sweep.check()` refuses multi-knob points). Before queueing, list the held-fixed settings.
3. **k selection = the CANONICAL rule only** (`kvt/select_k.py`, original `pipeline.py:657-818`): fit every candidate
   k (default grid **1, 2, 4**; no early stopping), then on the held-out selection docs (disjoint from the training
   docs; never eval benchmarks) map A's RoPE-free cache of `[0, L-2)`, let B decode token L-2, take the NLL of token
   L-1; lowest mean NLL wins, ties → higher attention-output cosine → lower mapping time → smaller k. **Never** select
   k by NRMSE/R² (diagnostic only) and **never** on eval benchmarks. The decision is stored in the selection JSON and
   reused while the candidate set (k's + digests) is unchanged.
4. **Compare fairly:** all arms (A→A, A→B, B→B) score identical token sequences of identical questions; report
   **paired** differences with 95% bootstrap CIs that resample **whole documents** (needle: variations). Small /
   n.s. differences are ties ("winning = clearly winning").
5. **Eval-matched / domain data is per eval.** Never pool benchmarks into one training corpus. A domain or dataset
   ablation swaps ONLY the corpus (`base.corpus`), against the best FineWeb run of the identical shape.
6. **Timing** times exactly the prompts that are scored and exactly the evaluated mapper (`--calibration`,
   `--map-method`); speedup is vs the bigger model end to end.
7. **Validate every new code path** before the GPU queue uses it: a CPU exactness test against a reference, then a
   2-example GPU smoke. Pull on the pod by hand after every push.
8. **Never delete results — archive them** (`python -m kvt.index archive`, §6). Never mix GPU types / fit devices
   in one comparison without saying so (bf16 kernels and CPU-vs-GPU statistics agree only to float tolerance).

---------------------------------------------------------------------------------------------------------------------
## 2. Where things run (RunPod) and the git flow

* **Pods share one network volume** mounted at `/workspace` (RunPod volume `0fcc31fd…`, `fuse.geesefs`, S3-backed,
  persists when pods stop/terminate). The 10-06/10-08 campaign data lives under `/workspace/lambda_OT/`
  (copied from Lambda, retired 2026-10-08). Campaign pod: 4×H100 (code in `/opt/kv_cache`, env
  `/workspace/kvenv-1006.sh`); analysis pod: CPU + 1×A5000 (code in `/root/kv_cache`, env `/workspace/kvenv-cpu.sh`).
  Both env scripts set every root: `HF_HOME=$LOT/hf`, `KVT_MAPPER_ROOT=$LOT/kvt/mappers`, `KVT_CACHE_ROOT=$LOT/kvt/cache`,
  `KVT_RUN_ROOT`, `KVT_PLOT_ROOT`, `KVT_QUEUE_DIR=/root/q1006` (local disk), `HF_HUB_CACHE=/root/hf-hub` (local),
  venv `/opt/kv-venv` (local; geesefs can't link). `tools/runpod_env.sh` is the template.
* **New GPU pod (do exactly this):** `ssh-add ~/.ssh/id_ed25519_github; ssh -A -p <PORT> -i ~/.ssh/id_ed25519
  root@<IP>`, then on the pod either `bash /opt/kv_cache/tools/setup_pod.sh 1.7B 8B` (if already cloned) or paste
  the script from `tools/setup_pod.sh`. It writes `/workspace/kvenv-gpu.sh` (all roots; weights in
  `HF_HUB_CACHE=/dev/shm/hf-hub`, queue `/root/q`), clones `lily` to `/opt/kv_cache`, builds `/opt/kv-venv`
  with a LOCAL uv cache (a geesefs uv cache fails "Operation not permitted") and deletes that cache, then downloads the
  PINNED model revisions into `/dev/shm` (RAM; re-run after a pod restart). Do NOT use or copy `$HF_HOME/hub` on the
  volume for weights: geesefs stored its snapshot symlinks as 0-byte files. Then `touch $KVT_QUEUE_DIR/ARTIFACTS_READY`.
* **Local disk is small on the analysis pod** (30 GB container disk: venv ~7 GB, HF weights, uv cache): keep scratch
  stores / base caches on `/workspace`, delete `/root/uv-cache` after the venv is built.
* **geesefs reads:** never mmap big files from `/workspace` for long (SIGBUS under load) and retry transient
  ENOMEM/EIO: `kvt.artifacts.read_bytes_robust` / `load_safetensors_robust` (mapper and base loads use them).
* **geesefs limits:** no chmod/chown/utime/hardlinks (rsync with `-rl --no-perms --no-owner --no-group
  --omit-dir-times --inplace`; `shutil.copyfile`, not `copy2`); renames of big files are copies; listing is slow.
  fcntl locks only on LOCAL disk (`KVT_SHARED_LOCK=$KVT_QUEUE_DIR/shared.lock`).
* **Limit `/workspace` traffic — NO heavy concurrent reads/writes.** geesefs (host-side, can't be restarted from the
  pod) wedges under load: at most 2–4 processes doing big reads/writes on `/workspace` at once (8 parallel readers →
  ENOMEM + hung reads even with 440 GB RAM free). Hot I/O (checkpoints, `_resume` state, logs, per-job scratch,
  pip/HF/uv caches, constraint files read by many workers) goes to local disk or capped `/dev/shm`; sync to
  `/workspace` with ONE serialized writer (whole-file copies), not every job writing there. Copy shared inputs to
  local once — never `/workspace`→`/workspace` copies, never per-job re-copies. Stagger launches. Don't poll
  `/workspace` from many loops (each hung poll leaves an unkillable D-state process); probe it with
  `timeout 10 stat`/`head` and alert on failure. More pod RAM does not fix this.
* **Git is the single source of truth; branch `lily`.** Edit locally → commit → `git push
  ssh://git@ssh.github.com:443/TrustAI-Inc/kv_cache.git lily` → on the pod (agent forwarding with the GitHub key:
  `ssh-add ~/.ssh/id_ed25519_github; ssh -A ...`) `git pull`. Never sync code machine↔machine. Artifacts never in git.
* **Run:** `source /workspace/kvenv-*.sh; cd <repo>; uv run -q --project research/kv-transfer python -m kvt <cmd>`.
  Evals load benchmarks from the local datasets cache: export `HF_DATASETS_OFFLINE=1` (the Hub rate-limits the pod).
  Cap CPU threads per job (`OMP_NUM_THREADS`, e.g. 56 on a 224-core pod with 4 workers).

---------------------------------------------------------------------------------------------------------------------
## 3. Run configuration and naming (`kvt/runconfig.py`)

A **run** = method + BASE fit + optional LEARNED stage, all fields explicit:

| class | fields |
|---|---|
| `BaseFit` | `corpus` (`fineweb` \| `domain:<pool>` \| `evalmatched:<corpus>`), `n_train`, `n_select`, `context_len`, `stride`, `draw_len` (0 = docs reach `context_len`; N = docs reach N, truncated), `scan_limit`, `extra_pool`, `reseed`, `chat_wrap`, `dedupe`, `token_cap` (`task:<bench>` corpora: natural-length docs while the token total ≤ cap; hashed only when set); `samples` = n_train × ⌈context_len/stride⌉ (0 for a task corpus: known only from the data) |
| `CalibStage` (HeteroFold) | `n_train`, `n_heldout`, `context_len`, `epochs`, `rank`, `tail_window`, `lr`, `weight_decay`, `grad_clip`, `init_std`, KL/out weights, `value_eps`; `stopping` (`fixed_best` \| `early_stop`), `es_patience`, `es_min_delta`, `es_eval_every` (per-layer steps between whole-map checks), `es_continuation` (KL tokens); `doc_overlap` (`exclude` = disjoint from base docs \| `allow`), `warmup_frac` (linear lr warmup over this fraction of the per-layer budget), `data` (`corpus` \| `traces` = task stage 2 on B's thinking traces; n_train/n_heldout = train/val items), `trace_tokens` (query positions = first T trace tokens), `item_views` (per-layer steps over the items) |
| `DistillStage` (KVLingo) | `n_train`, `n_heldout`, `context_len`, `draw_len`, `steps`, `rank`, `continuation`, `eff_batch`, `lr`, … , loss weights; `passes_per_doc` = steps × eff_batch / n_train; `lr_schedule` (`cosine` \| `constant`), `stopping`, `es_patience`, `es_min_delta` (early stop uses `eval_every`); `doc_overlap`, `data` (`corpus` \| `traces`), `trace_tokens` (KL over the first T trace tokens), `adapter` (`linear` \| `mlp` = non-linear gelu residual, hidden = rank, carried in the artifact \| `full` = the whole W trained from W0, rank unused; METHODS §4.2) |
| `RunConfig` | `method` (`ridge` \| `rwridge` \| `heterofold` \| `ridge_distill`), `base`, `learned`, `ridge_lambda`, `k_candidates`, `kv_nu`, `kv_center_ridge`, `store_tag`, `seed` (None = unseeded, all legacy runs; set it for new runs) |

* **Stage-2 stopping.** `stopping="fixed_best"` (default; every run before 2026-10-14): train the full budget, keep the
  best checkpoint (KVLingo: held-out final-logit KL; HeteroFold: per-layer held-out attention loss). `"early_stop"`
  (the canonical choice from 2026-10-14; `kvt/early_stop.py`): check the END-TO-END held-out continuation KL (B's
  next-token KL through the mapped cache on the held-out docs; step 0 = the stage-1 map is a candidate) every
  `eval_every` steps (KVLingo) / `es_eval_every` per-layer steps (HeteroFold), stop after `es_patience` checks without
  a new best, keep the best; KVLingo then requires `lr_schedule="constant"`. HeteroFold trains every layer to the cap
  and selects the whole-map step afterwards (same pick as online stopping). Same KL, two code paths: HeteroFold via the
  eval path (`bridge_cache`, bf16 map), generic KVLingo via its training objective (fp32 map); task mode (`data=
  "traces"`): both use `TraceKL` on the val items. Fields added since 10-14 (`token_cap`, the `stopping`/`es_*`
  fields, `lr_schedule`, `doc_overlap`, CalibStage `warmup_frac`, `data`, `trace_tokens`, `item_views`, `adapter`) are hashed
  only when set away from their defaults, so old run hashes are unchanged. Never rank methods or configs by held-out
  KL — it selects a checkpoint within a run.
* `rc.slug()` — the human name, every knob visible, e.g.
  `heterofold · fineweb n200+6 L16384 s16 scan160000 · calib n200+25 L1024 ep4 rank16 tail64`.
  Use slugs (not legacy ids) in reports, tables and plots.
* `rc.run_hash()` — hash of every run-defining field; `rc.calib_key()` — the store key (§4); `rc.to_dict()` /
  `RunConfig.from_dict()` (refuses a record that does not rebuild to the same key/hash).
* **New runs:** build a `RunConfig` (or `kvt.sweeps.vary(base, "base.n_train", 400)`), save `rc.to_dict()` as JSON,
  `kvt learn --prefill A --decode B --run-config run.json` (registers **`rc-<run_hash>`** under
  `$KVT_RUNCONFIG_ROOT`, default `<mappers>/../runconfigs`), then `kvt evaluate-benchmark ... --run-config run.json`
  (or `--calibration rc-<hash> --map-method <m>`; arm labels `@rc-<hash>`). New configs get a collision-proof store
  tag (readable summary + hash of the whole learned stage).
* **Legacy names (frozen; read, don't extend):**
  * preset names (`kvt/calibration.py` `CALIBRATIONS`): `fineweb-<L>k` + structural tokens `-s<stride>`, `-n<docs>`,
    `-sel<docs>`, `-ns<seed>`, `-t<Lk>` (truncate same docs), `-x` (long-doc pool rows 250k–2.25M after the primary
    window), then a free-text store tag. Every preset spells out docs/length/stride/scan (`fineweb_at(L, stride=…, …)`,
    `FINEWEB_1K` = the original 50+25 × 1024 @ stride 4, 10k rows). Note `fineweb-16k` is stride **64**;
    `fineweb-16k-s16` stride 16; `fineweb-4k-n200` stride 16.
  * campaign ids (`kvt/legacy_ids.py`, e.g. `kv_r16_d500_L8k_D8k_v2@fineweb-16k-s16-n200`): grammar and its hidden
    defaults are documented in that module. `from_legacy_id(id)` gives the typed config with the identical key
    (all 158 campaign fits pinned in `tests/kvt/data/legacy_fits_1006.tsv`).
  * `_v<N>` / `-v<N>` = "fit with the current learned-stage document order" (see `legacy-v1-doc-order`, §6).

---------------------------------------------------------------------------------------------------------------------
## 4. Methods (`kvt learn --map-method ...`)

* **ridge** — per target layer: rank source layers by single-source ridge R², take the top-k layers' KV heads as
  features, centered ridge (λ=0.01, see the λ note) to K and V; canonical k selection (§1.3). Keys are RoPE-free
  (`RoPE(k_norm(k))` with RoPE stripped), B's RoPE re-applied.
* **heterofold** — Recolor (moment-matched) base on a fixed 3-layer neighbourhood {π-4, π, π+4} (no k sweep; k=0),
  then (unless `--no-calibrate`) rank-16 attention-output calibration on `CalibStage` docs (see doc overlap below).
  `--fit-device cuda` reads Recolor off ONE fp64 sufficient-statistics pass on the fit GPU (`KVT_STAGE1_MOMENTS`,
  default on; `off` = the old per-target-layer streamed pass); float-tolerance equal to the CPU fit.
* **ridge_distill (KVLingo)** — relative-depth ridge base (band `nu`; `kv_center_ridge=False` = the paper's
  uncentered no-bias map, as in 1013), then (unless `--no-calibrate`) a rank-r low-rank adapter distilled by
  final-logit forward KL over a continuation (two passes of B: teacher on the whole doc, student on the mapped
  prefix). Memory-lean at 16k/32k context (bitwise-equal to the old objective on CPU).
* **Learned-stage corpus (derived, shown in the slug as `on <corpus>`):** HeteroFold calibration always draws from the
  base corpus; KVLingo distillation draws from the base corpus for domain / eval-matched pools and from **FineWeb**
  otherwise (`RunConfig.learned_corpus`). Learned-stage docs vs the base docs: `doc_overlap="exclude"` (default) =
  disjoint by identity; `"allow"` = the first docs in key order, base docs included (the 1013 generic configs use
  `"allow"`). Task stage 2 (`data="traces"`) uses the task's items, not documents.
* **λ = 0.01 only** (`RunConfig` refuses others): k-selection, evals and timing all look mappers up at λ=0.01. It is
  added to the unnormalised Gram (a sum over all fit rows), so the effective shrinkage is tiny. The layer-scoring
  probes (ranking source layers by single-source R²) use λ = 1e-6 (`kvt/learn.py` `_LAYER_SCORING_REGULARIZATION`).
* **rwridge** — retrieval-weighted ridge (archived method; see `reports/1006_methods_archive.md`).
* Archived methods (per-layer distillation losses, rwridge) stay importable but are not part of current sweeps.

---------------------------------------------------------------------------------------------------------------------
## 5. Caches: what is stored where, keyed by which settings

| what | where | keyed by |
|---|---|---|
| mapper weights | `$KVT_MAPPER_ROOT/<A>-to-<B>/mapper-k<k>-l<λ>-s<stride>-std<0/1>-<calib_key>[-<method>].safetensors` | pair, k, λ, stride, standardize, `calib_key` = hash(base docs fields + store tag; **not** scan_limit), method |
| canonical decision | `selection-l<λ>-s<stride>-std<0/1>-<calib_key>[-<method>].json` | same slot; records every candidate's k + digest, `calibrated` / `distilled` |
| **run config record** | `selection-…config.json` next to the selection | the FULL typed config + run_hash, fit device / GPU / dtype / git commit, source (`kvt learn` at fit time, or `backfill: queue history`) |
| manifest | `<pair>/manifest.json` | one row per mapper file (path, sha256, digest, nrmse); rows carry absolute paths of the machine that wrote them — `store.find` re-roots them |
| crash-resume state (`kvt/resume.py`) | `<pair>/_resume/<slot or kind-key>/` (`$KVT_RESUME_ROOT` overrides; deleted when the fit finishes) + `selection-….progress.json` (select_k per-(k, doc) results) | same slot + exact docs (token digest), GPU model, base digest / stage config; a re-run of a crashed `kvt learn` reuses saved k's / bases / early-stop snapshots and checks instead of redoing them (`KVT_RESUME=off` disables) |
| shared base fits | `<pair>/_base_cache/<kind>-<hash>.safetensors` + `.json` | `kvt/basecache.py`: exact selected token ids, stride, λ, method base knobs, model revisions, dtype, fit-device type, capture GPU, torch, SCHEME |
| eval results | `$KVT_CACHE_ROOT/transfer/<A>-to-<B>/<bench>.json`, `$KVT_CACHE_ROOT/native/<model>/<bench>.json` | one row per question, components include benchmark, dtype, arm label, **mapper digest** (a re-fit never mixes in) |
| run-config registry | `$KVT_RUNCONFIG_ROOT/rc-<run_hash>.json` | run_hash |
| doc-selection token counts | `$KVT_TOKCACHE_DIR` (default `~/.cache/kvt-tokcache`, local disk; `python -m kvt.tokcache warm --jobs-file jobs.txt` pre-warms a queue, incl. `--run-config` lines) | dataset pin, rows, tokenizer digest |
| mapper sha256 memo | `$KVT_SHA_CACHE` (default `~/.cache/kvt/sha256.json`) | path, size, mtime |

**Arm labels** (cache-key convention): `A->B(ctx)` / `A->B` for `fineweb-1k` (historical, unlabelled), `…@<preset>`
for other presets, `…@rc-<hash>` for typed configs, `…@k<k>` for forced-k diagnostics.

**Guards:** `kvt learn` refuses a slot whose recorded config differs (`StoreCollisionError`); HeteroFold/KVLingo
`--no-calibrate` refuses a calibrated/distilled slot; evaluations **never fit** a learned-stage mapper
(`MissingMapperError`; closed-form ridge only with `--fit-missing`).

**Speedups that are always on:** shared base fits (`KVT_BASE_CACHE=off` disables), token-count cache, sha memo,
stored k decisions, tokenizer-only loads, result-cache flushes at most every 60 s (`KVT_FLUSH_EVERY_S`), in-run
teacher-logit memo for KVLingo distillation (`KVT_TEACHER_MEMO_GB`, default 24; exact).

---------------------------------------------------------------------------------------------------------------------
## 6. Index, provenance and archive (`python -m kvt.index ...`)

* `build` → `<mappers>/../index/{mappers.jsonl,results.jsonl,INDEX.md}`: every mapper slot with its explicit config
  (source: record > queue history > preset inference), status, digest and eval rows; every eval result set.
* Statuses: `current`; `legacy-v1-doc-order` (learned stage fitted before the 10-07 doc-order changes — the same key
  would now draw different docs; do not compare against current fits); `doc-order-uncertain`; `ambiguous-config`;
  `unknown-config`; `archived`.
* `backfill [--apply]` writes records for old mappers from the queue history; `repair-records [--apply]` rebuilds
  backfilled records; `archive [--apply]` MOVES stale mappers to `<pair>/_archive/<reason>/` and superseded eval rows
  to `$KVT_CACHE_ROOT/_archive/` (dry run by default; never deletes; old-doc-order mappers stay live, labelled).
* Retired code lives in `archive/` (see `archive/README.md`).

---------------------------------------------------------------------------------------------------------------------
## 7. Workflow: sweeps, queue, analysis

1. **Define the sweep** (typed, validated):
   ```python
   from kvt.runconfig import from_legacy_id
   from kvt.sweeps import Sweep
   base = from_legacy_id("kv_r16_d500_v2@fineweb-16k-s16")      # or a RunConfig built field by field
   sw = Sweep("kv-docs", base, "learned.n_train", [200, 500, 1000], couplings=("fixed_passes_per_doc",))
   print(sw.table())                                             # slugs, samples, passes/doc, held-fixed settings
   jobs = sw.jobs(pairs=["1.7B-8B"], evals=["n2", "n2c", "long_longhealth", "long_contractnli", "short_hellaswag"],
                  examples=500, fit_device="cuda:0")             # run ON the pod: reuses identical stored runs
   ```
   Couplings: `fixed_passes_per_doc`, `fixed_base_samples` (equal-data context grid), `draw_equals_context`.
   `fit_device` is explicit per sweep (never mix CPU and GPU statistics in one sweep); points identical to a live
   stored run (same run_hash) replay that run's legacy command, so its mapper and eval rows are reused.
   CLI: `python -m kvt.sweeps show|jobs sweep.json` (examples in `sweeps/`).
2. **Queue** (`tools/qmulti.py`, one worker per GPU): append `id<TAB>timeout<TAB>cmd` lines to
   `$KVT_QUEUE_DIR/jobs.txt` (job ids `<cfg>__<kind>__<pair>`; evals wait for their fit). `run` / `status`;
   STOP file stops after the current jobs. **Gates:** an eval whose fit is NOT in this queue (or finished before
   `$KVT_QUEUE_DIR/SEEDED_AT`) waits until `$KVT_QUEUE_DIR/ARTIFACTS_READY` exists — on a fresh queue `touch` it, or
   the eval waits forever. Fit timeouts: `kvt.sweeps.fit_timeout` (KVLingo ≥16k context ≈1500 s per k tokens).
   Each KVLingo fit may hold up to `KVT_TEACHER_MEMO_GB` (24) of host RAM for the teacher memo — size it × the
   number of concurrent fits. Kill a job by its process group from a script file (never `pkill` patterns inside an
   ssh command line). Copy queue state to `/workspace` before stopping a pod.
3. **Analyse** with paired, document-clustered CIs: `tools/sweep1006.py n2|n2c|qadelta|delta <cfgs> --pair A-B`
   (cfgs before options), summary figures `tools/summary_1008.py`, plots `bash tools/refresh_plots.sh` (on the pod).
   Reports in `reports/`, running notes in `scratchpads/`.

---------------------------------------------------------------------------------------------------------------------
## 8. Benchmarks and arms (`kvt/benchmarks/`, `kvt/evaluate_benchmark.py`)

**Canonical benchmarks and eval sets: `BENCHMARKS.md`** (prompts, splits, eval-set selection, scoring, reasoning
on/off). Current canonical long-QA ids: `quality_d50q10`, `contractnli_d50q10`, `bamboo_paperqa_16k`, `longbench2_28k`,
LongHealth test patients (`longhealth_test`); every document ≤ 32,768 tokens, never truncated. The 2026-10-14 sweep plan:
`instructions/1013_sweep.md` (code prep: `instructions/1013_code.md`).

Short QA (HellaSwag, PIQA, ARC; option-text continuation, mean token NLL) and long QA (QuALITY, ContractNLI,
LongHealth, BAMBOO; `--option-format letters`, `--transfer-split ctx`: A prefills the document, B processes the
question). Needle: `needle2s_*` (screen, 40/length at 1k/8k/16k/32k), `needle2c_*` (frozen confirmation set,
20/length at 1k–32k); FineWeb rows [200k, 250k) are needle haystacks (`registry.NEEDLE_PROTECTED_ROWS`).
Arms: A→A / B→B natives, A→B(ctx), A→B(full). Long documents are amortized (one context prefill per document).
`<bench>_qonly` = the same rows with the document replaced by a placeholder (the floor a context gain must clear).

**Per-benchmark corpora (corpus ablations).** Each long-QA benchmark has its OWN-docs corpus (`evalmatched:<b>`:
every document of the benchmark minus the documents the eval scores; `python -m kvt.evalmatched <b>`) and a generic
domain pool (`domain:<pool>`, decontaminated against the benchmark by the 13-gram rule; `python -m kvt.domain build
<pool>`): QuALITY ↔ `gutenberg-fiction`, ContractNLI ↔ `atticus-contracts`, FinDVer ↔ `edgar-10k`. Only FinDVer's
own docs are long enough for the 200 × 16k shape (QuALITY / ContractNLI own docs: 2k shape only). Specs:
`sweeps/domain_vs_own_2k_*.json`, `sweeps/findver_corpus_*.json`; figure `tools/summary_1008.py` (domain panel).
**FinDVer** (`kvt/benchmarks/findver.py`): finance claim verification (Yes/No) over 10-K/10-Q filings; the eval is
fixed to the 485 claims on the 111 filings whose prefill span is ≤ 28k Qwen3 tokens; 1.7B native = majority
baseline (.555), 8B .649 (question-only .565).

---------------------------------------------------------------------------------------------------------------------
## 9. Lessons (incidents that shaped the rules)

* Manifest rows store absolute paths → after moving stores, every lookup missed and evals **silently refit** with
  default settings (10-08). Now: re-rooting, `require` checks, evals never fit.
* Learned-stage settings lived only in a free-text tag → same key could hold different runs. Now: config records,
  collision guard, typed tags.
* A self-imposed scan window was mistaken for a dataset limit — check that limits are real (`-x` pool).
* GPU fits are NOT bitwise reproducible run to run, even with `RunConfig.seed` set (backward kernels are
  non-deterministic; verified 2026-10-09). Compare runs statistically (paired CIs), never by digest; the inference
  forward IS deterministic (the teacher memo relies on that).
* Per-prompt cache flushes on network storage under one global lock starved 4 GPUs; HF Hub rate limits (429) killed
  evals; 4 parallel CPU-heavy fits oversubscribed 224 cores. Now: throttled flushes, offline datasets, thread caps.
* `/workspace` geesefs died (10-14 21:32 UTC, "Transport endpoint is not connected") and then hung (10-15 06:16 UTC:
  `ls` OK, every read/write blocked forever, 6×H200 idle ~9.5 h) under ~10 concurrent writers (609 MB
  `/workspace`→`/workspace` copies, mapper saves, corpus build, judge, 16-worker gold check) after "all writes to
  `/workspace`". cgroup memory was fine (oom_kill 0). Now: limited `/workspace` traffic (§2), local-first writes.

## Other docs
* `METHODS.md` — exact current implementation of ridge / HeteroFold / KVLingo (generic + task) and the A+LoRA arm,
  with file:line references; §8 lists where docs and code disagree (the code is what ran).
* `STARTUP.md` (what kvt is, simplest tests), `kvt/benchmarks/README.md` (add a benchmark), `docs/runpod-setup.md`.
* `docs/lambda-setup.md` is historical (Lambda retired 2026-10-08).
* `papers/` (local only, not tracked in git) — NVIDIA (closed-form ridge), HeteroFold and KVLingo papers; our k rule
  follows the ORIGINAL pipeline.
