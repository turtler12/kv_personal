I couldn't confirm everything from the repo alone. Pod `/workspace` sizes, sync durations and which study dirs exist on the volume today all need a pod check. File:line references below are on branch `lily`. "GLM snapshot" means `snapshot/glm5-1018-20261019:pod_snapshots/glm1018/root/`; its `kvenv-glm.sh`, `sync_ws.sh` and `restore.sh` are byte-identical to `scratchpads/glm_pod/`.

# DATA LOCATIONS, /workspace DURABILITY AND DATA MOVEMENT

## 0. Most important findings

1. **Every sync pass very likely rewrites the whole mirror.** All three kits run `rsync -rl --no-perms --no-owner --no-group --omit-dir-times`, and none passes `-t`, because geesefs has no utime.
   - Without `-t`, rsync's size+mtime quick check never matches. Both paths look local (geesefs is a FUSE mount), so rsync uses whole-file mode and re-copies every file on every pass.
   - Mistral's `sync_loop.sh` does this every 600 s over mappers, `_base_cache`, `_resume`, reason, cache, runs, logs and the queue.
   - GLM's `sync_ws.sh` does it every 600 s and includes `resume/`. That holds the roughly 16 GB nu-free stage-1 moments (`kvt/glm5_map.py:900`, kept after the fit at `:995`) plus the 714 MB mapper.
   - This is exactly the heavy `/workspace` writing that CLAUDE.md §2 forbids. To confirm, compare the "sync ok=1 Ns" durations in `/root/m18/logs/sync_loop.log`.
2. **The GLM kit can erase its own mirror.** `sync_ws.sh` uses `--delete-after`. GLM `restore.sh` creates empty `/root/kvt/{mappers,reason,runconfigs}` but never pulls back `/workspace/lambda_OT/kvt/glm1018`. On a fresh pod, restore followed by sync would delete the mirrored mappers, reason results, runconfigs and policy. The 1017 and Mistral kits never use `--delete`.
3. **1017 never syncs stage-2 resume state.** `tools/receiver1017_pod/sync_ws.sh` excludes `_resume/` and runs only when invoked by hand. If the pod dies mid-fit, the stage-2 progress is lost.
4. **A pod has already been lost.** The Mistral 4×H200 pod died on 10-18 at about 21:40 UTC (`scratchpads/1018_nonqwen_state.md:109-112`). Only local copies existed, so these were lost:
   - the 3B BOS natives and their scores
   - the QuALITY BOS screen rows
   - 248 of 274 128B QMSum rows
   - the nu16 checkpoint
   - the scorer environments
5. **Durable data is spread across separate study directories.** `/workspace/lambda_OT/kvt/` holds the main store plus `v2_sup1k`, `v2_g2n8`, `v3_bigsmall`, `receiver1017`, `nonqwen1018`, `mistral1018`, `glm1018`, `sft1015`, `ft1015_backup` and `policy_answers/`.
   - Each kit copies inputs out of these into a local tree and syncs back to its own directory.
   - Native results are duplicated or partitioned. 1017 copies 1.7B/8B natives in and excludes only those two on sync, so the 4B/14B/32B natives now live only in `receiver1017/`.
   - The plotter has to accept extra roots to cope (`tools/plot_1013_p1.py:769,779`: `--v2-env`, `--rev-env`).
6. **The default artifact root is hard-coded in at least 8 places.** The default is `/workspace/lambda_OT/kvt`, and some defaults point straight at `/workspace` even though every kit overrides them (details in §1.2).

## 1. Artifact inventory

### 1.1 Code-level roots: env var, default, key

| Artifact | Env / default (file:line) | Key |
|---|---|---|
| Model weights | `HF_HUB_CACHE`. Qwen: `/dev/shm/hf-hub` (`tools/setup_pod.sh`). Mistral: `/dev/shm/hf-hub`. GLM: `/root/hf-hub` (755 GB receiver does not fit the 704 GB `/dev/shm`) | HF revision pinned in `kvt/registry.py:70-95`. Pins are **duplicated by hand** in `dl_mistral.sh`, `receiver1017_pod/dl_weights.sh`, GLM `dl_glm5.sh`; only `setup_pod.sh` reads the registry |
| Datasets / raw corpora | `HF_HOME/datasets`, `HF_HOME/kvt-raw/{domain,fineweb-long,deveval,needle,evalmatched,...}`; readers `kvt/domain.py:129`, `kvt/fineweb_long.py:54`, `kvt/benchmarks/*.py` (`HF_HOME` root), `kvt/generic_data.py:195` (`KVT_GEN_RAW`=`/root/gen_raw`) | dataset pin / VERSION in the file name |
| Generic-mix pool (stage-1 docs) | `KVT_DOMAIN_DIR`, else `$HF_HOME/kvt-raw/domain` (`kvt/domain.py:129-133`) | `generic-mix-v1.jsonl` (versioned name; sha in meta) |
| Self-study corpus (stage-2 prompts) | `KVT_SELFSTUDY_DIR`, else `$KVT_ROOT/reasoning_corpus` (`kvt/generic_data.py:206`, `kvt/reasoning_corpus.py:200-201`), **default on /workspace** | `generic-selfstudy-v1.jsonl` |
| Token-count cache | `KVT_TOKCACHE_DIR`, default `~/.cache/kvt-tokcache` (`kvt/tokcache.py:67-71`) | dataset pin + tokenizer digest |
| Policy answers, Qwen/Mistral/ERNIE | `KVT_POLICY_STORE`, default `MAPPER_ROOT.parent/policy_cont` (`kvt/distill.py:2060`) | `<decode>-c<cap>[-stop]-n<N>-<sha16(decode, prefixes sha, cont, sampling, seed, stop, item_keys)>.json`. Durable copy: `/workspace/lambda_OT/kvt/policy_answers/<M>/cap<N>/` + `manifest.json` (`tools/policy_answers_manifest.py`) |
| Policy answers, GLM | **separate mechanism**: one contract JSON `KVT_GLM5_POLICY` (`kvt/glm5_map.py:1001`), built by `tools/or_native.py policy-package` from raw OpenRouter replies in `--raw-dir /root/kvt/or_policy/glm5.3` | file name only (`glm5.3_cap1024.json`); validated by decode/chat_family |
| Stage-1 captures | `KVT_CAPTURE_STORE`, default `/dev/shm/kvt-cap` (`kvt/capstore.py:44`); Mistral `/root/kvt-cap` (184 GB) | sha20(model, rev, dtype, stride, tokens_sha, **GPU name**, torch, transformers, scheme) |
| Stage-1 sufficient statistics | Qwen/Mistral: **not persisted** (`kvt/learn.py:112` computes them from captures each time). GLM: nu-free moments persisted **inside resume** `glm5_moments-<key>/moments.safetensors` (`kvt/glm5_map.py:879-905`; kept, `:995`) | basecache `base_key("glm5_moments")` without nu |
| Base fits | `<MAPPER_ROOT>/<pair>/_base_cache/<kind>-<h16>.{safetensors,json}` (`kvt/basecache.py:72-76`) | tokens_sha, stride, λ, knobs (nu…), dtype, fit-device type, **capture GPU**, torch, SCHEME |
| Teacher logits (held-out KL) | `KVT_TEACHER_STORE`, default `/dev/shm/kvt-teacher` (`kvt/teachercache.py:22`); Mistral `off` | sha20(model, rev, tokens, cont, dtype, **GPU**, torch, transformers) |
| Resume state | `KVT_RESUME_ROOT/<pair>/<name>/`, else `<pair_dir>/_resume/` (`kvt/resume.py:83-87`); also `selection-*.progress.json` next to the selection | fields hash incl. **GPU model** (`resume.py device_identity`); deleted on success (`distill.py:1916`, `learn.py:427,529,561,760,883`, `glm5_map.py:1033`) except GLM moments |
| Mapper + selection + config record + manifest | `KVT_MAPPER_ROOT/<A>-to-<B>/mapper-k..-<calib_key>[-method].safetensors`, `selection-*.json`, `*.config.json`, `manifest.json` (`kvt/store.py:52-122`) | calib_key (GLM: + chat family, `store.py:77-82`), k, λ, stride, method. Manifest rows store absolute paths, re-rooted at `store.py:146-147` |
| Reasoning mappers (file:G2n8 …) | `KVT_REASON_MAPPER_ROOT`, default `$KVT_ROOT/reason_mappers` (`kvt/reason.py:646`), a second mapper store | name |
| Run-config registry | `KVT_RUNCONFIG_ROOT`, default `MAPPER_ROOT.parent/runconfigs` (`kvt/runconfig.py:685`) | `rc-<run_hash>.json` |
| evaluate-benchmark rows | `KVT_CACHE_ROOT/{native/<m>,transfer/<pair>,latency,lm}/<bench>.json` (`kvt/cache.py:32,139-158`); shards via `KVT_CACHE_SHARD` | per-row components incl. mapper digest |
| kvt.reason generations | `KVT_REASON_ROOT/<bench>/<pair>/<arm>-<sha10(settings)>.jsonl` and `.../native/<model>/<full|qonly>-<sha10>.jsonl` (`kvt/reason.py:512-543`) | settings hash (OpenRouter natives add `api` to settings) |
| Scores | DevEval `<result>.scores.jsonl` beside the result (`kvt/gen_deveval.py:838`); BCB / MATH `_scores/<result>.scores.jsonl` (`gen_bcb.py:392`, `gen_math500.py:313`); QMSum judge via `tools/qmsum_score.py` (keyfacts `reason/qmsum/keyfacts_gemini-2.5-flash.json`) | id + sha256(text) + scorer version (`KVT_DEVEVAL_SCORER_VERSION`) |
| DevEval gold/score logs | `KVT_DEVEVAL_ROOT`, **default `/workspace/lambda_OT/kvt/reason/deveval`** (`gen_deveval.py:126`); every kit overrides it to local | |
| Harness venvs | DevEval `/root/deveval{,-venv}` (`gen_deveval.py:134`, `tools/deveval_harness.sh`), BCB `/root/bcb` (`gen_bcb.py:78`), math `/root/b2/mvenv`; reference files `/workspace/lambda_OT/kvt/bcb_env/` | rebuilt every pod |
| Python venvs | `/opt/kv-venv` (uv.lock); GLM also `/opt/kv-venv5` (copied venv + transformers 5.20.1, `venv4.sh`) and `/opt/or-venv` (`or_venv.sh`); `/root/hfdl` download venv (Mistral, 1017) | rebuilt every pod |
| Runs / plots | `KVT_RUN_ROOT` (`kvt/runs.py:12`), `KVT_PLOT_ROOT` (`kvt/cli.py:338`, `tools/reason_plot.py:184`, `tools/sweep1006.py:37`, `tools/bench_plot.py:260` default `plots`) | timestamp / free names |
| Index | `MAPPER_ROOT.parent/index` (`kvt/index.py:293`); only scans the main store + `q1006*`, so it is blind to the study dirs | |
| sha memo | `KVT_SHA_CACHE`, default `~/.cache/kvt/sha256.json` (`kvt/artifacts.py:204`) | abs path + size + mtime_ns (restores without `-t` change the mtime, so every mapper is re-hashed once per pod) |
| Queue / locks / logs | `KVT_QUEUE_DIR` (local); three different worker implementations: `tools/qmulti.py`, `mistral1018_pod/worker.sh`, `receiver1017_pod/worker.sh` | |
| SFT (archived) | `KVT_SFT_ROOT`, default `/dev/shm/ft1015` (`kvt/sft_small.py:63`) | |

### 1.2 Default-root duplication

The `KVT_ROOT` default `/workspace/lambda_OT/kvt` is written out in:
- `kvt/store.py:14`
- `kvt/cache.py:32`
- `kvt/runs.py:12`
- `kvt/cli.py:338`
- `kvt/reason.py:512,647`
- `kvt/reasoning_corpus.py:201`
- `tools/reason_plot.py:79,184`

Defaults that write straight to `/workspace` are `KVT_DEVEVAL_ROOT` and `KVT_SELFSTUDY_DIR`, plus `tools/deveval_harness.sh:11`, which writes `punkt.zip` into `$HF_HOME/kvt-raw/deveval/nltk`. There is no single `paths` module.

### 1.3 Per-pod placement

| | Qwen 1017 (`receiver1017_pod/rs_env.sh`) | Mistral 1018 (`mistral1018_pod/rs_env.sh`) | GLM 1018 (`kvenv-glm.sh`, `fit_glm5.ready.sh`, `or_env.sh`) |
|---|---|---|---|
| Base env | sources `/workspace/kvenv-gpu.sh` (`HF_HOME` = **volume**) | sources `/workspace/kvenv-gpu.sh`, then `HF_HOME=/root/hf` | standalone `/root/kvenv-glm.sh`, `HF_HOME=/root/hf` |
| Hot root | `/root/rs/*` | `/root/m18/*` | `/root/kvt/*` (`KVT_ROOT=/root/kvt`) |
| Policy | `/root/rs/policy_cont` → durable `policy_answers/<M>/cap1024` (`sync_ws.sh answers <M>`) | restore copies `policy_answers/mistral-128B/cap1024` → `/root/m18/policy_cont` | `/root/kvt/policy/glm5.3_cap1024.json` (synced); raw OpenRouter replies `/root/kvt/or_policy` **not synced**; `or_env.sh` sets `KVT_POLICY_STORE=/root/kvt/policy_cont` (unused, wrong name vs synced `policy/`) |
| Captures | `/dev/shm/kvt-cap` default | `/root/kvt-cap` | GLM moments path (in resume) |
| Resume | `<mappers>/_resume` (**excluded** from sync) | `<mappers>/_resume` (synced) | `KVT_RESUME_ROOT=/root/kvt/resume` (synced, incl. 16 GB moments) |
| Tokcache | `~/.cache` | `~/.cache` | `/root/kvt/tokcache` (not synced) |
| Durable mirror | `/workspace/lambda_OT/kvt/receiver1017/{reason,cache,mappers,runconfigs,q_logs}` | `.../mistral1018/{runconfigs,cache,reason,mappers,runs,plots,logs,q}` | `.../glm1018/{resume,policy,mappers,runconfigs,reason,logs}`; plots / pod_scripts copied by hand |
| Sync | manual, no loop, `--inplace` | loop every 600 s, flock, stat probe, `--inplace`, STOP_SYNC | loop every 600 s, flock -n, probe, ionice, **`--delete-after`**, temp+rename (on geesefs a rename of a big file is a copy) |
| Restore | `copy_inputs.sh`, `copy_rest.sh`, `copy_8bmap.sh`: selective file-by-file `cp`/rsync from main store + v2_sup1k | `restore.sh`: whole `hf/datasets` + `hf/kvt-raw`, nonqwen1018, policy, bcb_env, then mistral1018 mirror **last** (newest wins) | `restore.sh`: `hf/datasets` + `kvt-raw`, reasoning_corpus, one runconfig. **No mirror restore** |

## 2. Restore/sync mechanics and duplication across the kits

What all three kits share: the same rsync flags, a "ONE serial reader / ONE writer" rule, `timeout stat` probes and flock. That is about 40 lines of shell repeated three times with small differences:

| | `--inplace` | `--delete` | Loop | What is synced |
|---|---|---|---|---|
| 1017 | yes | no | no | `_resume` excluded |
| Mistral | yes | no | yes | everything |
| GLM | no (temp+rename) | **yes** | yes | — |

Restores differ even more: selective copies (1017), whole-tree copies (Mistral) and a copy that is missing the mirror (GLM).

Also repeated per kit:
- **Setup scripts.** `setup_pod.sh`, `receiver1017_pod/pod_setup.sh` and GLM `setup_code.sh` are the same clone code. `setup_new.sh` (Mistral) is the only one that runs venv, weights and restore in parallel.
- **Venv workarounds.** 1017 `rebuild_venv.sh`, `fetch_wheels.sh`, `finish_venv.sh` (PyPI/fastly stalls); GLM `venv.sh`, `venv2.sh`, `venv3.sh`, `venv4.sh` (tsinghua mirror + `cp -a` venv into kv-venv5 + `sed` the shebangs); Mistral `rebuild_venv.sh`.
- **Scorer env and worker scripts.** `scorer_env.sh`, `score_gen.sh` and `autoscore.sh` exist in two kits with different directory conventions. `worker.sh` exists twice (`gpu<G>.txt` vs `<Q>.txt`), plus `tools/qmulti.py`.
- **geesefs constraints honoured everywhere.** No chmod/utime/hardlinks, no mmap of big files (`kvt/artifacts.py:67-164` robust reads), fcntl locks only on local disk, at most 2-4 concurrent heavy readers or writers, and no `/workspace`→`/workspace` copies. GLM's `KVT_GLM5_MOMENTS_IMPORT` path tries `os.link` and then falls back to `copyfile` (`glm5_map.py:900-904`), which is fine locally.

## 3. Waste and loss

- **Mirror rewrite every pass:** see finding 1. The 1017 and Mistral kits also use `--inplace`, so an interrupted pass leaves a torn file in the mirror. Mapper files are sha-checked on lookup, but reason `.jsonl` and score files are not.
- **Weights re-downloaded on every pod.** GLM is 755+62 GB. The Mistral 128B is about 250 GB bf16 (133 GB download per `1018_nonqwen_state.md`). Qwen 4B-32B together are about 110 GB. HF hub on the volume is unusable because geesefs stored the snapshot symlinks as 0-byte files (CLAUDE.md §2). GLM `dl_weights.sh` also pulls GLM-4-9B and GLM-4.7-355B, an abandoned pair (`stop_dl47.sh`).
- **Captures recomputed after every restart.** `/dev/shm` is wiped, and Mistral's `/root/kvt-cap` is lost with the pod. For Qwen/Mistral a nu change means a new base key and therefore a new capture plus a new statistics pass, because the nu-free moments idea exists only in `glm5_map.py`.
- **GPU-model keying.** The GPU name is part of the capture, base-cache, teacher and resume keys. Mistral moved H200→B200, so nothing carried over (DevEval 3B was re-run on B200, and the H200 run was moved to `_h200/`).
- **Venvs and harnesses rebuilt on every pod:** uv, DevEval py3.9 venv, BCB py3.10 venv, math venv, rouge-score, the GLM kv-venv5, or-venv.
- **Inputs copied twice.** HF datasets and kvt-raw are copied whole on each pod (Mistral, GLM), while 1017 copies only what it needs. Natives get copied into study dirs and then partly written back.
- **Money at risk.** GLM OpenRouter raw replies (`/root/kvt/or_policy`) are not durable, only the packaged file. OpenRouter calls cost money and are rate-limited (18 rpm).
- **Lost on pod death today:**
  - 1017 resume state and anything not yet synced by hand.
  - GLM plots and tokcache.
  - Queue state in GLM (only logs are synced).
  - Scorer envs everywhere.
  - The teacher store when it is on `/dev/shm`.
- **Moments misfiled as resume.** GLM keeps its permanent 16 GB moments in the resume dir. Any "clear resume" step would destroy a 3.5 h recapture's worth of work.
- **Stale docs.** `docs/runpod-setup.md` still describes the `/workspace/kvt` layout and a `/workspace/uv-cache`, which is known to fail. CLAUDE.md §2 describes the retired kvenv-1006/kvenv-cpu pods.

## 4. Proposed single design

**One paths module (`kvt/paths.py`).** Two roots, set in one generated env file:
- `KVT_DURABLE`, e.g. `/workspace/kvt` or a new `/workspace/lambda_OT/kvt2`
- `KVT_HOT`, e.g. `/root/kvt`

Every other root is derived from these two. No module defaults point at `/workspace`, and per-module env overrides are removed except for tests.

**Durable tree (write-once, content-addressed where possible).** Each item is restored hot when needed:

- `data/` holds immutable pinned inputs (kvt-raw, the datasets cache, generic-mix, self-study, bcb_env reference files, qmsum keyfacts). They are keyed by pin/version and have a `MANIFEST.json` (path, size, sha).
- `policy/<receiver>/<policy_key>.json` plus `.manifest.json` uses one format for local and OpenRouter answers. The key is a hash of: receiver rev, prompts sha, cont/cap, sampling, seed, chat family/effort and source (`local:<gpu>` or `openrouter:<model>@<provider>`). This removes the `KVT_GLM5_POLICY` versus `KVT_POLICY_STORE` split. OpenRouter raw replies go under `policy/_raw/<key>/`.
- `stats/<pair>/moments-<key>.safetensors` holds nu-free stage-1 sufficient statistics for **all** pairs, generalising `glm5_map.py:860-905`. They are kept permanently, not as resume state. A nu sweep then re-solves in minutes and never recaptures.
- `maps/<pair>/` holds `_base_cache/`, mapper, selection and config records, and `manifest.json`. These are immutable files named by hash.
- `results/` is **one** tree for all pairs and studies: `reason/<bench>/{native/<model>,<pair>}/`, `cache/{native,transfer}/`, scores beside them. Eval rows are already keyed by settings hash and mapper digest, so studies become views (sweep JSON) instead of directories.
- `resume/<pair>/<key>/` holds checkpoints. They are synced, and for stage 2 only the latest snapshot is kept.
- `runs/<study>/{logs,queue,plots}`.

**Hot local, never synced:** weights (`/dev/shm` or NVMe), venvs, harness envs, capture store, teacher store, tokcache, locks, queue working files, scorer tmp.

**One restore tool (`kvt.sync restore --pair A->B [--study S]`).** Run as a single serial reader. From the pair it works out which data pins, policy keys, moments, maps, `results/` for the pair, natives of both models and resume entries it needs. It copies only files that are missing or whose size or sha differs from the durable manifest. It never deletes.

**One push tool (`kvt.sync push [--loop 600]`).** One writer under a local flock, with a `timeout stat` probe. It tracks what was pushed in a **local ledger** of `(rel path, size, mtime_ns, sha)`, which replaces rsync's quick check and needs no utime on geesefs.
- Immutable hash-named files are copied once with `shutil.copyfile` straight to a `.part` name, then renamed. A rename of a big file on geesefs is a copy, so instead: write to the final name and add a `.sha256` sidecar last.
- Growing `.jsonl` files are re-copied whole only when their size changes.
- It never deletes, and is called again after each pipeline step finishes and before a pod stop.

**Weights and venvs:** see open questions 1 and 7. One `tools/pod/setup.sh` reads model pins from `kvt/registry.py` only, and runs venv, weights and restore in parallel (Mistral `setup_new.sh` is the model for this).

## OPEN QUESTIONS / AMBIGUITIES FOR THE USER

1. **Weights on `/workspace`?** The GLM-5.3 receiver is 755 GB and is re-downloaded on every pod. One option is to store plain files (`hf download --local-dir`, no symlinks) on the volume and copy them once per pod with one reader. That depends on geesefs throughput beating HF/xet, which hasn't been measured. Or keep downloading?
2. **Migrate existing data or start fresh?** Should the existing `/workspace/lambda_OT/kvt` study dirs (`v2_sup1k`, `receiver1017`, `nonqwen1018`, `mistral1018`, `glm1018`, plus main store and `policy_answers`) be merged into the new single tree? Merging means a large one-off geesefs copy. The alternative is to freeze them as read-only legacy and start the new tree with only the three current pairs' maps, natives and policy files copied over. What should the new durable root be called?
3. **Keep GPU-model keying?** The capture, base, teacher and resume keys include the GPU model, so an H200→B200 move refits and recaptures everything. Keep it strict (current rule: never mix GPU types), or relax it for resume and base caches?
4. **Persist captures or only moments?** Captures are 47-184 GB per model or pair. Moments are about 16 GB for GLM. My suggestion is moments only, generalised to Qwen/Mistral. That changes `kvt/learn.py` and needs a SCHEME bump in `kvt/basecache.py`.
5. **Resume on `/workspace`: how often and how big?** Should GLM's 16 GB moments and stage-2 AdamW state be pushed on every held-out check, every N minutes, or only at stage boundaries?
6. **Unify policy formats?** The local `KVT_POLICY_STORE` files and the GLM OpenRouter contract file would become one schema keyed by source. Is it OK that this changes the policy keys and file names of existing answers (no backwards compatibility)? And should OpenRouter raw replies be durable? I'd say yes, since they cost money.
7. **Wheelhouse or venv tarball on `/workspace`?** A uv cache on geesefs fails, but a single wheelhouse directory or venv tarball might work. This could save the repeated PyPI-stall workarounds and the kv-venv5/or-venv builds. Also: should the transformers-5 venv (GLM) become a declared second uv project rather than a `cp -a`+`sed` copy?
8. **Durable set for logs, queue and plots.** Should they be durable (Mistral syncs them, GLM syncs logs only)? Should plots also be committed under `plots/` in git as today?
9. **Sync semantics for growing result files.** Whole-file copy on every size change could be expensive for large DevEval `.jsonl` files. The alternative is pushing only after a job finishes, which loses up to one job's progress on pod death.
10. **What to keep.** Should the dead GLM-4-9B / GLM-4.7-355B download, the ERNIE pair (`nonqwen1018`, ERNIE byte tables in `kvt/reason.py`) and `sft1015` / `reason_mappers` (file:G2n8 maps used by 1017 plots) stay supported, or move to archive?
11. **Durable tree and `kvt.index`.** Should the index cover the whole durable tree (it currently scans only `mappers` + `q1006*`), and should study views (sweep JSONs) be the only way plots locate results, replacing `--v2-env` / `--rev-env`?