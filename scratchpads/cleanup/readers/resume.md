# Resumability audit of every KVLingo pipeline stage (read-only)

Repo `/home/xiaoqingsun004/kv_cache`, branch `lily`; GLM pod scripts read from `snapshot/glm5-1018-20261019`. No files were changed.

## 0. The resume mechanism today (`kvt/resume.py`, 236 lines)

**`ResumeState(prefill, decode, name, fields)`** (`kvt/resume.py:106`)
- Directory: `resume_root(A,B)/<name>/`, where `resume_root` = `$KVT_RESUME_ROOT/<A>-to-<B>`, else `$KVT_MAPPER_ROOT/<A>-to-<B>/_resume` (`:83-87`).
- It holds `state.json` with `{key, fields, entries}`. `key` = sha256(fields)[:16].
- A state whose key does not match is ignored, and the next write overwrites it (`:124-128`). Nothing ever garbage-collects states that match no current run.
- API:
  - `put` / `get`: small JSON entries, written atomically.
  - `save_artifact` / `load_artifact`: mapper artifacts, checked against sha256 and digest.
  - `save_tensors` / `load_tensors`: raw safetensors (tmp file + `os.replace`), sha-checked.
  - `clear()`: rmtree.
- Floats are stored as `float.hex`. A failed checkpoint write only prints a warning (`:143`, `:167`, `:212`).
- `KVT_RESUME=off` disables it. `KVT_TEST_CRASH_AT=<point>[:kill]` triggers simulated crashes (`:39-49`).

**Fields commonly hashed into keys:** exact token ids (`tokens_sha`), GPU model (`device_identity`, `:64`), torch version, dtype, base digest, config.

**Users:**
- `kvt/learn.py`: ridge slots and stage-1 bases.
- `kvt/select_k.py`: NRMSE sums, plus its own `<selection>.progress.json` (`select_k.py:112`).
- `kvt/distill.py`: Qwen/Mistral stage 2.
- `kvt/glm5_map.py`: GLM moments, NRMSE and stage 2.
- `kvt/attn_calib.py` and `kvt/task_stage2.py`: HeteroFold, a legacy method.

**Not covered:** `kvt/reason_distill.py` (KVLingo `data="traces"` task stage 2) has no resume, and neither does anything outside the fit itself: policy answers, evals, scoring and queues each have their own ad-hoc scheme.

---

## 1. Stage by stage: what happens when the process is killed and restarted

### (a) Policy answers

**Local generation: `tools/gen_policy_answers.py` → `kvt.distill.mixed_thinking_turns` (`distill.py:1972`) → `policy_continuations` (`distill.py:2065`)**
- Unit of work = one `policy_continuations` call per thinking group. sup1k has 1,380 rows split into 2 groups.
- The file is written once, at the end (`distill.py:2146-2152`: whole record, `.tmp` then replace).
- **A kill mid-generation loses the whole group.** For 32B or 128B that is up to about half of 1,380 × 1,024-token samples. On restart, a group whose file exists and validates (`:2096-2100`) is reused; a missing group is regenerated from scratch.
- Per-row streams `item_seed(0, str(i))` (`:2126`) mean a row's tokens do not depend on batching. Per-row incremental persistence would therefore be safe and exact, up to bf16 noise, but it is not implemented.
- Store key (`policy_store_path`, `:2034-2062`): sha of the decode name, prefixes token digest, cont_len, sampling, seed, stop ids, item_keys, plus the map digest for mapped rollouts.
- Location: `$KVT_POLICY_STORE`, default `<mappers>/../policy_cont`. The pods set it to local paths (`/root/rs/policy_cont`, `/root/m18/policy_cont`).
- Minor issue: the tmp name is a fixed `path.with_suffix(".tmp")` (`:2150`), so two concurrent writers of the same key would collide. `kvt/resume.py` and `cache.py` use host/pid tmp names instead.
- The `gen-<M>.json` manifest (`gen_policy_answers.py:175`) and `tools/policy_answers_manifest.py` run only after full success. Copying to `/workspace/lambda_OT/kvt/policy_answers/<M>/cap1024/` is a manual one-writer step (`tools/receiver1017_pod/sync_ws.sh answers <M>`).

**OpenRouter: `tools/or_native.py policy` (`:401-460`)**
- Granularity is per row: one raw JSON per row id in `--raw-dir` (tmp then replace, `:445-447`). A restart skips rows whose file exists. This is the best-resumable stage in the repo.
- Gap: rows are claimed with `O_EXCL` `<i>.claim` files (`:430-436`). After a kill, stale claims make those rows **silently skipped forever** until someone runs `--clear-claims` by hand (`:408`).
- Failed requests ("no reply", `:440`) are left for a manual re-run. The pass still ends "done", and `policy-package` then refuses to package while rows are missing (`:475-477`).
- **It writes a different contract from the local path.** `policy-package` produces one `KVT_GLM5_POLICY` JSON `{rows: {row_id: ids}}` (`:463-524`), which only `kvt/glm5_map.read_policy` (`glm5_map.py:560`) reads. The Qwen/Mistral path reads hashed `KVT_POLICY_STORE` group files instead.
- The policy mode is hardcoded to GLM: `fmt.family != "glm5_high"` refuses (`:352`), and `CORPUS, N_ROWS = "generic-selfstudy", 1380` and `CONT_LEN = 1024` are constants (`:341`, `:367`).

### (b) Stage 1: capture, sufficient statistics, ridge

**Generic KVLingo, used by Qwen and Mistral (`learn.py:498-529`, `_fit_relative_depth_stage` `:572`)**
- A finished base is cached in `<pair>/_base_cache/ridge_distill_base-<bkey>` (`kvt/basecache.py`). The key covers exact token ids, stride, λ, nu, centering, dtype, fit-device type, GPU and torch. A hit skips stage 1 entirely.
- Moments path (accelerator fit device, the default):
  - **The streamed float64 moment accumulation (`_stage1_moments`, `learn.py:112`) has no mid-pass checkpoint.** A kill during it redoes the whole accumulation.
  - The captures themselves sit in `capstore` (`kvt/capstore.py`), default `/dev/shm/kvt-cap`; Mistral uses `/root/kvt-cap`. They survive a process kill but not a pod restart or move. They are not synced to `/workspace` (184 GB for the Mistral pair).
  - With capture hits, a re-run only re-accumulates, which costs minutes. On a fresh pod it costs a full recapture.
  - After the fit, the base is saved to resume (`learn.py:608-609`). The held-out NRMSE is then checkpointed per doc (`select_k.heldout_nrmse`, `select_k.py:72-105`) and the state is cleared after `basecache.save` (`:527-529`).
- Full-tensor path (CPU fit): no resume at all (`_base_resume` returns None, `learn.py:665-669`).

**Ridge (legacy) path (`learn.py:362-409`)**
- Each candidate-k mapper is written and registered before NRMSE and select_k.
- select_k keeps per-(k, doc) progress in `<selection>.progress.json` next to the selection file.

**GLM (`glm5_map.learn`, `:914-997`)**
- The base cache lives in `<pair>/_base_cache/glm5_base-<bkey>.safetensors`. It uses the same `basecache.base_key` but a separate code path.
- Moments are checkpointed every `KVT_GLM5_MOMENTS_EVERY` docs (default 20) via `save_tensors("moments")` and resumed (`capture_moments`, `:330-375`). This is better than the generic path.
- The moments state is keyed **without nu or chat** (`glm5_moments-<mkey>`, `:876-880`), so another nu re-solves from it. It is **intentionally never cleared** (about 16 GB, `:995-996`).
- There is a legacy-name fallback (`glm5_stage1-<bkey>`) and a `KVT_GLM5_MOMENTS_IMPORT` mechanism that brute-forces a base-key match over nu = 1..64 (`:881-909`). Both are back-compat cruft.
- NRMSE sums are checkpointed per doc (`heldout_nrmse`, `:276-315`) and cleared after the base save.
- **The GLM path checkpoints moments mid-pass; the generic path does not.** Same concept, two implementations.

### (c) Stage 2: distillation

**Generic (`distill.distill_artifact`, `distill.py:1565-1917`)**
- At every held-out check (`eval_every`; 5 steps in sup1k) it calls `save_distill_resume` (`:2192`). That saves params, AdamW state (all keys), the best snapshot, best loss and step, the `PatienceTracker` (best, best_step, bad, curve) and mlp z stats.
- Restart: `load_distill_resume` (`:2212`) restores all of it and continues at `start` (`:1763`). A crash after the stopping check but before the save is handled (`:1785`).
- Data order is the deterministic `(step*eff_batch+j) % n_train` (`:1795`, `:1799`), with no shuffle and no RNG during training. The lr is a pure function of the step (`_cosine_lr`). So a resumed run follows the uninterrupted trajectory up to kernel non-determinism.
- Adapter init uses `torch.randn` (`:654`) seeded by `RunConfig.seed` (`learn.py:205-208`); on resume the params are overwritten anyway.
- Resume key (`distill_resume_state`, `:2157-2180`): base digest, DistillConfig dict, train+held-out token digest, dtype, GPU model, torch. The config dict has a hand-maintained "drop if default" list of fields added on 10-15, 10-17 and 10-18 (`:2170-2175`), which is back-compat cruft.
- Name = `kv-distill-<hash(fields)>`.
- State is cleared only after the mapper is saved and the store is recorded (`keep_resume`, `learn.py:532-561`).
- Not resumed: trajectory-snapshot runs and top-k teacher runs (`:1760-1762`).
- **Lost on restart:**
  - The in-RAM teacher memo (`KVT_TEACHER_MEMO_GB`), so every restart recomputes the teacher logits as the cache warms up.
  - `teachercache.py` persists only held-out teachers, in `/dev/shm`, and the Mistral env turns it off (`KVT_TEACHER_STORE=off`).
- `KVT_DISTILL_STOP_FILE` (`:1831-1838`) ends training at a check and finalizes, which clears resume. There is no "pause and continue later".

**GLM (`glm5_map._distill`, `:677-816`)**
- The same concept, re-implemented: `_save_stage2` / `_load_stage2` (`:626-674`).
- The tensors are named differently (`cur.* / best.* / opt.*` vs `p{i} / o{i}.* / best.*`). The step convention is off by one relative to Qwen (`range(start+1, steps+1)` vs `range(start, steps)`). The best-step semantics differ (Qwen: `-1` = base; GLM: `0` = base).
- The resume name is `glm5_stage2-<calib_key>` (`:1010`), **not a hash of its fields**. Two GLM configs sharing a calib_key overwrite each other's state. The key fields use `repr(cfg)`, which is fragile.
- The teacher memo is in RAM. GLM set `KVT_TEACHER_MEMO_GB=420`, about 330 GB of logits, so a restart re-pays all of it.

**Mistral** uses the generic `distill.py` with a `device_map` receiver, so resume behaves the same as Qwen.

### (d) Mapped-arm evals (`kvt.reason.run`, `reason.py:729-1029`)

- Result file per (bench, pair, arm, settings hash): `results_path` (`:519`). Natives are keyed by model instead: `native_results_path` (`:540`). The settings include REASON_VERSION, sampling, seed, max_new, chat family, gpus, `batch` (natives) and `mapper_digest` (transfer arms). `examples` is **not** in the key.
- Restart: `read_results` gets the done ids and only missing items run (`:1004-1007`). Rows are appended in batches; `flush` (`:952-959`) runs at most every `KVT_FLUSH_EVERY_S`=60 s and in `finally`.
  - SIGKILL or OOM-kill loses up to 60 s of finished rows plus all in-flight generations.
  - SIGTERM does not run `finally` because there is no handler, so it loses the same.
- **Bug risk:** `read_results` calls `json.loads` on every line without a try (`:628-629`). A torn last line from a kill mid-write, or a geesefs partial write, raises JSONDecodeError on restart, and the whole arm becomes un-resumable until someone fixes the file by hand.
- "First 100, then finish": run `--examples 100`, then `--examples 500`, which extends the same file. `--items-from N` (`:744`, `:756`) allows disjoint ranges in parallel, but two processes then append to the same file with no claim or lock. That is fine for whole-line appends on local disk and risky on geesefs.
- `auto_batch` is computed from the FULL item set (`:878-885`), so the native key, which contains the batch, is stable between n=100 and n=500. **If the user changes `--batch` for speed, natives get a new file and the old rows are orphaned.** The batch is in the key only for historical static-sampler reasons (`:529-537`).
- `--retry-oob-from` (`:1005-1025`):
  1. A first pass at max_new = N goes to its own file.
  2. Only items whose first pass ended `out_of_budget` are re-run, into a separate retry file (salted stream).
  3. `merge_retry` combines the two per item.
  Both phases are resumable in the same way. The first pass must finish before the retry list is complete; a restart recomputes the todo list correctly.
- There is a legacy native-file migration block (`:896-903`), which is back-compat cruft.
- Long and short QA (`kvt evaluate-benchmark`, `kvt/cache.py`):
  - One whole-file JSON per (pair or model, bench), atomic-replaced on flush (60 s throttle, `evaluate_benchmark.py:750`).
  - **Bug risk:** `_read` treats a corrupt or unreadable file as `{}` (`cache.py:44-51`). The next `flush` then writes `{**{}, **self.data}`, which **drops every row the process did not load**. A transient geesefs EIO at startup can wipe the cache file.
  - `--gpus N` sharding (`cli.py:234-273`) uses a random `uuid` run id (`:252`). If the parent is killed, the shard files `*.shard-<uuid>-i.json` are never merged and are invisible to later runs, so the work is recomputed.

### (e) Native evals

- Local natives go through the same `kvt.reason` code, keyed by model, and share files across pairs.
- `tools/native_eval.py` covers evaluate-benchmark natives with the same cache keys.
- OpenRouter natives (`or_native.py native`, `:301-337`):
  - They write to the same `native_results_path`, but the key adds `api={service, model, provider, reasoning}` and has no `batch` (`arm_keys`, `:219-232`). Local and API natives of the same model therefore land in **different files**, and the plot or analyzers must choose between them.
  - Rows are appended one per row under a thread lock (`:287-289`), so resume granularity is a single row.
  - A failed request is dropped with "left for a resume" (`:282-284`). The pass reports done, so a rerun loop is needed. `ask` has 8 attempts with backoff (`:140-166`).
  - The retry pass is computed from rows present after pass 1, so a first-pass row that was never generated also never gets a retry until a rerun.

### (f) Scoring

- DevEval (`gen_deveval.score_files`, `:865-960`), BCB (`gen_bcb.py:425-468`) and MATH-500 (`gen_math500.score_files`, `:346-381`): score rows are keyed by (id, sha256(text), scorer version), so a re-run skips rows already scored. **But new rows are written only once, at the very end of the invocation, for all files** (`gen_deveval.py:949-952`, `gen_bcb.py:459-462`, `gen_math500.py:377-380`). A kill midway through a multi-hour DevEval harness run loses everything scored in that invocation.
- QMSum judge (`tools/qmsum_score.py:324-379`) flushes every 20 rows and is properly resumable. Missing judgments are reported and re-run.
- Location is inconsistent: DevEval uses `<result>.scores.jsonl` beside the result; bcb, math500 and qmsum use `_scores/<result>.scores.jsonl`.
- The DevEval scorer version is set by env (`KVT_DEVEVAL_SCORER_VERSION`, `gen_deveval.py:91`). Pods set `deveval-score-v2-clean`, the code default is `v1`, and the plot requires `v2-clean` (`plot_1013_p1.py:762`). Forgetting the env silently writes v1 rows.
- Autoscore drivers:
  - `tools/mistral1018_pod/autoscore.sh` greps `worker_big.log` for `end … rc=N` and marks the job done **whatever the rc**. A failed score is never retried, and a failed generation job still gets "scored".
  - The GLM `score_after_evals.sh` / `or_score_*` scripts are similar ad-hoc waiters.

### (g) Plots

`tools/plot_1013_p1.py` (1,178 lines), `plot_1018_mistral.py` and `plot_receiver_ladder.py` are stateless: they re-read every result and score file each time and show an incomplete arm as "pending (k/N)" (`plot_1013_p1.py:38`, `:633`). Nothing needs resuming. The cost is a full re-read and re-extract each time, and env-var root overrides (`--v2-env KVT_CACHE_ROOT=…`) mean the inputs are not self-describing.

---

## 2. Runners, queues and auto-restart

| runner | on kill of a job | on kill of the runner |
|---|---|---|
| `tools/qmulti.py` (generic) | the claim dir `claims/<id>` stays, so the job is **never re-run** until `reset`; no rc is written to done.txt | workers restart cleanly; claimed jobs stay stuck |
| `tools/receiver1017_pod/worker.sh`, `tools/mistral1018_pod/worker.sh` | the line is popped (`sed -i 1d`) **before** running, so a killed job is **lost from the queue**; the log has `start` with no `end` | same |
| GLM `fit_glm5_autorestart.sh` / `fit_glm5_nu16_autorestart.sh` (snapshot) | re-runs the whole `kvt learn` up to 6×, 30 s apart; relies on in-process resume; stop file `STOP_GLM5_*RESTARTS` | n/a |
| GLM `evals_after_fit.sh` | waits with `until grep FIT_DONE`; 3 attempts per bench, relying on kvt.reason file resume | waiter chains (`restart_waiters.sh`, `*.disabled`, `*.paused`) are fragile |

Only GLM had automatic retry. Each pod kit carries its own worker, sync, restore and autoscore copies: 23 files for mistral, about 31 for receiver1017, about 50 for the GLM snapshot, plus `tools/ft1015/{scorer_loop,judge_loop,restart_scorers,rescore_resumed,rescore_timeouts,tmp_watchdog}.sh/py`.

## 3. Where durable state lives, and the sync gaps

- **Code defaults point at /workspace:** `KVT_REASON_ROOT` and `KVT_CACHE_ROOT` default to `/workspace/lambda_OT/kvt/...` (`reason.py:512`, `cache.py:32`), and `KVT_DEVEVAL_ROOT` likewise. The pod envs override every root to local disk (`rs_env.sh` in both kits, GLM `kvenv-glm.sh`) and mirror with one rsync writer. The durable/hot split is therefore an env convention, not part of the design.
- **Mistral (`sync_loop.sh`):** mirrors runconfigs, cache, reason, mappers (including `_resume` and `_base_cache`), runs, plots, logs and q every 600 s. `restore.sh` reads them back last. This is the best of the three. Capstore (184 GB) and policy_cont are not mirrored back; policy answers are restored from the shared answers dir.
- **1017 (`receiver1017_pod/sync_ws.sh`):** a one-shot run, not a loop, and it **excludes `_resume/`** and `native/1.7B/`, `native/8B/`. Fit resume state was never durable for the Qwen ladder.
- **GLM (`sync_ws.sh`):** mirrors resume, policy, mappers, runconfigs and reason with **`--delete-after`**, and the GLM `restore.sh` does **not** restore resume, mappers, reason or policy (only datasets, selfstudy and one rc).
  - **Hazard:** start `sync_ws.sh` on a fresh pod before copying state back, and the next pass deletes the `/workspace/.../glm1018/resume` mirror, including the 16 GB moments that took about 3.5 h to capture.
- **Resume keys include the GPU model** (`device_identity`) and the torch version. State mirrored from H200 is ignored on B200 (Mistral ran on 2×B200 while the other pairs ran on H200). Under a float-tolerance policy, this makes cross-pod resume of moments impossible.

## 4. Summary table

| stage | current resume granularity | gaps / bugs | unified design should |
|---|---|---|---|
| policy answers, local | per thinking-group file (about 690 rows), written at the end | a kill loses the group; fixed `.tmp` name; manifest only after the full run; format differs from GLM | append per-row shards (key = row id + full sampling key), finalize into one contract file; one `PolicySource` interface (local or OpenRouter) writing the same contract for every pair |
| policy answers, OpenRouter | per row file | stale `.claim` blocks rows forever; failed rows need a manual rerun; GLM-only constants and format | claim with a lease or PID check; auto-retry loop until complete; same contract as local; model, revision and provider pinned in the key |
| stage-1 capture / moments (generic) | none during accumulation; base saved after the fit; NRMSE per doc | capstore in tmpfs, lost on pod loss; no mid-pass checkpoint; CPU path not resumable | checkpoint moments every N docs (port the GLM `capture_moments` logic into a model-agnostic accumulator) |
| stage-1 (GLM) | moments every 20 docs; NRMSE per doc | legacy `glm5_stage1-*` fallback and `KVT_GLM5_MOMENTS_IMPORT` brute force; moments never GC'd | same generic accumulator; an explicit "keep moments" policy plus a `gc` command |
| base cache | whole base, content-keyed | a separate GLM implementation of `_base_cache` writes | one `basecache` used by every adapter |
| stage 2 (generic) | every `eval_every` steps: params, AdamW, best, tracker; deterministic order | teacher memo lost on restart; hand-kept "drop default fields" list; stop-file finalizes; traces path unresumable | one `Stage2Trainer` with a single checkpoint format; optionally persist teacher logits to local disk; drop the compat lists |
| stage 2 (GLM) | same concept, own format | name not hashed (clobber risk); `repr(cfg)` key; off-by-one and base-step convention differences | share the trainer; model-specific parts reduced to the doc-KL forward |
| evals (kvt.reason) | rows appended, flushed ≤60 s | torn last line breaks `read_results`; no SIGTERM flush; native key contains `batch`; no per-item claim for parallel shards; legacy migration block | tolerant reader (skip a bad trailing line); flush on SIGTERM; drop `batch` from native keys (needs a migration decision); built-in sharding by item range with merge |
| evals (evaluate-benchmark) | whole-file JSON every 60 s | corrupt read becomes `{}`, then flush wipes the file; uuid shards orphaned on kill | refuse to overwrite on a read error; deterministic shard run id and merge on startup |
| natives (local / OpenRouter) | same as kvt.reason / per row | different keys for local and OpenRouter; failed API rows silently missing | one native key plus a `source` field (decision needed); retry until complete |
| scoring (deveval / bcb / math500) | per (id, text sha, scorer) at re-run, but written at the end of the invocation | kill loses the whole invocation; scorer version set by env; inconsistent score paths | append per repo / chunk; scorer version in code; one `_scores/` layout |
| scoring (qmsum) | every 20 rows | none major | — |
| plots | stateless | env-dependent roots | read from a run manifest |
| queues | qmulti claims stay; shell workers pop before running | killed jobs lost or stuck; autoscore ignores rc | one queue: claim → done with rc, auto-requeue on worker death (lease), retries N, dependencies |
| sync | three hand-written rsync loops | 1017 excludes `_resume`; GLM `--delete-after` with incomplete restore | one `sync.py` (ONE writer, no `--delete`), one `restore.py` mirroring the same set; hot root local, durable root `/workspace/<campaign>` |

---

## OPEN QUESTIONS / AMBIGUITIES FOR THE USER

1. **Resume across GPU types and torch versions.** Every resume key includes the GPU model and torch version, so H200 state is discarded on B200. Given "float or GPU noise is fine", should resume (moments, stage-2 state) and the base cache be allowed across GPU models and torch versions, with the provenance recorded instead?
2. **Policy-answer contract.** Qwen and Mistral use hashed `KVT_POLICY_STORE` group files; GLM uses a `{rows: {id: ids}}` file with all rows thinking-on. Which one becomes the single format? Should the local and OpenRouter sources be interchangeable for the same (model, revision) with the identical key, or keep the source in the key?
3. **Native result keys.** Local natives are keyed with `batch`; OpenRouter natives with `api` and no batch. Should `batch` be dropped from native keys? That requires renaming or migrating existing native files, or accepting a one-time recompute. Should local and OpenRouter natives of the same checkpoint count as "the same arm"?
4. **Teacher logits on restart.** Should stage-2 teacher logits persist to local disk (GLM: about 330 GB) so restarts are cheap, or is recomputing on restart acceptable?
5. **Stage-1 moments retention.** GLM keeps moments forever (16 GB) so another nu can re-solve. Should this become the universal policy, with moments keyed nu-free and stored durably on `/workspace`, or should state be cleared after the fit?
6. **Mid-pass moments checkpoints for the generic path.** These cost some I/O per N docs; acceptable at N = 20?
7. **Durable vs hot roots.** Should code defaults stay pointing at `/workspace` (with pods overriding to local), or flip so the defaults are local hot roots plus an explicit durable mirror? Which artifacts must be durable: resume state, captures (184 GB), base caches, policy answers, results, scores, logs?
8. **Old resume state.** Can existing on-disk resume states with older layouts (`glm5_stage1-*`, `KVT_GLM5_MOMENTS_IMPORT`, the 10-15/10-17 default-drop lists in `distill_resume_state`) be invalidated? No backwards-compat means in-flight fits restart.
9. **`KVT_DISTILL_STOP_FILE`.** Should it remain "finalize now", or become "pause" (keep the resume state and finish later)?
10. **One queue runner.** Should it replace qmulti, the two shell workers and the GLM autorestart, and with what retry policy (N attempts, backoff, give up)? Should a job killed by a pod loss auto-requeue?
11. **Scoring after a failed generation.** Should scoring run automatically when the generation exited non-zero (scoring whatever exists), or only when rc = 0?
12. **Is `--items-from` parallelism over one result file a supported mode?** It needs a lock or claims, or per-shard files merged afterwards.
13. **HeteroFold, ridge-k-selection and trace-stage-2 (`reason_distill`) resume code.** Keep and unify it, or drop it with those archived methods?