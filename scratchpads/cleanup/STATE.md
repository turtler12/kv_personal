# Night STATE: read this after any session restart, then continue

The goal (user, asleep): keep refactoring/cleaning all night, then do ≥10 measured speedup rounds documented in docs/SPEEDUPS.md, with a clean round every 3 speedup rounds. In the morning, have the pipelines READY but NOT started (see NIGHT_PLAN.md). Never ask the user anything; keep working.

## How to resume after a restart
1. Look at the workflow journal of the current step (path below). If an agent has no result, relaunch:
   `Workflow({scriptPath: <script>, resumeFromRunId: <run>})`. Finished agents replay from cache.
2. Check background agents (the baseline perf agent writes `docs/perf_baseline_old.md`; if it is missing, relaunch the baseline task).
3. Commit finished work often: `git add -A kvt configs tests scripts scratchpads docs; git commit` on lily, local only. Push only cleanup-wip, never main.

## GOAL (user, 2026-10-21 06:45 UTC; stop only at 07:00 Pacific = 14:00 UTC)
A complete, UNIFIED, SPED-UP FAST code with SEVERAL rounds of iteration, so that in the morning the user can launch the
Qwen ladder, Mistral and GLM mapper training (+ evals) with everything ready except the pod. Use the one H200 for all
tests; tell the user in the morning if a bigger pod is needed for big-model tests. Focus: code speedup + unification.
Night schedule (UTC): 06:50 round 2 (run wf_84a8fb7b-d04) || READY agent (pipelines ladder-qwen1.7b / mistral / glm /
qwen8b-task + docs/RUN.md + tests/pipelines_ready; blockers -> ifc_READY.md); then round 3+ with the ADVERSARIAL script
scratchpads/cleanup/speedup_round_adv.js (scouts + red-team auditor + correctness breaker + perf skeptic; user 07:10: 'send
adversarial agents', speedups until LITERALLY nothing else can be found), round 3 args.must = {iteration: contents of scratchpads/cleanup/round3_must_iteration.txt} (user 07:25: stage-1-only nu sweep + held-out knee, any config), args.pre = contents of scratchpads/cleanup/round3_pre.txt (READY done 07:35: 4 pipelines plan clean, suite 1202 passed; blockers GLM parity, fresh-pod restore, concurrent pipelines, plan cost summary, LEGACY labels);
keep launching rounds while the auditor says REMAINING_WINS: yes; more rounds while time remains and scouts find >=1.3x; by ~13:00 the final
clean/unify round, docs, suite green, push lily (ssh://git@ssh.github.com:443/TrustAI-Inc/kv_cache.git, works from this VM),
then the morning report (per-round BEFORE/AFTER/SPEEDUP + RUN.md summary + pod needs).
Priority (user, 07:00 UTC): EVERYTHING sped up first. ONLY when scouts find no more real speedups: Qwen3.5 DeltaNet prep
(0.8B -> 4B, Gated DeltaNet hybrid): make kvt able to run STAGE 1 on it and measure linear predictability of the target's
DeltaNet "kvab" (per-token k, v, a/alpha, b/beta) from the source, vs the Qwen3 1.7B->8B KV baseline. Input: the peer session
"kvt deltanet mapper" wrote scratchpads/cleanup/deltanet_handoff.md (design, layouts, traps; no numbers yet; fla not in uv.lock).

Watchdog: session cron e038f3c8 every 10 min runs scratchpads/cleanup/watchdog.sh (stale agents / pod / disk); recreate it after a session restart.
User (07:20 UTC), for the MORNING REPORT (after the speedups): (a) the user thought sup1k was the default for ALL pairs
(READY made Mistral train only sup1k_nu16 and GLM only sup1k): propose ONE SIMPLE CANONICAL recipe for the three runs
(qwen ladder, mistral, glm), as parallel as possible, every field explicit (no hidden defaults); per pair only the layer
count (user picks it from the stage-1 held-out loss knee; another session studied that), context length and data differ;
show it as one table of every field per pair; DISCUSS it with the user (do not impose it); the CODE stays modular and works with any config. (b) Long context > 32k (full context) must be FAST: directive 6 in
docs/SPEEDUPS.md, in the adversarial rounds' RECIPE.

User (07:40 UTC): IF the speedups (+ final clean, docs, push) are done by 05:00 Pacific = 12:00 UTC, implement and LAUNCH a
PRELIMINARY Qwen3.5 0.8B -> 4B run: learn a mapper (stage 1 + held-out loss), then check quality + deveval (one or two evals
is enough), to see if it even somewhat works. Do it in a SEPARATE BRANCH + WORKTREE (e.g. branch qwen35-prelim, worktree
~/kv_cache_qwen35), never on lily (lily = the hard-built clean code). Use deltanet_handoff.md; fla is not in uv.lock.

Rsync: ALL four ref dirs complete on this VM (verified 0 diffs 07:08); kvt_ref on the pod; kvt_data_ref: VM->pod link is slow (~0.25 MB/s, starves podtest syncs), so the pod copies the missing files itself from /workspace/lambda_OT via --files-from=/root/kvt_data_ref_files.txt (log /root/data_ref_copy.log, DONE line when finished). Old note: the user rsync of kvt_data_ref / kvt_untracked_20261019 may still be
running (ssh alias `orcd` control master); not needed by the speedup rounds.

## Machine (2026-10-21): everything runs from this GCP VM `onetriangle` (home /home/xiaoqingsun004, 4 CPUs, 15 GB RAM, 197 GB disk)
- Every `/home/xqsun` path in the repo and in ~/.claude was rewritten to `/home/xiaoqingsun004` (Claude-side backup:
  claude_files_backup.tgz in the 0b24e5e9 session scratchpad). Lead VM: 4 CPUs, 15 GB RAM, so no heavy python here (tests go to the pod).
- Round 2 run `wf_f7be6002-d58` died in a machine outage: its journal has only scout starts, no results. Restart round 2 from scratch.
- Pod restarted: new port 13947. Rebuild after any restart: sync code to /root/kvc, then
  `setsid nohup bash /root/kvc/scratchpads/cleanup/pod_bootstrap.sh > /root/bootstrap.log 2>&1 &` (venv from the
  /workspace env artifact in ~30 s, then weights, then tokenizer/config files into /root/hf-hub), and from this VM
  `rsync -rlt ~/kvt_ref ~/kvt_data_ref root@<pod>:/root/` (golden tests read them; without them ~37 tests skip).
- ~/kvt_ref, ~/kvt_data_ref, ~/kvt_scratch, ~/kvt_untracked_20261019 are on this VM. ~/kvt_ref_venv was NOT
  (rebuild it from ~/kvt_ref_venv_manifest.txt only if a task needs old-code golden values).

## Current step
- 2026-10-22 ~14:45 UTC: TENSOR PARALLELISM PROMOTED TO LILY (user): lily = former branch tp (5fa97ef2; tp kept as a
  pointer, its worktree removed). Pre-TP lily = tag backup/pre-tp-20261022 (pushed) + plain copy ~/kv_cache_pre_tp.
  Rollback: git checkout backup/pre-tp-20261022 (or tensor_parallel = "off" per pipeline for the old layer split).
  No GPU pod is up (the 4x H200 was stopped): podtest.sh's default pod is gone; pass KVT_TEST_POD / KVT_TEST_PORT.
- 2026-10-22 14:00 UTC: OVERNIGHT TP RESULT (branch tp, worktree ~/kv_cache_tp; lily untouched except small fixes):
  * TP for Qwen3, Mistral, ERNIE (MoE expert parallel), Qwen3.5 (DeltaNet heads) and GLM (MLA heads, latent /
    indexer replicated, expert-parallel MoE, sharded FP8 loader, expert-only Flash source); training (capture, nu
    sweep, stage 2) + generation; tensor_parallel = "auto" default on tp; never in a key.
  * Measured on 4x H200 (docs/TP_VALIDATION.md): Mistral-128B decode 304 -> 846 tok/s at TP4 (2.8x; +1.15-1.2x
    from NCCL_GRAPH_MIXING_SUPPORT=0), stage 2 20.3 -> 9.2 -> ~4.2 s/step at TP4; Qwen3-32B stage 2 5.9 -> 3.8 s/step
    TP2 (+1.5x flash backend); evals within the paired CI of the stored ladder / Mistral results; GLM-5.3 4-layer cut
    TP4 vs TP1 KL 5e-4, grads within 2%.
  * Iterations: tp-build review+fix, tp-families review+fix, GLM-morning agent, rounds 1, 2, 3, 4, 8, 9, 10 (+ round 7
    breaker); full CPU suite on tp: 0 failures (lily: ~30 GPU-only failures with GPUs hidden).
  * Morning: docs/GLM_MORNING.md (tp branch). Pod 4x H200 213.181.111.140:10759 can be stopped after the final push.
- 2026-10-22 04:50 UTC: OVERNIGHT TP (user, plan ~/.claude/plans/rippling-doodling-gray.md; HARD deadline 15:00 UTC = 08:00 PT).
  * Branch `tp` in worktree ~/kv_cache_tp (lily untouched; lily has only the small fixes cherry-picked both ways).
  * Pod: 4x H200 root@213.181.111.140 -p 10759 (/root/kvc = tp checkout; bootstrap log /root/bootstrap.log).
  * Done: tp-build (wf_154ad3b1-6f9: GQA TP core / decode / maps+run / stage 2 + capture, reviewed + fixed),
    qwen35 merged into tp (632be775). Running: tp-families (wf_b3304437-916: GLM, Qwen3.5, hooks+layout, GPU validator,
    then review + fix). Next: tp-rounds (>= 10 breaker / perf / fix rounds over past workloads), then GLM morning
    readiness (glm.toml, layouts for 8x141 / 4x288 / 8x180, a smoke command) + docs + push tp by 14:30.
  * GLM-5.3 answers (1,048 missing) generating on OpenRouter from the pod (KVT_HOT=/root/kvt-glm, log
    /root/glm_answers.log, pipeline copy /root/glm_answers.toml with gpus = 8); a lead-side watcher pushes policy/glm5.3
    when done. Fixes on lily + tp: raw-file id escaping (be512014), 0-reasoning-token replies kept (72b03e1d).
  * 07:30 UTC: tp-families builders done (GLM, Qwen3.5, hooks, validator: docs/TP_VALIDATION.md; Mistral-128B decode
    2.8x / stage 2 2.2x at TP4, evals within CI); tp snapshot 337db3b8 pushed. Running: tp-families review+fix
    (wf_b3304437-916), rounds 1-6 (wf_dc884216-ead, args {start:0,n:6}) and rounds 7-12 (wf_7f13b41f-f88,
    {start:6,n:6}); script ~/.claude/jobs/9e8f97b3/tmp/tp_rounds.js. GLM answers DONE (1380 rows on /workspace).
    Pod disk: agents' scratch in /root/kvt-test/* (delete finished ones when < 100 GB free).
  * 09:05 UTC: tp-families DONE (GLM TP works: GLM-5.3 cut to 4 layers TP4 vs TP1 KL 5e-4, grads within 2%; 12 review
    findings fixed). tp 3ee63c8b + cf06e7d4 (tensor_parallel default "auto" on tp). FINAL-PHASE TODO (14:00-14:30):
    morning GLM instructions must include the FP8 kernel prefetch (transformers resolves kernels-community/
    finegrained-fp8 via the Hub in every rank -> HTTP 429 rate limit): fetch once online, then launch with
    HF_HUB_OFFLINE=1 KVT_FP8_KERNEL_DIR=$HF_HUB_CACHE/kernels--kernels-community--finegrained-fp8/snapshots/<sha>;
    both GLM checkpoints cached before launch (kvt weights); docs/TP.md still says "not tonight: GLM" -> update;
    GLM 8-GPU layout gap (expert-only Flash source) is in round 11 of batch B.
  * 10:40 UTC: rounds are TIME-BOXED now (script ~/.claude/jobs/9e8f97b3/tmp/tp_rounds_tb.js): batch A
    wf_10405a4f-e00 {start:1,n:5} (rounds 2-6), batch B wf_edc67c1d-2a1 {start:7,n:5,carry} (rounds 8-12). Round 1
    done (933f6e44); round 7's breaker done (its 3 findings: 2 already handled, the pool-OOM one carried into round 8).
    Old untimed runs wf_dc884216-ead / wf_7f13b41f-f88 stopped (their STALE lines are expected).
- 2026-10-22 03:05 UTC (newest first; details in docs/RUN_TRACKER.md):
  * Qwen ladder DONE (518/518, full n + deveval/math500 reasoning on); final_plots/ committed; pushed to /workspace; the user
    STOPPED the 4x H200 ladder pod (~02:50). podtest.sh now defaults to the 2x B300 (root@91.199.227.82 -p 45840).
  * Mistral (2x B300): knee sweep fixed (f0d2aa43, float32 Cholesky failure -> float64), nu 16 (rule; user: one nu only),
    fit done (best KL .1229 @ 115); screen6 evals running after two multi-GPU fixes: sampler device (681c5b93) and Triton
    paged-decode device (2ff86cee). Next: map generation evals -> plot -> final_plots/ministral-3b_mistral-128b.png.
  * lily also has: stage-2 plan over every GPU of a split pair (a563a6a5), per-model sampling port (16999e77, Qwen35 session).
  * Follow-ups: step logs not flushed during a long fit (empty log for 40 min); restart of a runner killed adopted batch
    natives once (SIGTERM; use kill -9); 2-GPU pipelined stage 2 runs the GPUs in turn (~22% each; pipelining = ~2x).
- Done: refactor-to-SPEC (CORE + 10 modules), migrate, phase-3 integration (commit 8fc26e77), round-0 perf table in docs/SPEEDUPS.md.
- Round 1 DONE (commit ed01c278; table in docs/SPEEDUPS.md).
- Round 2 DONE 10:00 UTC (commit 5d9973e1; table in docs/SPEEDUPS.md; suite 1239 passed 0 failed).
- Step 5 (10:05 UTC): ROUND 3 (adversarial): script scratchpads/cleanup/speedup_round_adv.js, args scratchpads/cleanup/round3_args.json
  (pre = launch blockers + round-2 ifc + GLM MLA fill check + memory-derived constants; must.iteration = nu sweep), run `wf_0fb80422-be6`.
  Workflows run 2 agents at a time; a round takes ~3-4 h, so round 3 ends after 14:00 UTC. Plan: ~13:30 UTC push the last
  GREEN commit (8fe45f21 = round 2 + round-3 pre-fixes) to lily [DONE 13:18 UTC: pushed d941ac93..5666c13b]; when round 3 finishes green, commit + push it; the final
  clean/unify round runs after that (morning report says what is done and what is still running).
- 15:40 UTC: user is up ('continue working, work a bit faster'). The workflow cap is min(16, CPUs-2) = 2 agents on this
  4-vCPU VM, so run TWO workflows at once: round 4 scouts+audit started read-only (script speedup_round_adv2.js, run
  wf_226c6ad8-f0e, args {round:4, stopAfterAudit:true, focus:...} in round4_args.json). When round 3 is committed, RESUME round
  4 with the same scriptPath + resumeFromRunId and the same args minus stopAfterAudit (scouts/audit replay from cache).
  Pod restarted ~14:44 UTC (same port; /dev/shm wiped; shm weights re-fetched by /root/refetch.sh).
- 23:25 UTC LAYOUT work COMMITTED + PUSHED: lily f1c2e86b (suite on the 4x H200, 1 GPU: 1365 passed, 5 pod-specific CPU-bitwise
  failures that also fail on 405c983c there). Earlier note: memory-derived
  layouts (kvt/models/placement.py pair_layout, ModelSpec.weight_gb, pipelines gpus = "auto", `kvt run --plan --gpus 2x288`),
  per-process fast-path checks with logged fallbacks (kvt/models/kernels.py), scratchpads/cleanup/b300_smoke.sh. B300: Triton
  fails on cc 10.3 with the cu128 ptxas -> slow fallbacks (no Triton paged decode / CUDA graphs / Inductor fusion). Workaround on
  the B300 for Mistral stage 2 + evals: export TRITON_PTXAS_PATH=/root/ptxas-test/x/nvidia/cuda_nvcc/bin/ptxas (12.9). Proper
  fix (final clean round): ifc_LAYOUT.md = nvidia-cuda-nvcc-cu12==12.9.86 in pyproject + env.sh export + env artifact rebuild.
  The knee sweep itself runs with the eager-fusion fallback (stage 1 is prefill-bound; acceptable).
- 22:47 UTC Mistral KNEE SWEEP on the B300: /root/knee2.sh (log /root/knee.log) waits for the restore + the LAYOUT agent's
  Blackwell smoke (smoke.py) to finish, then runs the sweep. (knee.sh was killed by my own self-matching pkill.)
- 22:45 UTC user: on Blackwell, once the code is ready and fast, LAUNCH Mistral without asking: knee sweep -> nu (user pick, else
  after ~30 min the smallest nu within 1% of the best held-out loss, logged) -> stage 2 -> screen6 x n=100 ONLY (pass = "screen";
  do not queue n > 100) -> final_plots/ministral-3b_mistral-128b.png. Keep docs/RUN_TRACKER.md (logic + decisions + progress
  + results per run) up to date.
- 22:40 UTC B300 POD: root@91.199.227.82 -p 45840 (2x B300 SXM6 275 GB, cc 10.3, same /workspace, shm 234 GB). lily 405c983c at
  /root/kvc, venv OK (torch 2.9.1+cu128 runs on 10.3). cuDNN SDPA FAILS on 10.3 (no valid plans) -> sdpa_first() must probe +
  fall back (LAYOUT agent). Weights downloading: /root/weights.sh (log /root/weights.log): qwen3-0.6b/1.7b, ministral-3b,
  mistral-128b (fp8_dequant, shm).
- 22:30 UTC user: MISTRAL on 2x B300 (user will provide the pod; same /workspace volume needed). Stage-1 knee sweep first with
  nu = 4, 8, 12, 16 (Ministral-3B has 26 layers; receiver 88), then stage 2 at the user's nu, then screen6 x 100 think off.
  LAYOUT agent: memory-derived GPU layout (no H200 counts in pair configs), capability fallbacks, scratchpads/cleanup/b300_smoke.sh
  (run it first on the B300 pod). One session manages ladder + Mistral (no branch).
- 22:20 UTC ROUND 4 DONE + COMMITTED + PUSHED with the PAIRS / PLOT / arm-fix work: lily 405c983c (suite 1437 passed, 0 failed).
  The 1x H200 dev pod (213.181.111.152:13947) is NO LONGER NEEDED (told the user); podtest.sh now points at the 4x H200 ladder pod
  (212.247.220.135:13576; /root/kvc there is the old 58146401 checkout + local edits: podtest uses its own synced dirs, but it
  needs /root/kvc/.venv -> on that pod the venv is $KVT_HOT/_hot/venv: fix the venv link in podtest before using it there).
  Next: ladder think pass finishes -> rekey_results.py --apply -> final_plots/ -> Mistral (user picks nu) -> final clean round.
- 21:55 UTC round-4 SKEPTIC done (workflow journal has breaker + skeptic results; measure:r4 started 21:52). Follow-ups for the
  final clean round if the measurer does not cover them: (a) slot cache: cache an entry only when bytes / measured read bandwidth <
  measured prefill time (per model+stride), evict stride-1 select entries before train entries, write select entries only when a
  reuse is planned (canonical fit = ~380 GB > disk budget; hits slower than prefill on single-NVMe nodes); (b) ONE room_bytes in
  kvt/models/placement.py (delete capture.available_bytes, CAPTURE_SHARE; gen must not import kvt.train.batching); (c) paged
  _pool caps pages at the rows' need + lookahead, not n x context_max; (d) profile the +17 s first call per process.
  Measured real: stage-2 10.67->8.59 s/step, held-out 9.1->7.3 s; long fills 128k 1.50x; gen wide 1.30x; nu sweep 46->36 s.
- 21:50 UTC two round-4 breakers ran (my SendMessage duplicated one): tests attack_r4_* (workflow breaker) + attack_r4b_* (resumed
  one), both kept. STILL OPEN for the measurer / commit gate: slot cache chunked read FileNotFoundError on eviction
  (attack_r4b_stage1_test.py::test_entry_evicted_between_pieces_is_a_miss strict xfail -> fix + remove marker). Re-check
  test_plot.py::test_pair_plot_full + test_config_keys.py::test_result_key_stability on the final combined suite.
- 21:45 UTC PAIRS follow-ups DONE (uncommitted; full suite green on the dev pod): pipeline-level evals/think + `pass = screen|full`
  (screen_suite/full/stop_after_screen deleted); evals = dataset x think, eval id '<dataset>@<off|on|traces>'; input/output tags on
  every dataset; qonly only on input=long; plot redraws when its inputs change. ONE-TIME RE-KEY after the ladder pod finishes:
  `python scratchpads/cleanup/migrate_data/rekey_results.py --apply` (dry run 2026-10-21: 100 stems, 370 renames, 0 refused; archives
  originals under _archive/rekey-eval-ids/), then `kvt run <pipeline> --replan`. Old qonly rows on zebralogic/math500 are re-keyed
  but no longer planned. Then commit round 4 + PAIRS + PLOT together after round 4 is measured.
- 21:25 UTC round-4 BREAKER report came to the lead (my SendMessage 'resumed' it out of the workflow). BROKEN: (1) slot cache
  chunked read FileNotFoundError on eviction between pieces (fix: one fd per lookup, header size check); (2) stage-2 auto teacher
  memo = min(need, room) can take the whole room -> forward OOM (fix: resolve_speed caps the memo; controls path too). Pre-existing:
  paged pool of exactly the longest row + shared prefix. Tests: tests/perf_eq/attack_r4_*. If the workflow's breaker/skeptic
  never resolve, STOP the workflow and run a measure agent by hand with these reports. LESSON: never SendMessage workflow agents.
- 20:40 UTC user: TELL THE USER as soon as the 1x H200 dev pod (213.181.111.152:13947) is no longer needed (round 4 measured +
  committed, final clean round + suite done); the 4x H200 ladder pod stays.
- 20:35 UTC user: NEW CODE FIRST, keys may change. PAIRS agent drops key-equality; designs evals = dataset x think,
  pipeline-level evals + pass, recipes; writes a one-time standalone re-keyer scratchpads/cleanup/migrate_data/rekey_results.py
  (dry-run + report + test) that renames existing /workspace/kvt artifacts to the new keys. RUN IT after the ladder pod finishes
  (ladder screen + full + think results), then re-render final_plots/ with the new plot code.
- 20:30 UTC PLOT agent: shading = output length (explicit per-eval output = short/long; reasoning on => long), 'reasoning
  on/off' text per eval, sections by context length, no empty pending groups, commit in footer, re-render command from durable.
  Final plots = re-rendered with that code after the ladder + think passes finish: final_plots/<source>_<target>.png per pair
  + final_plots/qwen3-1.7b_ladder.png (combined: every native + generic map of the 4 pairs). PLOT agent generalising: one plot
  kind over a list of pairs (pair plot = 1 pair, ladder = N pairs).
- 20:25 UTC QUEUED on the ladder pod (user): deveval_think + math500_think (reasoning on) at full n after the current full pass:
  /root/queue_think.sh (pid 79392) waits for runner 78312 to exit, runs /root/queue_think.py (adds the 2 evals to the 4 Qwen
  pair selections + the ladder jobs, local pod edits) and starts `kvt run --replan`; log /root/queue_think.log. Dry-run plan OK.
- 20:15 UTC LADDER FULL PASS of the same 6 evals (user: full n, no more evals yet) RUNNING on the 4x H200: pod config edited
  locally (full = true, jobs.evals = 6 ids; dirty tree with the steps.py hotfix), runner pid 78312, +279 steps, 0 paid.
  When done: copy the 4 pair plots to a new top-level final_plots/<source>_<target>.png (e.g. qwen3-1.7b_qwen3-8b.png).
  User flow (to support cleanly): 1) few evals n=100, 2) same evals full n, 3) more evals n=100, 4) those full n -> PAIRS
  agent: pipeline-level `evals` + `pass = screen|full` replacing screen_suite/full, keys identical.
- 20:05 UTC LADDER SCREEN PASS DONE (137/137; pushed by the runner). Plots copied to ~/ladder_screen/ (qwen-ladder-screen.png/.json
  + 4 pair plots). The 4x H200 pod is now IDLE (costs money): next = user's call (full core13 pass via full = true + --replan +
  OpenRouter key for QMSum, or stop the pod). Plot nit: footer 'commit unknown'; non-screen evals render as empty pending groups.
- 20:00 UTC ROOT CAUSE of (a): EvalBody.arm() cached a MISS (`self._resolve() or False`): the runner's done() at start-up ran
  before the map was fitted, so mapped eval nodes stayed 'no arm' -> done() False forever in that runner. Fix: never cache a
  miss (kvt/pipeline/steps.py; applied in the lily tree, uncommitted, and HOT-PATCHED in the ladder pod's /root/kvc checkout
  (dirty tree: stash/reset before the next git pull there); runner restarted with --takeover, pid 78104). Needs a regression
  test (runner process: done() before fit -> fit -> eval -> done() True) in the round-4/final commit.
- 19:45 UTC LADDER INCIDENT + 2 runner bugs to fix (next fix round / final clean): (a) batched one-process-per-arm evals
  (round-2 I4): all 6 qwen3-4b map:sup1k screen evals + 3 scores were marked failed 'exited 0 but outputs incomplete
  (done() is false)' x4 attempts, though their result files were complete (fresh plan: done() True). Signs of a race: a score
  started before its eval process exited; one retry ran 2 processes for the same arm (GPUs 2 and 3). (b) runner start-up
  restore overwrote a RUNNING step's hot resume state (fit-32B stage2/A state.json, tensors) with the older durable copy
  (kept under _hot/restore_displaced). Fixed for the ladder by kill -9 old runner + `kvt run --takeover` (new runner pid
  72121 adopted fit-32B, re-verified the 9 steps as done).
- 19:05 UTC PAIRS refactor DONE (uncommitted; commit together with round 4 after its attack + measure + green suite): pairs =
  source/receiver/layout/backends/map_override/speed only; recipes in configs/recipes.toml; jobs own evals/arms/natives/n/n_all;
  legacy entries/backends/endpoint gone; step keys identical to 58146401 for ladder/mistral/qwen8b-task (GLM: +40 Z.AI native
  steps). kvt/migrate now broken (9 tests skipped) -> delete it in the final clean round with plot LEGACY labels,
  BackendId 'legacy', legacy_set, OpenRouterEndpoint.legacy, paths.legacy_map_*, SPEC section 10.
- 18:55 UTC data conversion DONE (scratchpads/cleanup/migrate_data/, commit 5e313175): answers pushed (mistral-128b 1380/1380,
  ernie-21b 1380/1380, glm5.3 332/1380 z-ai rows; 1048 sail rows to regenerate ~3.2M prompt tokens); 8 task-trace files pushed
  (bcb/deveval/math500/qmsum, 5 rows missing). 3,546 old-sampler thinking traces ACCEPTED (user) + pushed;
  all 20 trace files on durable, 13 trace rows left to generate.
- 18:40 UTC a BRANCH session (CodeOpt [023182], user-assigned) works ONLY on the Qwen3.5 DeltaNet mapper: branch qwen35-mapper,
  worktree ~/kv_cache_qwen35 (shares .git). It does not touch ~/kv_cache, lily, the two pods or /workspace/kvt. Do not delete that
  worktree or branch.
- 18:35 UTC user: CLEAN fresh start. Data conversion = one-time STANDALONE script (scratchpads/cleanup/migrate_data/, ANSWERS
  agent), nothing in kvt imports it. Legacy dropped from code: PAIRS agent removes legacy map entries / legacy backends /
  legacy endpoint + schema support; the FINAL CLEAN ROUND deletes kvt/migrate/ and the plot LEGACY labels (+ their tests)
  after the conversion has run. Old results stay on /workspace/lambda_OT untouched.
- 18:30 UTC user: migrate ALL reusable DATA (every answer set + thinking traces), never maps / stats / fits / eval results.
- 18:25 UTC ANSWERS agent: migrate Mistral-128B + GLM-5.3 answer sets as prompt_order (keyed like fresh), reuse only rows
  whose prompt_sha + backend identity match (GLM: z-ai fp8 rows only), place at the planned keys + push; pipelines generate the rest.
- 18:20 UTC ladder: the migrated answer sets were NOT hits: their key differs only by index_rule (migrated
  'legacy_fit_order(n_train=1280,n_heldout=100)' vs new 'prompt_order'; rows keyed by rid, seed_index differs). Fresh
  generation was fast (4B ~6 min, 32B ~30 min), so it was left running. Fix for future reuse (Mistral/GLM): migrate answers
  as prompt_order (re-assign seed_index from the prompt_order index map) so they key like fresh sets.
- 18:15 UTC LADDER LAUNCHED (screen pass) on 4x H200 root@212.247.220.135 -p 13576, commit 58146401, runner pid 7123,
  log /root/kvt/_hot/runner.log, status `kvt status configs/pipelines/ladder-qwen1.7b.toml` (watchdog shows it). The 4 legacy
  cap-1024 Qwen answer sets were migrated (only those, manifest /root/qwen_answers.toml on the dev pod) + pushed: policy/<model>/.
  PAIRS agent: refactor pair configs to model-dependent-only (evals/maps/controls/arms -> pipeline), keys must stay identical.
- 18:00 UTC round 3 + ladder prep + pools COMMITTED + PUSHED (7107eafa; suite 1350 passed 0 failed). generic-mix-v1 pool pin
  + data pins on /workspace/kvt/data (ladder unblocked). Round 4 (scoped items 1-3) RESUMED: run wf_226c6ad8-f0e, args
  round4_args.json (only=true). POOL agent still building the Mistral / GLM tokenizer pools.
- 17:35 UTC ROUND 3 DONE (13 agents; measurer report in docs/SPEEDUPS.md, perf_r3*.json). NOT committed yet: its files are
  interleaved with the LADDER agent's (schema.py, dag.py, globals, suites, Qwen pairs, RUN.md) and POOL agent's (kvt/data/pool.py,
  _generic-docs, pairs) in-progress edits. Both asked to reach a consistent state (~30 min); then ONE full suite on the pod,
  commit (round 3 + ladder prep + pools), push lily, then RESUME round 4 (wf_226c6ad8-f0e, round4_args.json).
  User (17:45): round 4 = ONLY items 1-3 (args.only=true + per-area must): (1) captured-slot cache across pairs, (2) memory-derived
  constants (AUTO_MAX_SLOTS, DEVICE_RESERVE, ACT_SLOTS, nu-sweep memory), (3) long context > 32k. Then the final clean round + docs.
- 17:25 UTC user: start the Qwen ladder SCREEN pass right after round 3 (user will hand over an 8x H200 pod). Launch sequence:
  (1) round 3 measured -> commit + push lily; (2) LADDER agent done (screen setting, core13/screen6, data pins on /workspace,
  dry start) -> commit + push; (3) `bash scratchpads/cleanup/launch_ladder.sh <IP> <PORT> --plan-only`, check plan, then without
  --plan-only; (4) extend the watchdog to the ladder pod (kvt status). Round 4 may continue on lily meanwhile (the pod runs a
  fixed commit); the dev H200 stays for round 4.
- 17:20 UTC user decisions (ladder): answers cap 1024 for ALL receivers (drop the 8B 4096 override); natives local
  (OpenRouter has only Qwen3-14B/32B, fp8/int4, mostly no logprobs -> not usable); drop long-QA thinking-on + deveval/bcb_think,
  thinking on only for zebralogic; suite core13 for the full pass; FIRST PASS = screen6 (arc, quality_off, longbench2_off,
  deveval, math500, zebralogic) x first 100 items, as a SETTING (pipeline screen_suite / screen_n / full, defaults in globals). Passed to the LADDER agent (it owns these config edits).
- 17:10 UTC user: Qwen nu = 8 (knee already checked by the user; keep sup1k nu 8). Next real run = the Qwen LADDER the canonical
  way (1.7B -> 4B/8B/14B/32B, fresh with the new code). LADDER-READY agent: makes /workspace/kvt complete for a fresh pod (data
  pins), dry-starts the ladder on the dev pod, fixes RUN.md. Open user decisions: natives fresh vs migrated, 8B answers cap,
  code version to launch, keys (OpenRouter, HF), pod (8x H200 / 8x B200).
- 16:55 UTC user rule: stage-1 docs = 32768 tokens in the PAIR'S OWN tokenizer (each tokenizer its own set; no 31500/31488).
  POOL agent running: ports the old generic_data builder into kvt/data, rebuilds generic-mix per tokenizer (Qwen rebuild
  must equal v1), pins the pools, removes stage1_context_len overrides. User flow: stage-1-only nu sweep per pair ->
  pick nu at the knee -> launch stage 2 + evals for the winner (docs/CANONICAL_RUNS.md).
- 16:40 UTC round 4 scouts + audit DONE (run wf_226c6ad8-f0e). RESUME it (same scriptPath speedup_round_adv2.js, resumeFromRunId
  wf_226c6ad8-f0e, args = round4_args.json) right after round 3 is committed. Round-4 auditor: REMAINING_WINS yes -> round 5 seed:
  EXACT speculative decoding (fixed per-position uniforms, padded.py:307-310; ~2x on weight-bound decode tails / small widths).
- 16:30 UTC vLLM probe (scratchpads/cleanup/vllm_probe.md): REJECTED (mapped-KV injection HARD: 5-8 days GQA, 8-15 GLM; torch/tf pins clash; kvt decode level with vLLM, kvt 1.3-1.6x faster on many-questions-per-doc). Its leads (paged prefill, paged MLA decode, perf-stage generate discrepancy) are must.gen-eval in round4_args.json; RESUME round 4 with those args (stopAfterAudit removed). User: forget vLLM if injection is not easy; natives can use OpenRouter.
- 14:00 UTC (07:00 PT) = the user's stop time: let round 3 finish (attack + measure), commit + push it when green, then
  HOLD: do not start round 4 / the final clean round without the user's go (the user is launching pipelines today).
- Round-3 auditor (11:15 UTC): REMAINING_WINS: yes -> ROUND 4 after round 3 (adversarial script), seeded with: cascade
  shared-prefix attention for long-context think decode (~3x), stage-2 train example to its roofline (~110 -> 80 ms, 1.4x),
  plus whatever round 3's auditor/skeptic left open (AUTO_MAX_SLOTS / ACT_SLOTS still H200-tuned constants).
- (old) Step 4 (since 17:10): SPEEDUP ROUND 2
  - script: `/home/xiaoqingsun004/kv_cache/scratchpads/cleanup/speedup_round.js`
  - args: `{"round": 2}`
  - run: `wf_f7be6002-d58` (DEAD, machine outage; produced nothing) -> restarted 06:50 UTC as `wf_84a8fb7b-d04`
- User (16:15 / 16:50): 3 HIGH-QUALITY speedup rounds minimum (round 1 running, then 2 and 3, each with 4 profiling scouts incl. the end-to-end ITERATION loop); keep adding rounds while scouts still find >=1.3x wins on any stage; the user must be able to iterate train-map + eval FAST. Then ONE final clean round, docs, push lily.
- Next steps:
  - phase 3: `/home/xiaoqingsun004/kv_cache/scratchpads/cleanup/phase3.js` (args: {c4: <critic4 text>})
  - speedup rounds: `/home/xiaoqingsun004/kv_cache/scratchpads/cleanup/speedup_round.js` (args: {round: N, timings: <latest kvt perf json>})
- Baseline: docs/perf_baseline_old.md (old code on H200; done 02:35)
- Pods:
  - H200 dev pod: `ssh -p 13947 -i ~/.ssh/id_ed25519 root@213.181.111.152` (code `/root/kvc`, agent test helper `scratchpads/cleanup/podtest.sh`)
  - the 4090 pod: stopped

## Update 14:10
- Refactor workflow wf_d401e75c-e68 was stopped on purpose; it is superseded.
- `kvt-finish-and-integrate` (run wf_8ee29da3-d67, script `.../workflows/scripts/kvt-finish-and-integrate-wf_8ee29da3-d67.js`) is running:
  - MIGRATE-2: done.
  - INTEGRATE: running.
  - GUARDS and C4 come after.
- Speedup round 1: run wf_21d47b1a-09d, script `scratchpads/cleanup/speedup_round.js`, started 14:10 alongside INTEGRATE. Its files are disjoint (stats/methods/train/maps/engine/gen/evals).
- Round log: docs/SPEEDUPS.md. Round 2 starts when round 1 is done and kvt perf exists; measure with `kvt perf` on the H200.

## Reporting (user)
After EACH speedup round, report to the user: per change BEFORE (what the code did) / AFTER (what it does now) / measured speedup, plus the round's results table from docs/SPEEDUPS.md.
