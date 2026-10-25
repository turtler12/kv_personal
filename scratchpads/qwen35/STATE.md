# Qwen3.5 mapper branch: STATE (read after any restart)

## GOAL (user /goal, 2026-10-21 ~20:35 UTC, ~10 h)
Iterate until a WORKING Qwen3.5 0.8B -> 4B mapper exists: map kvab (+ attention K/V) so the small model prefills and the
big model only does question + decode. Final measure: the reduced eval suite (screen6, n=100) on the final TRAINED mapper,
compared with the Qwen3 ladder (other session). Do an end-to-end first pass (baseline) first, then iterate; monitor
training. At most ONE 1.7B->4B (Qwen3) reference run if needed. Report numbers; the user drives decisions.
Branch qwen35-mapper, worktree ~/kv_cache_qwen35; never edit ~/kv_cache, never write /workspace/kvt, never touch the
other session's pods (dev H200 213.181.111.152:13947, ladder 212.247.220.135:13576).

## Success definition (from CodeOpt, 2026-10-21; user: ONLY screen6 at n=100, never the full-n pass)
screen6 n=100: arc (choice, option_nll letters), quality_off + longbench2_off (long-doc QA letters, think off, A prefills
the doc), deveval (pass@1, think off), math500 (math_verify, think off), zebralogic (letters, think ON). Arms
native:source, map:sup1k, native:receiver (qonly:receiver = floor, long-ctx only). Summary: mean per arm, 95% doc-cluster
bootstrap CIs (10k, seed 0), paired on common items; "map vs source vs receiver".
Ladder reference (Qwen3, sup1k nu 8, src/map/rcv, n=100): 1.7B->4B ARC .34/.40/.52, Zebra .65/.55/.84, QuALITY .56/.58/.72,
LB2 .26/.34/.40, DevEval .29/.29/.33, MATH .65/.79/.82; 1.7B->8B ARC .34/.45/.59, Zebra .65/.60/.84, QuALITY .56/.64/.76,
LB2 .26/.52/.44, DevEval .29/.27/.36, MATH .65/.78/.86. Stage 1 pooled NRMSE .29-.48 (8B: k .196, v .603);
stage 2 best held-out KL .10-.13 at step 150-180. Read-only paths: ~/ladder_screen/, /workspace/kvt/{maps,results,runs}.
Known lily bug to apply here before pipeline runs: kvt/pipeline/steps.py EvalBody.arm() caches a miss
(`self._resolve() or False`) -> use `self._resolve()`.

## Findings so far
* Phase 1 (1c4e3a0d): Qwen35Adapter exact (V/conv/S bitwise, K bf16, 16/16 greedy tokens), type-matched block bands.
* Stage-1 sweep #1 (fc5f0c91, results/nu_sweep.md): A's q/k/v_pre as features = rank-deficient (<=1024/layer); Cholesky
  failed (72 LU fallbacks), held-out NRMSE k_pre/v_pre/q_pre 3-155, NLL 10-12 nats. a/b .25-.35, attn k/v .38-.54 fine.
  Held-out pass 59.5 -> 31.4 s/doc (maps copied once per doc). Fused vs torch conv gave very different NLLs on the broken
  maps (chaotic); recheck once maps are sane.

* Stage-1 FIX (21:35 UTC): DeltaNet features = A's normalized layer input h (slot scheme hfeat-v2), targets B's kvab; nu=2
  blocks: all-mapped held-out boundary NLL 1.954 (was 10-12), 0 solve fallbacks, held-out/train NRMSE pooled .339/.327, a .249,
  b .205, q_pre .321, k_pre .294, v_pre .360, attn k .506, attn v .408. Map run key 39aa08c0bb4c5ba7 (digest 7f857fad936a194c)
  under KVT_HOT=/root/kvt-q35/q35s1fix on the H100 pod; pair override [maps.sup1k] stage1.nu=2, stage2=none.
* Stage 2 READY (92ca2f73): tilelang 0.1.12 (installed in /root/kvc/.venv) for fla's backward on Hopper; ~0.3-0.4 s/example.

* Decode state DONE (b74cac10). First evals (n=100, STAGE-1 map nu=2, no stage 2), src 0.8B / map / rcv 4B:
  quality_off .43 / .53 / .79; deveval .13 / .19 / .39 (map vs src n.s. +.10 / +.06; map vs rcv -.26 / -.20 sig.).

* screen6 BASELINE, stage-1 map nu=2 (no stage 2), n=100, src/map/rcv: arc .39/.30/.48, quality_off .43/.53/.79,
  longbench2_off .32/.24/.42, deveval .13/.19/.39, math500 .43/.31/.92, zebralogic .00/.00/.51 (0.8B loops in thinking; map
  arm's 4B loops too). qonly: quality .38, lb2 .29. Eval tool: scratchpads/qwen35/decode/run_screen.py --map-key <run_key>.
* stage 2 nu=2 (run key 90de29a523535326): held-out KL .564 -> .162 at step 100 (19 s/step), still improving slowly.

* User (23:15 UTC): nu=6 is never deployable (map cost ~ B's own prefill at nu=6) -> stage-2 nu=6 variant STOPPED (it was
  ahead: KL .156 @ step 55 vs nu=2 .184); deployable band = nu 2 (maybe 3). nu=6 stays only as the stage-1 sweep ceiling.

* STAGE-2 map nu=2 (90de29a523535326, best held-out KL .1450 @320) screen6 n=100, src / stage-1 / STAGE-2 / rcv:
  arc .39/.30/.41/.48, quality .43/.53/.55/.79 (s2-src +.12 sig), lb2 .32/.24/.33/.42, deveval .13/.19/.30/.39
  (s2-src +.17 sig, gap 65%); math500 + zebralogic pending. Zebra 0.8B 0.00 = real model limit (diagnosed).
* USER RULE (23:40 UTC): generation always uses each model's RECOMMENDED sampling. kvt global [sampling] = Qwen3 card values
  (ladder fine); Qwen3.5 card differs (thinking T1.0/p.95/k20/presence 1.5). Q35-SAMPLING agent: per-model sampling on
  ModelSpec + presence_penalty in the sampler (existing keys unchanged). THEN: regenerate the 4B answer set, retrain stage 2,
  re-run screen6 (choice evals unaffected).
* 23:50 UTC user: old-sampling artifacts STOPPED + DELETED on the pod: answers c8bdbd7f3bdf070b, stage-2 map 90de29a523535326
  (both copies), stage-2 resume units (nu2 / nu6 / r64) + nu6 stage-1 unit, teacher memo, DECODE results deveval / math500 /
  zebralogic (all arms). Kept: stage-1 maps 39aa08c0bb4c5ba7, stage-1 resume 39b4866232944835, moments, choice results
  (arc / quality_off / longbench2_off). Pair config: sup1k_s2_nu6 / sup1k_s2_r64 entries removed. Old numbers stay in git
  history (commit messages + this file) for reference only.

* 00:15 UTC 10-22: per-model sampling DONE (b8a7584a; Qwen3.5 card profiles, presence_penalty + min_p in the
  sampler; every non-Qwen3.5 key unchanged, pinned test). Sent to QwenMistral for lily. Rank 64 DROPPED (user + history:
  reports/1006 r16 ~ r64 n.s.; reports/1009 alpha-scaled r64 ties r16 -> unscaled r64's faster drop = step size).
* 00:20 UTC RERUN (recommended sampling): GPU 0 `S2RUN/s2chain_rec.log` = 4B answers (key a30c65f3c293ee0b) ->
  stage 2 nu=2 rank 16 (run key 2cee080e56b9482b); GPU 1 `DECODE/gen3_rec.log` = deveval / math500 / zebralogic for
  native:source, map:sup1k (stage-1 39aa08c0bb4c5ba7), native:receiver. Then screen6_map.sh 2cee080e56b9482b.
  Old answer set (Qwen3 sampling) had 821/1340 answers hit the 1024 cap ("length").

* 02:15 UTC STAGE-2 nu=2 (2cee080e56b9482b, best held-out KL .14695 @195, early stop 215) screen6 n=100, recommended
  sampling: results/screen6_s2_recsampling.md. src/s1/s2/rcv: arc .39/.30/.37/.48, quality .43/.53/.57/.79 (s2-src +.14*),
  lb2 .32/.24/.31/.42 (n=97: 3 map rows unvalued), deveval .05/.16/.25/.33 (s2-src +.20*, gap .71), math500
  .29/.28/.84/.94 (s2-src +.55*, gap .85), zebralogic .00/.05/.22/.56 (s2-src +.22*). s2 beats src clearly on 4/6, ties
  arc + lb2. Critic round 1: truncated answers ARE trained (supervise="both"); stage 2 adapts all 7 slots. Next (one knob
  each vs sup1k_s2): sup1k_s2_nu3 (run f70a54dc9b47a00f, GPU 1, log S2RUN/s2fit_nu3.log), sup1k_s2_lr1e3 (run
  5293914b42207f58, GPU 0, log S2RUN/s2fit_lr1e3.log); then maybe adapter mlp.

## Qwen3.5 2B LADDER (4x H100 103.207.149.148:13093, from 2026-10-22 04:00 UTC; pipeline configs/pipelines/qwen3.5-2b-ladder.toml)
Same recipe every pair: sup1k_s2 (stage 1 nu = 2 blocks, h features; rank-16 KL adapter on the receiver's own
card-sampled answers, early stop). KVT_HOT=/root/kvt-q35/LADDER, KVT_DURABLE=/workspace/kvt-q35-ladder.
* Ops fixes: disk 500 GB full twice (stats 66+66+148 GB + slot cache + push snapshot) -> resume on /dev/shm, durable on
  /workspace, hot 4B/9B stats deleted (durable copies kept); 27B moments_checkpoint_docs 1000; cgroup RAM 1 TB.
  Code: b125eec5 (held-out pass held a doc's GPU slots -> OOM; also on lily d4b4fcf0), 71cf604c prefill_chunk 8192,
  396c1fbb speed.receiver_first_share (27B: 0.12; layout ignores the 24.5 GB map on GPU 0).
* 2B->4B map 920b596ab812b98e (best held-out KL .1073 @310); 2B->9B 0b7e44346b22e42b (.1199 @290); both fitted by hand
  (`kvt step`) after the runner exhausted OOM attempts. Plots in final_plots/ (+ ~/kv_cache/final_plots/), JSON in
  results/plots/.
* screen6 n=100 src(2B) / map / rcv: 2B->4B arc .41/.42/.48, math .80/.91/.94 (map-src +.11*), zebra .34/.44/.54 (+.10*),
  quality .57/.65/.79, lb2 .35/.33/.42, deveval .11/.22/.34 (+.11*).
  2B->9B arc .41/.47/.56 (+.06*), math .80/.94/.96 (+.14*, gap .88), zebra .34/.47/.68 (+.13*), quality .57/.68/.83
  (+.11*), lb2 .35/.44/.48 (+.09 n.s.), deveval .11/.32/.35 (+.21*, gap .88).
* 15:15 UTC: 2B->27B STAGE 2 BLOCKED on 80 GB H100s. Stage 1 done (map 3be99c74 in the resume unit, best step-0 KL .546).
  Stage 2 keeps the trainable map (24.5 GB fp32) + its held-out fold + the batch's mapped fp32 prefix slots (~60 GB) on
  the receiver's FIRST-LAYER device, so whichever GPU holds the first 27B layers OOMs (tried 2 GPUs share .67/.12/.02,
  3 GPUs share .5/.02 via a weight_gb=120 copy /root/kvc-q35/F27). Needs H200s or a multi-device TrainableMap.
  27B natives all done (record_inputs fix 8cea390e); ladder plot final_plots/qwen3.5-2b-ladder.png with 27B map "not fitted".
  Ops: manual `kvt step` / `kvt plot` re-push the 158 GB 27B stats (push_snapshot) -> delete snapshots of dead pids.
* 27B rung, how to resume (TP, 2026-10-22): lily's tensor parallelism shards the TrainableMap (local output-head
  columns; A/U whole + GradSync), the mapped prefix slots and the held-out fold (kvt/dist/shard_deltanet.slot_plan covers
  q_pre/k_pre/v_pre/a/b). "auto" will not pick TP (the planner ignores the map): set [speed] tensor_parallel = 2 (or 4;
  27B heads cap TP at 4) in configs/pairs/qwen3.5-2b__qwen3.5-27b.toml, check `kvt run ... --plan --gpus 4x80`, smoke
  stage 2 under torchrun first (kvt perf --stage stage2 --n 8 --steps 4). Stage-1 map 3be99c74 is in the durable resume
  unit. User decision 15:20 UTC: stop the ladder at 4B / 9B for now.

## Running (agents, all in the worktree)
* Q35-DECODE: hybrid DecodeState (kvt/models/qwen3_5_decode.py) for answers + evals.
* Q35-TRAIN DONE (stage 2 works: tilelang 0.1.12 for fla backward on Hopper, ~7-8 s/step est., installed in /root/kvc/.venv); was: trainer
  integration (packing etc. disabled for hybrid).
* Q35-S2RUN: 4B answer set (decode state) -> stage-2 map sup1k_s2 (monitored, reports every ~15 min) on GPU 0.
* Q35-S1FIX (finishing ref rows: native 4B / 0.8B / oracle / zero-S NLL): DeltaNet features = A's normalized layer input h (source slot `h`, mapped=False), targets B's kvab; in-sample vs
  held-out NRMSE; re-run the nu sweep + native / zero-S NLL scale on the new pod.

## Pods
* 2x H100 80GB root@216.243.220.202 -p 11157 (from 21:10 UTC): scratchpads/qwen35/podrun.sh. The old 1x H200 (31.24.80.26:11676) is retired.

## Next
4x H200 pod from the user -> update scratchpads/qwen35/podrun.sh POD/PORT + run scratchpads/qwen35/pod_setup.sh there.
Then end-to-end baseline: stage 1 (fixed) -> answers (4B) -> stage 2 (monitored) -> screen6 n=100 (all arms).

## Merge with lily (branch qwen35-lily-merge, 2026-10-22; scratchpads/qwen35/merge/)
* lily 2ff86cee merged in: weight_gb (Qwen3.5 0.8B 1.50 / 4B 8.41, meta build), dataset x think eval ids, lily's
  per-model sampling (same card profiles), recipes + pipelines + [[plots]]. The pair file holds no maps any more: the
  branch's maps are recipes in configs/recipes.toml (sup1k -> sup1k_s1_nu2, sup1k_s2, sup1k_s2_nu3, sup1k_s2_lr1e3;
  same run keys 39aa08c0bb4c5ba7 / 2cee080e56b9482b / f70a54dc9b47a00f / 5293914b42207f58 under the merged code);
  the pipeline is configs/pipelines/qwen3.5.toml (screen6 n=100, sup1k_s2, pair plot).
* Results: rekey_results.py COPIED the DECODE screen6 rows (17 result files + scores) to the merged keys under
  /root/kvt-q35/MERGE (payload identical but the eval id; manifest rekey_manifest.json); `kvt plot
  configs/pipelines/qwen3.5.toml qwen3.5-0.8b_qwen3.5-4b --phase screen` there -> final_plots/qwen3.5-0.8b_qwen3.5-4b.png,
  every stat equal to results/plots/qwen3.5-0.8b_qwen3.5-4b.json. DevEval qonly was never run (pending).
* The branch-era tools (decode/run_screen.py, plot_export.py, screen6_*.sh) use the old eval ids and pair maps: they
  do not run on the merged code; new evals go through the pipeline (`kvt eval` / `kvt run`).

## 2B ladder (2026-10-22; configs/pipelines/qwen3.5-2b-ladder.toml, commits 00e1e896 + next)
* Models qwen3.5-{2b,9b,27b} (pins 15852e8c / c2022362 / fc05daec; weight_gb 3.76 / 17.91 / 53.79 meta build; card
  sampling, 2B = small-model profiles as the 0.8B), pairs qwen3.5-2b__qwen3.5-{4b,9b,27b} (pool generic-mix-v1-qwen3.5;
  tokenizer.json byte-identical across 0.8B..27B), pipeline: screen6 n=100, sup1k_s2, natives + qonly, 3 pair plots +
  ladder plot. Key snapshot vs d473ac85: every existing key / DAG unchanged.
* Sizes (scratchpads/qwen35/ladder/bands_and_memory.py): stage-1 map fp32 4B / 9B 9.81 GB, 27B 24.52 GB (6.13B params);
  stage-1 moments fp64 69.9 / 69.9 / 158.2 GB (host), per-doc fp32 C product on the source GPU 14.5 / 14.5 / 43.5 GB.
  Stage 2 2B->27B on ONE H100: 83.0 GB before activations -> no; the planner gives 2 GPUs (receiver [0, 1], map on 0).
* Multi-GPU hybrid: Qwen35Adapter.load / from_slots / recording / decode state are per-layer-device; first 2-device
  test tests/models_qwen35/test_qwen35_multigpu.py (CPU-only pass here; must pass on 2 GPUs before the 27B runs).

## Qwen3.8-27B rung (branch q38-27b, 2026-10-22; pair qwen3.5-2b__qwen3.8-27b, 4x H200 141 GB)
* Model configs/models/qwen3.8-27b.toml: Qwen/Qwen3.8-27B @1d4bf0f2 (= the Qwen3.5-27B architecture; weight_gb 53.79
  meta build, identical to 3.5-27B), card sampling (thinking presence_penalty 0.0!), chat `qwen3_8` = qwen3_5 + the
  template's reasoning-effort xhigh system message on thinking-ON turns (tests/models/test_chat_qwen38.py, vendored
  template). `output_gate_type: "swish"` = the DeltaNet gated-RMSNorm activation (vLLM / SGLang read it there;
  swish == SiLU == transformers' hardcoded Qwen3_5RMSNormGated); the full-attention gate stays sigmoid: no adapter change.
* Tokenizer: same fingerprint as Qwen3.5's (the 7 extra tokenizer.json tokens 248070-248076 are in 3.5's
  tokenizer_config.json): the pair check passes unchanged.
* Pipelines: configs/pipelines/qwen3.5-2b-q38.toml (the compute: one job, pair plot qwen3.5-2b_qwen3.8-27b) and
  qwen3.5-2b-ladder-q38.toml (4B / 9B jobs = the ladder's keys, + the 27B job; ladder plot qwen3.5-2b-ladder-q38).
  Run the q38 pipeline for the compute; the ladder pipeline only for its plot (its restore would pull the 4B / 9B
  stats, 70 GB each, into hot).
* Speed: tensor_parallel 2 (TP 4 cannot: every rank holds the whole 158 GB fp64 moments on the host in stats / fit).
  Stats step host peak ~690 GB of the 755 GB cgroup (2 x 158 accumulators + 158 write snapshot + 158 file on /dev/shm
  + 60 GB weights): run it ALONE first. Fallback if it is OOM-killed: tensor_parallel = "off" in the pair for the
  stats step only (speed, never keyed: 1 GPU, ~535 GB host), then back to 2.
* Hot on /dev/shm (352 GB): weights 60 + 27B stats 158 + answers / teacher memo (~15 GB) + maps (24.5 fp32) ~= 260 GB.
  The slot cache (_hot/slots) may take half of the free hot disk: symlink it to the container disk. Push: big
  non-JSONL files (stats, maps) now go WITHOUT a hot snapshot (kvt/store/sync.py DIRECT_MIN), else the first push of
  the 158 GB stats needed 158 GB more /dev/shm (ENOSPC, retried every round).
