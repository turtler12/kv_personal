# 1028 overnight plan: reason4 for 4 pairs, fast paths, cleanup

## State (03:40 UTC)
* lily e3ac3234: vLLM prefill + decode (GLM mla_dsa / mla capture, Qwen3 + Hy gqa, Gemma-4 gemma4), Qwen3.5/3.8
  CUDA-graph decode, reason4 = one 16384 pass no retry (D81), `-bybucket` line plot, served steps plan the source
  beside the server, TP refused beside a server, `gemma-4-31b-b300` server.
* b300 (4x B300), one runner at a time:
  * reason4-glm running from /root/kvc: map gsminf 128/150, longreason + zebralogic_r next (~2 h); GLM-5.3 natives on
    OpenRouter again; GLM-4.7-Flash natives failed while credits were out -> rerun in phase 3.
  * Hy armed (`/root/kvt-test/hy_r4_go.sh`): when the GLM runner exits -> GLM-5.3 server down, Hy3 server up,
    reason4-hy3 from /root/kvc-hy3 (hy3 1f3bd8f / 41818f0).
  * /root/kvc-r4 = lily checkout for phase 3 (no runner there yet).
* DocMath excluded everywhere until the user accepts the HF gate (yale-nlp/DocMath-Eval); re-add = eval list only.

## Phases (mapped arms first; natives on OpenRouter alongside, they need no GPU)
1. GLM (now -> ~07:15): mapped on vllm:glm5.3-b300, source GLM-4.7-Flash hf layer split beside it; gsminf done,
   longreason ~05:45 (producer-bound on 128k docs), zebralogic_r mapped after (old code: separate process).
   DONE 05:31: map gsminf .093 / longreason .913 / zebralogic .810 vs GLM-5.3 native .967 / .960 / .980;
   GLM-4.7-Flash natives partial (credits) -> phase 3.
2. Hy (05:45 -> ~09:00): mapped on vllm:hy3-b300 (injection 98%), Hy-1.8B source + natives hf, Hy3 natives OR.
   Server KV-bound (100% KV, 120 running) on long gsminf contexts. Map longreason OOMed beside the server and was
   widened to TP2, which served steps refuse -> fixed (lily 4afa6030 / hy3 6ae38884: served steps widen as a layer
   split). 06:11 the Hy3 server itself OOMed (hf Hy-1.8B natives beside it took its slack) -> headroom_gb (lily
   48515c8c, hy3 914413c5) + hy3-b300 at 0.80; Hy runner paused, server restarted, runner re-upped (hy_restart.sh);
   p3 chain re-armed to wait for that runner. Map longreason then OOMed in bridge._joined (128k Hy3 prefix ~41 GB
   joined on the source GPU) -> fixed (lily 39a18635 / hy3 a119a718: ranges move to the receiver's devices = host).
   ORDER CHANGED (07:15): Hy runner exit (~08:20) -> phase 3 -> then Hy3 server back up + reason4-hy3 re-up for map
   longreason (~2.5 h). All four pairs' main results land first.
3. Qwen3.5->3.8 + Gemma4 + GLM-4.7-Flash natives rerun (~08:45 -> ~11:45), one runner from /root/kvc-r4 with
   reason4-glm + reason4-qwen3.5-4b-q38 + reason4-gemma4-e4b: gemma heads (1 GPU) -> gemma-4-31b-b300 on GPU 3 ->
   Qwen mapped on kvt hf engine (CUDA graphs, 27B on one GPU) on GPUs 0-2, Gemma mapped on vLLM.
   08:48 Gemma-31B natives + qonly moved from OpenRouter Crusoe (0.8 items/min, ETA ~10 h, provider errors on
   16-32k gsminf rows) to the local vllm:gemma-4-31b-b300 server (~1100 tok/s, KV-bound queue) via a pod-only branch
   r4-gemma-local 96beecf2 (pair natives; deployed only to /root/kvc-r4, NOT lily, so other pipelines keep their
   OpenRouter native keys). Rows re-key to the HF key (vLLM rows share it); the 7 Crusoe rows are kept, unused.
   Chain now /root/kvt-test/p3b_r4_go.sh (same Hy tail).
   09:15 the shared Gemma server (0.45 = 324k-token KV) went KV-bound: 365 preemptions, ~300 tok/s, native gsminf
   ETA ~5 h. Branch r4-gemma-local-2 4de9d2ac: natives on their own server gemma-4-31b-b300n (GPU 2, 0.85, port
   8105), mapped server 0.75 (no re-key: vLLM natives use the hf key). Applied by /root/kvt-test/p3c_r4_go.sh once
   the Qwen GPU steps finish (~09:50, so their in-flight 16k rows are kept); it replaces p3b, same Hy tail.
   09:46 applied: natives server 8105 ~2100 tok/s, mapped injection confirmed (8102 external hits rising). GLM +
   Qwen reason4 DONE (28/28), plots in final_plots/. 10:00 mapped arm was capped by shm_gb 64 (producer idle, ~27
   docs in flight, server under-filled) -> r4-gemma-local-3 c08cb96a shm_gb 160 (key-neutral), runner re-upped by
   /root/kvt-test/p3d_r4_go.sh (replaces p3c, same Hy tail).
   10:30 Hy map longreason's last failure (attempt 5) was a layer-split Hy-1.8B with its tied lm_head on the last
   device. Fixed: hy3fix4 23d013e5 (device_map puts a tied lm_head with its embeddings; CPU test; same failure
   set as a119a718). Pushed as hy3-next, /root/kvc-hy3 fast-forwarded; plan dry-run clean (1 GPU beside hy3-b300).
   On lily as 25790939 (same CPU failure set as bc4d7c5f).
4. Plots: `kvt plot P --export` per pipeline (main, withbreakdown, by-length, bybucket) -> final_plots/, from each
   pipeline's checkout; then copy to the lead VM (`pod.sh b300 plots`).

## Code queue (each merged only after a review + verify workflow and an identical CPU failure set vs lily;
## deployed only between phases, never under a live runner)
* prefixspeed2 23c568a9 MERGED to lily (+4 review fixes: publish-before-wait deadlock, stop on failed decode,
  pid-reuse-safe sweep, race-free shm count); deployed to /root/kvc-r4 for phase 3.
* anchors2 3d529b1a + podops2 26ec4f94 MERGED to lily 26ec4f94 (review fixes: producer not orphaned on a /metrics
  failure, a restarted server is ServerMismatch not InjectionMissing; deploy guard holds only its checkout, robust
  lease feed, wait under another pipeline's runner); deployed to /root/kvc-r4 for phase 3.
* DeepSeek V4: branch dsv4 0accf2a4 (adapter kvt/models/dsv4.py, configs, 26 CPU tests, reviewed; CPU-correct).
  Not runnable yet; workflow dsv4-gpu-pieces running (TP loader + FP4 backward -> two-phase stage-1 capture +
  precomputed source slots for stage 2 -> decode path (vLLM plugin or kvt state) -> review). Data pins
  (generic-mix-v4-dsv4, generic-selfstudy-v4-dsv4) still to build — between phases / after reason4 (one pusher).
  User decisions OPEN: D83 effort high vs max; D84 slot design; indexer slots stage-1 only; zero-target columns.
  UPDATE: dsv4 888ca266 = TP loader (Pro TP4 217.7 GB/rank) + FP4 input-grad backward (no grouped_mm) + two-phase
  stage-1 capture + stored-source stage 2 (speed.two_phase) + vLLM plugin kvt_vllm/dsv4.py (exact injection, bf16 via
  FLASHINFER_MLA_SPARSE_DSV4; D85 OPEN bf16 vs fp8_ds_mla) + review fixes. CPU-only. Ready for a GPU try of
  load -> smoke -> stats -> fit once the b300 is free AND ~1.1 TB disk is free (delete GLM-5.3 745 GB / Hy3 557 GB
  weights after reason4; re-downloadable). Mapped Pro evals need the source-alone export path: workflow
  dsv4-export-path DONE: dsv4 db6e0aef (Flash exports prefixes alone at TP4 -> Pro server up -> decode from files,
  same keys; runner holds export / decode on the server's state with ALERTs). Pins: building on the b300 CPU from
  /root/kvc-dsv4 (/root/kvt-test/dsv4_pins.sh; pool generic-mix-v4-dsv4 built), push after reason4 (one pusher).
  GPU try after reason4: free disk (rm GLM-5.3 + Hy3 weights), kvt weights flash+pro, heads, pod.sh up dsv4-tok
  (server down), start deepseek-v4-pro-b300 on the ALERT.
* anchors f7d0f334 (injection-ratio postcondition, map ~ native flags, options-outside-span test, lockstep check):
  done, CPU suites green vs lily; merge AFTER prefixspeed (both touch kvt/gen/vllm.py) via its own review workflow,
  before phase 3. User decision pending: arc_chat maps its options (D82 open; fixing = re-key).
* podops 7d013518 (pod lease, deploy guard refusing a checkout with a live kvt process, banned/reserved pod tags,
  kvt wait): done, CPU green vs lily; touches runner.py like prefixspeed -> merge third (prefixspeed, anchors,
  podops), each via a review workflow, between phases.
* fastpath (loud fallbacks, strict mode, heartbeat, "fastest" backend): done; merge AFTER reason4 with `allow_slow`
  for the known B300 MoE grouped_mm fallback, so strict mode cannot stop a night run.
* jobnatives (job natives override the pair's): parked; only if OpenRouter fails again.
* vq35 09dff1c8 (Qwen3.5/3.8 vLLM decode: qwen3_5 plugin fills attention + DeltaNet conv / f32 S; CPU bit-exact vs
  vLLM's own code; NOT GPU-gated): parked — kvt graphs ~ vLLM decode for mapped Qwen3.8, and it changes the
  connector digest (every running server would need a restart). Gate: kvt_vllm/gates/README.md Qwen3.5 section.

## Watch
* cron :17/:57 — read-only agent on live logs -> act on clear wins (server share, inflight, ordering).
* Report: reports/1028_common_blockers.md (13 ranked blockers, fixes above come from it).

## Known slow path (B300)
* torch grouped_mm for MoE experts fails on sm_103 (cublasCreate CUBLAS_STATUS_INTERNAL_ERROR) -> padded bmm; in every
  b300 log, server or not. Makes the GLM-4.7-Flash hf source prefill slow (GLM mapped arm producer-bound, GPUs 0/2/3
  idle while one layer-split GPU works). Dense sources (Hy-1.8B, Qwen3.5-4B, Gemma E4B) unaffected. DeepSeek V4 (MoE)
  will hit it in stage 1/2 and source prefill: fix or route MoE GEMMs elsewhere before its GPU run.

## After reason4
* DeepSeek V4 Flash -> Pro on a branch: design the mapper (stage 1 + stage 2), fit plan for 4x B300, code + CPU tests,
  then screen9 if it fits.

## reason4 results (screen, n=50 per bucket; 16k thinking, no retry)
| pair | eval | map | source native | receiver native | qonly |
|---|---|---|---|---|---|
| GLM-4.7-Flash -> GLM-5.3 | gsminf | .093 | .033 | .967 | .000 |
| | longreason | .913 | .780 | .960 | .393 |
| | zebralogic_r | .810 | .625 | .980 | |
| Qwen3.5-4B -> Qwen3.8-27B | gsminf | .140 | .600 | .940 | .000 |
| | longreason | .787 | .880 | .933 | .467 |
| | zebralogic_r | .770 | .780 | .980 | |
| Gemma-4-E4B -> Gemma-4-31B | gsminf | .040 | .167 | .660 | .007 |
| | longreason | .700 | .767 | .933 | .487 |
| | zebralogic_r | .765 | .850 | .945 | |
| Hy-1.8B -> Hy3 | gsminf | .000 | .007 | .140 | .000 |
| | longreason | .680 | .380 | .887 | .427 |
| | zebralogic_r | .470 | .675 | .990 | |
ALERTs (map below source native, paired 95% CI): Qwen gsminf -0.460, Qwen longreason -0.093, Gemma gsminf -0.127,
Gemma zebralogic -0.085. GLM map beats its source on all three.
11:25 Hy map longreason: hy3-b300 shm_gb 96 held only 3 Hy3 prefixes (~24 GB each), so the server decoded 3-4 requests
-> hy3fix4 e9dfa232 shm_gb 200 (key-neutral), /root/kvc-hy3 fast-forwarded, runner re-upped (pid 2908436). Last
reason4 step; then plots (`pod.sh b300 plots configs/pipelines/reason4-hy3.toml --checkout /root/kvc-hy3`).

12:31 Hy DONE (28/28). All four pairs' reason4 plots (main, withbreakdown, by-length, bybucket) in final_plots/.
Hy bybucket needed the plot commits on the hy branch (hy3fix4 18076bc2). Hy map zebralogic .470 < source .675.
12:40 fastpath merged to lily 74055219 (loud slow paths, strict hot paths, heartbeat, "fastest" backend; GLM pair
allow_slow grouped_mm). CPU failure set identical to lily (same tests, same 37 guard violations).
12:50 DocMath: the HF token can list yale-nlp/DocMath-Eval but downloading is refused ("not in the authorized list").
The gate must be accepted on the dataset page by the token's account; then `python -m kvt.evals.benches.reason build
docmath` on the pod, push data/eval-docmath-v1, add "docmath" to the 4 reason4 pipelines, and re-up (phases: Qwen+Gemma,
GLM, Hy). Agent implementing the GPU mapped-prefix build (branch gpuprefix) + single-GPU A/B on the b300.
13:50 Order now (user): DeepSeek V4 first, then DocMath. eval-docmath-v1 built + pushed (gate open). DocMath chain for
Qwen + Gemma (/root/kvt-test/dm_go.sh, r4-gemma-local-4 8ff45203 adds docmath to the 3 reason4 pipelines) stopped
before its runner started; GPUs handed to the DSV4 agent (Pro download, then Pro-side smoke). After DSV4: Qwen + Gemma
DocMath (re-run dm_go.sh), then option (c): re-download GLM-5.3 -> GLM DocMath -> delete it -> Hy3 -> Hy DocMath.
GLM-5.3 + Hy3 weights were deleted 12:55 (user OK) for DSV4 disk.
15:40 DSV4 Flash->Pro smoke DONE end to end on the b300 (branch dsv4-gpu 59b296f5): Flash/Pro load + NLL sane, two-phase
stats, fit (stage-1 solve 1894 s on host moments, independent of doc count), stage 2, export, Pro vLLM decode with
injection 70930 / 71748 prompt tokens (98.9%). Smoke map (4 docs) scores 0/5 quality_chat, as expected. Pro server start
~26 min; the first decode attempt failed on connect (blocker logged). Six B300 fixes on dsv4-gpu (FP8 lm_head scale,
FP4 grouped kernel M-tile 64 on sm_103, heads under TP, RoPE device on layer split, exp2 jiterator on sm_103, ptxas).
Full DSV4 run needs user decisions D83-D85. DocMath Qwen + Gemma started 15:41 (dm_go.sh).
16:45 DocMath DONE for Qwen + Gemma (36/36 each, plots in final_plots/, Gemma servers stopped):
| pair | map | source native | receiver native | no-context | map - source |
| Qwen3.5-4B -> Qwen3.8-27B | .480 | .460 | .480 | .060 | +.020 [-.047, +.087] tie |
| Gemma-E4B -> Gemma-31B | .200 | .347 | .473 | .053 | -.147 [-.233, -.060]* |
GLM + Hy DocMath wait on the disk decision (GLM-5.3 745 GB / Hy3 557 GB vs DSV4 Pro 806 GB on the pod).

21:00 reason4 COMPLETE for all four pairs incl. DocMath (GLM via exported prefixes: Flash vLLM capture ~6k tok/s, one swap, map decode 4-5 items/min vs 0.9 before; prefix files cleaned up). DocMath: GLM map .427 / source .360 / receiver .467 / no-context .067 (map - source +.067 [.000, +.133], tie); Qwen .480 / .460 / .480 / .060; Gemma .200 / .347 / .473 / .053 (-.147*); Hy .113 / .053 / .480 / .047 (+.060*). Plots (main, withbreakdown, by-length, bybucket; arm colours) in final_plots/.
