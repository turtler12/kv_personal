# Run tracker: canonical runs (logic, decisions, progress, results)

One section per run. Logic = the steps and every setting that defines the run; decisions = who decided what and why;
progress = a dated log (UTC); results = where the artifacts and plots live. Data definitions: `docs/DATA.md`.
How to run / iterate (screen -> full, more evals): `docs/RUN.md`. Recipe choices across pairs: `docs/CANONICAL_RUNS.md`.

Standard flow for every pair (user, 2026-10-21):
1. stage-1 knee sweep (`kvt fit --pair P --map sup1k --stage1-only --nu ...`) -> pick nu at the held-out-loss knee
   (the user picks; if no answer within ~30 min, the smallest nu within 1% of the best held-out loss, logged here);
2. stage 2 (KVLingo sup1k: the receiver's own answers to `generic-selfstudy-v1`, cap 1024) at that nu;
3. evals in stages: (a) the screen evals at n = 100 (`pass = "screen"`), (b) the same evals at full n, (c) more evals at
   n = 100, (d) those at full n. Each stage reuses the previous stage's results.
4. plots: one per pair (`final_plots/<source>_<target>.png`) + combined plots where a run has several pairs.

Screen evals (`screen6`): arc, quality, longbench2, deveval, math500, zebralogic; thinking per model (Qwen3: off except
zebralogic on; Mistral: always off, zebralogic as visible chain of thought; GLM-5.3: always on).

---------------------------------------------------------------------------------------------------------------------
## Qwen ladder: Qwen3-1.7B -> 4B / 8B / 14B / 32B

Logic: `configs/pipelines/archive/ladder-qwen1.7b.toml`; sup1k, nu = 8 (user's knee, 2026-10-21), stage-1 docs generic-mix-v1
(Qwen tokenizer, 32768 tokens), answers cap 1024 for every receiver (old cap-1024 sets were regenerated fresh because
their row order keyed differently), natives local HF bf16. Pod: 4x H200 root@212.247.220.135 -p 13576 (code 58146401 +
local pod edits: the EvalBody.arm() fix, full = true, the 6 evals per job, the 2 reasoning-on evals).

Decisions: nu 8 (user); all receivers identical recipe (user); evals = screen6 then full; + deveval / math500 with
reasoning on at full n (user, after the full pass); no other evals yet (user).

Progress:
- 18:15 screen pass launched (137 steps). 19:45 / 20:00 runner bug (cached arm miss) -> fixed + hot-patched.
- 20:05 screen pass done (137/137); plots in ~/ladder_screen/.
- 20:15 full pass of the 6 evals launched; 20:49 done; reasoning-on deveval / math500 (full n) started.
- 23:45 all 518 steps done (results re-keyed to the new eval ids; full plots counted done after the step `--gpus` fix,
  30dc5f1f). Final plots: `final_plots/qwen3-1.7b_qwen3-{4b,8b,14b,32b}.png`, `final_plots/qwen3-1.7b_ladder.png`.

Full-n results (map sup1k; Δ = map − 1.7B native, * = 95% CI excludes 0; 4B / 8B / 14B / 32B):
| eval | 1.7B | map 4B | map 8B | map 14B | map 32B | native 4B / 8B / 14B / 32B |
|---|---|---|---|---|---|---|
| arc@off (500) | .382 | .424* | .454* | .478* | .452* | .510 / .544 / .564 / .564 |
| math500@off (500) | .730 | .804* | .824* | .830* | .824* | .846 / .854 / .884 / .868 |
| math500@on (500) | .870 | .910* | .922* | .916* | .934* | .922 / .944 / .962 / .956 |
| zebralogic@on (200) | .600 | .525 | .555 | .540 | .580 | .820 / .815 / .870 / .825 |
| quality@off (500) | .536 | .610* | .634* | .634* | .646* | .708 / .766 / .790 / .812 |
| longbench2@off (97) | .258 | .340 | .515* | .412* | .330 | .402 / .443 / .412 / .423 |
| deveval@off (500) | .258 | .300* | .306* | .340* | .364* | .356 / .372 / .410 / .452 |
| deveval@on (500) | .218 | .318* | .314* | .392* | .396* | .360 / .378 / .432 / .460 |
Maps beat the source significantly everywhere except ZebraLogic (all four below the source, n.s.) and LongBench2 4B/32B
(n.s.; n = 97).

Results: `/workspace/kvt/{maps,results,runs/ladder-qwen1.7b}`; stage-1 NRMSE / stage-2 KL per receiver in
`maps/<pair>/<run_key>/record.json` (4B .291 / .1286@160, 8B .349 / .1069@150, 14B .452 / .0989@180,
32B .484 / .1120@150). Screen (n=100) numbers: see the 20:05 report in the session / `~/ladder_screen/*.json`.

---------------------------------------------------------------------------------------------------------------------
## Mistral: Ministral-3B (26 layers) -> Mistral-Medium-3.5-128B (88 layers)

Logic: `configs/pipelines/archive/mistral.toml` (lily 405c983c +); sup1k; stage-1 docs generic-mix-v1-mistral-128b (Mistral
tokenizer, 32768 tokens, own pool per the per-tokenizer rule); stage-2 answers = the 1380 old Mistral-128B cap-1024
answers, all reused (prompt sha + backend identity matched); thinking off (Mistral never thinks); evals screen6 at
n = 100 only (`pass = "screen"`; user: do NOT queue n > 100). Pod: 2x B300 root@91.199.227.82 -p 45840 (cc 10.3; 128B
over both GPUs via the memory-derived layout).

Decisions: knee sweep nu = 4, 8, 12, 16 first (user; 26 source layers; 16 = the old 1018 winner); run on B300 so the
code works on Blackwell (user).

Progress:
- 22:17 B300 pod set up (lily 405c983c, venv OK). cuDNN attention fails on cc 10.3 -> sdpa_first() fallback being
  added (LAYOUT agent), with memory-derived GPU layouts and `scratchpads/cleanup/b300_smoke.sh`.
- 22:26 weights downloaded (qwen3-0.6b / 1.7b, ministral-3b, mistral-128b).
- 22:45 (user: don't let the B300 idle) the working tree's sdpa fallback (cuDNN dropped on cc 10.3: flash / efficient / math)
  and memory-derived layout (128B over 2 B300, source + map on GPU 0) verified on the pod -> knee sweep nu 4, 8, 12, 16
  launched 22:47 (/root/knee.sh, log /root/knee.log; restore first). Smoke runs between later steps.
- 22:51 knee sweep running (after the Blackwell smoke; env / sdpa / kernels / graphs / e2e evals PASS with the 12.9 ptxas).
  Blackwell cc 10.3 notes: cuDNN attention unusable (dropped automatically); Triton needs the CUDA 12.9 ptxas
  (TRITON_PTXAS_PATH) or the paged decode / CUDA graphs / fusion fall back to slow paths.
- 23:51 knee sweep done (stats dfe561a8e4a60405, nu-sweep-5ce07d2667d50092; plot `final_plots/layers/`). NOT usable
  as is: held-out NLL 4: 2.52, 8: 2.55, 12: 1.62, 16: 2.74 and key NRMSE 4: .32, 8: 1.70, 12: .32, 16: 1.73 (> 1 =
  worse than predicting zero, and a superset band cannot fit worse) -> a numerical / data problem, not a knee.
  Kept as `nu-sweep-5ce07d2667d50092-fp32`; rerun with every ridge solve in float64 (`knee64.py`) to test the float32
  solve (the config's `fit.solve_dtype`) on Mistral's un-normalised keys (Qwen3 keys are k_norm'ed).
- 00:23 float64 rerun (kept as `nu-sweep-5ce07d2667d50092-fp64`; plot now in `final_plots/layers/`):
  | nu | held-out NLL | key NRMSE | pooled NRMSE |
  |---|---|---|---|
  | 4 | 2.530 | .320 | .356 |
  | 8 | 1.513 | .306 | .341 |
  | 12 | 1.445 | .300 | .335 |
  | 16 | 1.426 | .298 | .333 |
  Root cause (solve diagnostic, nu 8 on the B300): the uncentered Grams are singular (fp64 eigenvalues ~0; lam 0.01 on
  the summed Gram is tiny next to the diagonal); 28 / 176 float32 Choleskys failed and the old fallback, a float32
  direct solve, returned finite garbage (up to 81% off the float64 solution). Fix f0d2aa43: a failed float32 Cholesky
  re-solves in float64 (keys unchanged; only failing solves change). 00:46 rerun on the fixed code reproduces it
  (NLL 2.504 / 1.508 / 1.442 / 1.416; NRMSE .357 / .341 / .335 / .333; the plot in `final_plots/layers/` is this run).
  Knee: the drop is at nu 8 (2.53 -> 1.51); 12 is 4.5% and 16 a further 1.3% lower. Rule fallback (smallest nu within
  1% of the best): 16. `configs/pipelines/archive/mistral.toml` drafted with sup1k_nu16, screen6 (zebralogic@off), n = 100.
- 00:50 nu-independent steps launched on the B300 while nu is pending (`kvt run ... --only native --only answers`).
- 01:06 no nu from the user after ~30 min -> the rule's nu 16 (sup1k_nu16); runner restarted with the fit
  (`--takeover --no-restore`; the running 128B natives were adopted). The fit (stage-1 solve + stage 2) follows them.
- 01:45 fit done: stage 2 early-stopped at step 135, best held-out KL .1229 @ 115 (1018 nu16+BOS: .1230 @ 120).
- 02:06 every SAMPLED generation eval (deveval / math500 / zebralogic, natives and map) failed 3x: the 128B over 2 GPUs
  computes logits on GPU 1, the sampler's state sits on GPU 0 (single-GPU runs, e.g. the ladder, never hit it). Fixed
  681c5b93 (logits moved to the draws' device; reproduced on the old code and passing on the new on a forced 2-GPU
  32B on the H200 pod); runner restarted on it 02:13 (attempts reset).
- 02:50 generation ran at ~0.3-2 rows/min with GPU 0 idle: the Triton paged-decode kernels launched on the CURRENT device,
  so on GPU 1 (the 128B's last 48 layers) the startup check failed and that GPU used the slow exact fallback. Fixed
  2ff86cee (launch on the tensors' device; check passes on both B300s, failed on GPU 1 before). Restarted 03:00 on it,
  keeping the rows already written (math500 69 / zebralogic 14 natives: those came from the exact fallback, the rest
  from the Triton kernels; equal to float tolerance, the kernels' check is 2e-2 relative). After: no fallback, both
  GPUs 30-60% busy at 560-640 W (was GPU 0 idle, 260 W); ZebraLogic native 14 -> 68 rows in 5 min (was 10 in 35).
- next: map + native generation evals -> screen6 x 100 plot -> `final_plots/ministral-3b_mistral-128b.png`.

Results: (pending) `/workspace/kvt/{stats,maps,results,runs/mistral}`; sweep table + knee plot under
`stats/ministral-3b__mistral-128b/<stats_key>/nu-sweep-<key>/`.

---------------------------------------------------------------------------------------------------------------------
## GLM: GLM-4.7-Flash -> GLM-5.3 (not started)

Logic: `configs/pipelines/archive/glm.toml`; sup1k; stage-1 docs generic-mix-v1-glm5.3; answers: 332 / 1380 reused (z-ai fp8
rows), 1048 to generate on OpenRouter (Z.AI fp8, ~3.2M prompt tokens); natives on OpenRouter; thinking always on.
Needs a big pod (GLM-5.3 753B FP8 ~760 GB): 8x H200 or >= 4x B300 with the memory-derived layout.

Progress:
- 2026-10-22 05:54 the stage-2 answer set is COMPLETE: policy/glm5.3/a68edeaa46a6ebfa, 1380 rows (332 reused + 1048
  generated on OpenRouter z-ai fp8 from the 4x H200 pod's CPU side), pushed to /workspace. Two fixes on lily on the way:
  raw-file names escape '/' in row ids (be512014); a thinking-on reply with 0 reasoning tokens (GLM-5.3 thinks adaptively
  even at effort high) is kept as an empty reasoning block, not a ServedDrift (72b03e1d).
- Next (morning, big pod): stage-1 nu sweep -> nu -> stage 2 -> think_only evals, tensor parallel (promoted to lily 2026-10-22; runbook docs/GLM_MORNING.md).

---------------------------------------------------------------------------------------------------------------------
## Gemma 4: Gemma-4-E2B (35 layers, 15 own KV) -> Gemma-4-31B (60 layers) (map iteration 2026-10-22/23; branch gemma4)

**PRE-CANONICAL (legacy records).** Every number below was measured on the legacy pins (`generic-mix-v1-gemma4`,
whose chat docs carry Qwen3 markup, and the Qwen-counted `generic-selfstudy-v1`), the old eval code, and with the chat
head mapped in stage 2. The merged canonical setup (docs/GEMMA4.md: `sup1k_nu15_p128` on the v2 pins, screen8) has
not run yet. The pipelines named below (gemma4-night / -h / -kvh / -frame / -nativehead) stay on branch `gemma4`.

**Map iteration (2026-10-23, 4x H200, pipeline configs/pipelines/gemma4-night.toml).** Every arm on the same items:
DevEval@off n = 200 (33 repos) and LongBench v2@off n = 97 (the 28k set; old eval code). Stage-2 best = held-out KL.

| arm (recipe; one knob vs `sup1k_nu15` unless noted) | stage-2 KL | DevEval | LongBench v2 |
|---|---|---|---|
| 31B native / 31B q-only | | .530 / .250 | .567 / .340 |
| E2B native / E4B native | | .350 / .395 | .351 / .330 |
| **E2B KV nu15 `sup1k_nu15`** (reference) | .280 | .395 | .320 |
| D `sup1k_nu15_p128` (patience 4 -> 128) | .251 | .405 | .392 |
| F `sup1k_nu15+nativehead` (eval-time native chat head) | (same map) | .405 | .392 |
| I `sup1k_nu15_p128_ctx` (D + mapped "context") | | .390 | .392 |
| B `sup1k_nu15_r64` (rank 64) | .304 | .370 | .433 |
| G `sup1k_nu15_frame` / H `_p128_frame` (chat-framed stage-1 docs) | .262 / | .360 / .360 | .268 / .340 |
| C `sup1k_nu15_lr1e3` | .306 | .355 | .351 |
| E `sup1k_nu15_ctx` (stage 2 maps the context only) | .298* | .340 | .361 |
| round 2 `gemma4_kvh` (31B sliding values <- E2B h; B200) | .311 | .345 | |
| A `gemma-4-e2b-h` `sup1k` (h for every slot, nu 8 of 35) | .473 | .240 | .412 |
| E4B -> 31B `sup1k_nu8_p32` (E4B source, nu 8 of 24, TP2) | .272 | .365 | (gate) |

ZebraLogic@on (n = 200): 31B .940, E4B .810, E4B -> 31B map .400. *E's KL is on a different split (not comparable).
No map clearly beats its source: the best E2B maps (.405) are +.055 over the E2B (n.s. at n = 200); the E4B map is
below the native E4B. Ruled out tonight: h features, lr 1e-3, rank 64, chat framing, the context split; a longer stage
2 (D) lowers KL (.280 -> .251) for a +.01 DevEval tie. Fixes found on the way (commits on gemma4): held-out chunk
sizing per piece, checkpointed recompute under the forward's SDPA kernel, no cuDNN attention in the stage-2 student,
turn_mask native rows, runner skips steps whose consumers are done, engine slot shrink, slot cache budget / tail-only
sliding maps, restore skips answer `_raw` dirs.


Logic: `configs/pipelines/gemma4.toml`; pair `gemma-4-e2b__gemma-4-31b`; models `configs/models/gemma-4-{e2b,31b}.toml`
(pins E2B 3e22461f, 31B 842da379: HF main on 2026-10-22; text model only, bf16, adapter `gemma4`); stage-1 docs
`generic-mix-v1-gemma4` (one shared Gemma 4 tokenizer, 32768 tokens incl. `<bos>`; build once on CPU:
`python -m kvt.data.pool build generic-mix-v1-gemma4 --cache-dir <HF hub cache>`); map sup1k as the placeholder until
the knee sweep picks nu; stage-2 answers = the 31B's own answers to `generic-selfstudy-v1` (cap 1024) on OpenRouter
(`gemma4-31b-crusoe-bf16`: Crusoe, bf16); natives local HF bf16; evals screen6 at n = 100 (`pass = "screen"`), thinking
off except zebralogic@on (Gemma 4 toggles thinking: chat formats `gemma4` / `gemma4_e2b`, `<|think|>` system turn
before the user turn when on); pair plot `final_plots/gemma-4-e2b_gemma-4-31b.png`. Sampling = the Gemma 4 card (T 1.0,
top_p 0.95, top_k 64, both modes).
Mapper (kvt/models/gemma4.py): receiver slots k_sw / v_sw (50 sliding layers, 16 x 256; only the last 1024 prefix
positions reach the 31B's sliding attention) and k_g (10 full layers, 4 x 512; the value is derived from the RoPE-free
key: attention_k_eq_v); source features = the E2B's own-KV layers' k / v (layers 0-14; the 20 KV-shared layers repeat
them) and its hidden states h, as the Qwen3.5 adapter routes h.

Decisions:
- 2026-10-22 user: this pair; the standard flow (nu knee sweep -> stage 2 -> screen6 at n = 100 -> pair plot), fast.
- natives local HF; answers on OpenRouter (bf16 endpoint, Crusoe) PENDING the user's OK to pay (~1,380 prompts, about
  $1-2 at the listed prices). `allow_paid = true` in the pipeline only so the shipped tree validates: until the OK, run
  the knee sweep and `--only native`, or switch the pair's answers backend to "hf".
- pod: TBD, 2x H200 (31B 61.4 GB + E2B 9.3 GB bf16; TP 2 for the 31B if a step needs it).

Progress:
- 2026-10-22 configs, chat formats, adapter and CPU tests written on branch gemma4 (no GPU pod; CPU tests not yet run).
- next: pod -> download pins -> pool build -> CPU tests + 2-example GPU smoke -> knee sweep.

Results: (pending)
