# Hy3 overnight plan (user instructions, 2026-10-27 ~05:15 UTC)

Run: b300 (4x B300), checkout /root/kvc-hy3 (branch hy3), logs /root/hy3run/ (drive.log, sweep.log, tok_up.log),
runner log /root/kvt/_hot/runner-hy3-tok.log; pipeline configs/pipelines/hy3-tok.toml (sup1k_nu10_tok, screen9chat
n = 100). GLM was removed from the b300 (weights + stats deleted; maps / results / pins kept).

1. **If training blows up or the first evals are horrid: debug that first**, before anything else.
   - blow-up: stage-2 held-out KL rising / NaN / loss spikes vs step 0 (the stage-1 map); grad norms; OOM loops.
   - horrid evals: mapped arm far below the q-only control or near 0 on short evals (ARC / MATH) -> check head /
     prompt rendering, the source id remap, slot round trip, map application, sampling, scoring of hy1 / hy3 replies.
2. **Periodically send agents to triple-check and review**: data prep, eval prep, math of the map, train settings
   (read-only; against the live run's artifacts and logs).
3. **If finished before the user wakes: increase n to 200 for GLM and Hy** (`screen_n = 200` in hy3-tok.toml and
   glm-tok.toml; results are keyed by n, the first 100 items are a prefix). GLM needs its GLM-5.3 / GLM-4.7-Flash
   weights again (`kvt weights --model glm5.3` / `glm4.7-flash`; GLM-5.3 natives on OpenRouter Z.AI) and runs after
   Hy on the same b300 (one runner: `kvt up hy3-tok.toml glm-tok.toml`, GLM's checkout is lily /root/kvc: coordinate
   by running GLM from its own pipeline file at lily, not the hy3 branch).

## Review round 1 (05:25-05:40 UTC): open questions for the user
* Stage-1 chat units render with the thinking-off head (`reasoning_effort:no_think`) but carry full reasoning blocks
  (every pair's `unit_text` does this; Qwen3.8 alike). Changing it = re-pin the pool + redo stats. Kept for parity.
* Thinking-on stage-2 answers hit the 1,024 cap before `</think>` (puzzle 273/276, chat 182/276 = 66%; held-out 33 of 40
  thinking-on rows): the shared cap (D12). Thinking-off rows cut at the cap: 188/1,100 (17%; code 37%).
* No local native-Hy3 eval control (natives on GMICloud); the nu sweep's receiver-native NLL is the local check.
* Fixed: GMICloud fails prompts > ~200k tokens -> hy3-gmicloud-bf16 gate 200,000 (6eb773a), items skipped for every arm.

## Review round 2 (06:40-07:00 UTC)
* Data prep, map math, train settings: no blocker. Stage-2 config byte-identical to the other pairs (fit hash eb71c33fdc86).
* BLOCKER fixed: the GMICloud gate estimated tokens from chars (LongBench items 86 / 492 at 218k / 207k real tokens got
  through and failed the native-Hy3 LongBench step; MRCR items at 161-200k were wrongly dropped). Now real tokens (D64).
  Deployed at the fit -> evals boundary (stop, deploy, up), not under the live fit.
* Grad norm (pre-clip) now in the stage-2 step log line (next fits).
* Context, not defects: Hy3 starts at held-out KL 1.055 (others 0.32-0.46); stage 1 nu 10 vs the table's rule pick nu 32:
  2.268 vs 1.947 boundary NLL (3.0 paired SE). cuDNN attention probe fails on one shape and disables cuDNN for all
  (speed, after the run). `kvt status` means count leftover pre-gate rows (MRCR native .443 shown, .464 on the pair items).

## n = 100 result (plot 09:37 UTC; stage 2 best held-out KL 0.41247 @ 285, early stop 305)
mapped / 1.8B / Hy3 / Hy3 q-only: ARC .44/.60/.94/-, MATH .84/.52/.96/-, ZebraLogic@on .51/.74/.88/-,
DevEval .33/.19/.59/.21, RULER .443/.847/.947/.05, MRCR .043/.026/.436/.013, LoCoMo .312/.211/.596/.236,
QuALITY .62/.41/.95/.50, LongBench v2 .38/.36/.57/.32 (plot item set; `kvt status` counts leftover rows).

## Review round 3 (09:20-09:45 UTC): no blocker
* Item sets after D64: every arm has all 100 pair items; LongBench 86 / 492 -> 172 / 229; MRCR +8 long items, all
  served by GMICloud. Plot means == the shared-set means.
* Mapped rows: weak evals are map weakness, not bugs (prompt layout, sampling, scoring re-checked). ARC's question +
  options sit in the mapped span (56/56 misses are clean "Answer: X"); ZebraLogic 46/100 cut at 8,192 inside
  <think> (22 recitation loops the loop detector misses; finished rows 51/54 right; 0/37 on grids >= 4x5);
  MRCR: hash prefix kept but short replies, score falls with context length (beyond the 32k stage-2 length).
* Map as applied: evals load the step-285 best state (digest a0e87b675b719d76 in every mapped header); train/eval
  prefix construction identical; bf16 application error negligible; TP4 slicing consistent.
* Fit: running to 640 would give <= ~0.005 KL; 0.41 tracks the worse stage-1 start (v NRMSE 0.76).
* Fixed: plot drew complete bars "partial" when an eval has no budget_retry (9b0524a).
* Open (report only): per-family held-out KL not logged; ZebraLogic loop detector misses varied recitation.

## n = 200 (09:44 UTC)
hy3-tok screen_n = 200 (46efde0) running; /root/hy3run/glm200.sh then frees Hy3's weights, downloads GLM-4.7-Flash
+ GLM-5.3, moves /root/kvc to lily 63a47253 (glm-tok screen_n = 200) and `kvt up glm-tok`. Progress in drive.log.

## Hy n = 200 done (plot 11:16 UTC, reports/hy3_plots/n200); review round 4 (12:30-12:45 UTC)
* Hy n=200: every arm all 200 items, 0 missing; plot == recomputed means; n=100 = its exact prefix. D65 (3 refused
  items) vs scoring them 0 for native Hy3: DevEval 0.000, LongBench -0.005 (CI half-width ~0.07).
* GLM n=200 (glm-tok, lily 63a47253, runner since 11:31): map + n=100 rows reused; same item sets for every arm.
  Open for the user: (1) Novita GLM-4.7-Flash returns empty `</think>` replies, kept and scored 0: 32 in items
  101-200 vs 3 in 1-100 (ARC source native .95 -> .90 from them alone); re-ask = regenerate those rows.
  (2) map arm decodes items 101-200 on local HF (n=100's long evals were vLLM, D53, scripts/vllm_rounds_all.sh):
  LoCoMo / LongBench / RULER slow, several hours; left on HF.

## Hy GPU debug (eval-only, no new fit; when the GLM session frees the b300) - user 2026-10-27
Goal: find what is wrong / what to change in the evals; are the Hy evals chat / template / formatted correctly.
1. `kvt weights --model hy3` (deleted for GLM); `kvt up configs/pipelines/hy3-debug.toml`: arc_chat@on (thinking) and
   arc_chat_stem@off (options native, new split "stem") with the same map, n = 200 items as hy3-tok.
2. Format audit on real prompts: decode a few mapped / native / q-only prompts per eval (ids -> text) and diff the
   mapped arm's head + mapped span + native tail against Hy3's own template render; the 1.8B side's hy1 / hy3 render.
3. Oracle K/V swap (scripts/oracle_kv_swap.py, 9fd960d0) on ~50 RULER NIAH (4k) + 50 ARC + ~30 QuALITY + ~30
   ZebraLogic@on items (user: options-native explains ARC only; QuALITY / Zebra keep options native): mapped K +
   native V vs native K + mapped V vs mapped vs native.
   CPU precheck from rows: RULER misses = corrupted gold value (v) or another key's value (k addressing).
4. Optional: the stage-1-only map (12c0d7b6b3c2866a) on ARC / RULER; ZebraLogic's cut rows at a 16k budget.
Findings so far: reports/1027_hy3_weak_evals.md.
