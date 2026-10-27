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
