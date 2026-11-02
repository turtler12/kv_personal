# Qwen3.5-4B -> Qwen3.8-27B band oracle on the s2 base (fixq round 7)

Diagnostic, eval time only, nothing fitted. Map sup1k_s2_tok (bde6c40991a72115). gsminf@on, HF engine, the same 60
screen-20 items. Native k AND v on one half of the 16 full-attention layers; the rest of the cache (the other 8
attention layers + every DeltaNet slot) stays mapped.
Code: fixmaps-qwen c3df0b39 / d025bee2 (`JobConfig.oracle_layers` -> `ArmId.native_layers`, keyed only when set);
log: reports/1029_fix_maps_qwen_log.md "Round 7" (bfcb056c).

| arm | key | all | 0-16k | 16k-64k | 64k+ | at cap % | loop % | acc finished |
|---|---|---|---|---|---|---|---|---|
| s2 | cf78246b4417fa90 | .167 | .15 | .20 | .15 | 55 | 28 | 1.00 (10) |
| A: native L3-31 | 1fa44d0ace3ec4b8 | .233 | .15 | .35 | .20 | 42 | 20 | .61 (23) |
| B: native L35-63 | af2ff4dbe9a5fe26 | .633 | .85 | .65 | .40 | 33 | 3 | 1.00 (38) |
| e = .5, all 16 | 5a6bf6ecf485f40c | .467 | .70 | .30 | .40 | 52 | 2 | 1.00 (28) |
| natkv all 16 (s1 base) | 5466acbe3e36d7f6 | .617 | .90 | .55 | .40 | 38 | 0 | 1.00 (37) |
| source 4B | de7445c717bb118f | .600 | .85 | .45 | .50 | 37 | 2 | .97 (37) |

Paired 95% bootstrap (10k) over items, n = 60:
* A - s2 +.067 [-.083, +.200] n.s.; won 12 / lost 8
* B - s2 +.467 [+.333, +.600]*; won 28 / lost 0
* e.5 - s2 +.300 [+.167, +.433]*; won 21 / lost 3
* B - A +.400 [+.250, +.550]*; B - e.5 +.167 [+.050, +.283]*; A - e.5 -.233 [-.383, -.083]*
* B - source +.033 [-.100, +.167] n.s.; A - source -.367 [-.500, -.233]*

Notes: 9 of A's 23 finished rows are wrong (short, 1.2k-5.7k tokens, 8 of 9 at 16k+); every finished B row is right
and B's median generation is 6.5k tokens. Smoke: band layers bit-exact native, the others bit-exact mapped;
short-continuation KL ranked A >= B, so KL does not predict the split. The all-16 natkv arm on the s2 base was not run.
n = 60, one seed. ~1.05 GPU-h. GPUs 0-1 free.
