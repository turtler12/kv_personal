# Qwen R6n analogue: rmlp16g-n (fixmaps-qwen round 8)

Qwen3.5-4B -> Qwen3.8-27B on the HF fast path, B300 GPUs 2 and 3. Eval: gsminf@on, thinking on, budget 16384.
Branch fixmaps-qwen @ e341ee80. Full write-up: reports/1029_fix_maps_qwen_log.md, round 8.

**Arm.** rmlp16g (94d79659e7b4bb9b) plus per-(layer, slot) gains g = RMS(native) / RMS(rmlp16g) on k and v of the 16
attention layers.
- The gains come from the 32 generic select docs of DocSet 87b9756f8d5244db (1.05M rows). No constant.
- They are folded into W and MLP down. The receiver is unchanged.
- Map sup1k_s2_tok_rmlp16g_n (7b0bdc19a24cf3d2); rows 63cd7f8923d4f79f.
- Gains: k 1.04-1.15, v 1.03-1.32, largest in L31-47.
- Diagnostic for canonical s2 alone, RMS(native) / RMS(s2): k 1.03-1.17, v 1.05-1.43.
- In plain RMS, rmlp16g's keys are about as short as s2's (L31-55: .882 vs .887 of native). Its values are longer than
  s2's.

**Scores.** Rows are HF on B300 unless marked; OR = OpenRouter / DeepInfra bf16.

| set | rmlp16g-n | s2 cf78246b | rmlp16g 0479b824 | source de7445c7 | receiver 828c7933 (OR) | no-context 382cd544 (OR) |
|---|---|---|---|---|---|---|
| dev (60) | .117 | .167 | .017 | .600 | .900 | .000 |
| confirm (60) | .183 | .117 | - | .617 | .967 | .000 |

**Paired contrasts**, 95% bootstrap CI (10k), won / lost:
- **vs s2, dev:** -.050 [-.183, +.083], 6 / 9.
- **vs s2, confirm:** +.067 [-.050, +.183], 9 / 5. By bucket: 0-16k -.100, 16k-64k +.300*, 64k+ .000.
- vs s2, pooled over 120 items: +.008 [-.083, +.100], 15 / 14.
- **vs rmlp16g, dev:** +.100 [+.017, +.183]*, 7 / 1.
- vs source: dev -.483*, confirm -.433*.

**Generation, loop % / cap %:**
- dev: rmlp16g-n 45 / 40, s2 28 / 55, rmlp16g 33 / 62.
- confirm: rmlp16g-n 27 / 53, s2 25 / 57.

**Readings (no decision).**
- The gains repair rmlp16g's loss on dev (+.100*).
- Against canonical s2, dev and confirm are both ties (n.s.). The confirm gain sits in the 16k-64k bucket only.
- Gemma's R6n confirm gain on gsminf (+.233*) does not replicate in size on Qwen.
- Both rmlp16g-n and s2 are well below the source.
- Caveats: n = 60 per set, one seed, gsminf only. The gain docs are the MLP's early-stop docs.
