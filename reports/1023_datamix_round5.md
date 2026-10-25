# Datamix round 5: multi-token binding levers (Qwen3 1.7B -> 8B)

2026-10-23, branch `datamix`, pipeline `configs/pipelines/datamix-8b.toml`. Previous: `reports/1023_datamix_round4.md`.
Base = `sup1k_tok` (round-4 candidate: token-identity features `embed_t_tm1`). Round-4 failure analysis: the mapped
cache lacks context bound across several tokens (vt never follows a reverse hop; mk3 falls back to recent look-alike
lines; cwe repeats words). Round 5 tested two levers aimed at that, each ONE knob vs `sup1k_tok`; the third
(`sup1k_tok_mlp`, mlp stage-2 adapter) was dropped before the queue: its GPU step 0 differed from the base map by 0.8%
(not a clean one-knob contrast).

| arm (one knob vs sup1k_tok) | RULER | Δ RULER vs sup1k_tok | MRCR Δ | ARC Δ | QuALITY Δ | vt | mk3 | s3 |
|---|---|---|---|---|---|---|---|---|
| sup1k_tok (base) | .674 | – | – (.298) | – (.420) | – (.634) | .20 | 0/30 | 22/30 |
| sup1k_tok_r1 (seed replica, noise scale) | .666 | −.009 [−.026,+.008] | −.038 | +.010 | −.004 | .20 | 0/30 | 19/30 |
| sup1k_tokwin (`embed_win` = [E_t, E_t-1, mean E_t-2..5, t-6..13, t-14..29]) | .669 | −.006 [−.029,+.019] | −.036 | +.002 | −.012 | .24 | 0/30 | 20/30 |
| sup1k_tok_attn (+ attention-map KL, W .13, layers 3,7,..,35) | .653 | **−.021 [−.041,−.002]\*** | −.031 | .000 | −.012 | .21 | 0/30 | 17/30 |

Stage 1 alone: `s1_tokwin` .38 vs `s1_tok` .33 vs `s1_nu8` .17 (the window helps the closed-form map, but stage 2
erases the difference). vs sup1k: tokwin +.052\*, attn +.036\* RULER; MRCR +.060\* / +.064\*; ARC −.026 / −.028 (n.s.).

**Verdict: null round.** Both levers fail the critic's kill rules (tokwin: Δ < +.02 and vt ~.20; attn: negative).
Neither removes the token features' short-task cost (ARC / QuALITY). Multi-token binding is not fixed by a bag of
pooled embeddings or by distilling attention maps at layer_every 4.

**Token-feature trade-off, replicated across receivers** (one knob `sup1k_tok` vs `sup1k`; * = 95% CI excludes 0):

| receiver | RULER | MRCR | ARC | QuALITY | LongBench v2 | DevEval | MATH-500 | ZebraLogic |
|---|---|---|---|---|---|---|---|---|
| 8B seed 0 | +.058\* | +.096\* | −.028 | −.002 | −.052 | −.018 | −.034\* | +.010 |
| 8B seed 1 | +.049\* | +.058 | −.018 | −.006 | −.043 | +.004 | −.020 | +.005 |
| 4B | +.069\* | +.026 | −.038\* | −.038\* | +.017 | −.010 | +.018 | +.010 |

So: RULER +.05–.07 and MRCR up on both receivers; a small (~−.015 mean) cost on short / multiple-choice tasks. Not a
clear winner by the "clearly winning" rule — the user's call. `sup1k_tok_copy` (+ copy-dense stage-2 data) adds RULER
(+.107\* vs sup1k) but the extra is almost all RULER's UUID tasks (ties without them) and MRCR does not improve over
`sup1k_tok`; whether the copy family counts as generic data is also the user's call. No final_plots were changed.

Engineering notes from the round: GPU smokes passed functionally for both levers (tokwin: eval path exact, pieces
within the token-free map's own noise; attn: 30 GiB peak at 8k, 7.2 s/step); the attention-map path was fixed to run
at all (it crashed on packed batches and needed ~140 GB extra at 8k, now ~23 GB); embed_win moments are 47 GB fp64
(run with moments_checkpoint_docs = 1000 and stats/resume on /dev/shm).

![candidates by length](figures/1023_datamix/datamix_candidates_by_length.png)

`figures/1023_datamix/datamix_candidates_by_length.png`: RULER by category x length and MRCR by bin for sup1k,
sup1k_tok, sup1k_tok_copy vs both natives (bands = 95% bootstrap CI). `figures/1023_datamix/qwen1.7b-8b-datamix-full.png`:
the pipeline's bar plot over every datamix arm.
