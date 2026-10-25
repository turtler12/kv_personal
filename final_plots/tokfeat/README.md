# final_plots/tokfeat — winner recipe `sup1k_tok` SIDE BY SIDE with `sup1k` (2026-10-23)

The old recipe's plots in `final_plots/*.png` and `final_plots/longctx/` are unchanged and stay canonical until the user
decides. `sup1k_tok` = `sup1k` + stage-1 token-identity features (`stage1.token_features = "embed_t_tm1"`: the source's
input embeddings of token t and t-1 appended to every reldepth-ridge design; no receiver forward pass). One knob per
pair; same docs, nu 8, stage 2 (rank-16 KL adapter on v1 self-study answers), seed 0.

* `qwen3-1.7b_ladder.png` — screen8 (ARC, MATH-500, ZebraLogic@on, QuALITY, LongBench v2, DevEval, RULER by category,
  MRCR) for Qwen3-1.7B -> 4B / 8B / 14B, sup1k (light) vs sup1k_tok (medium) vs natives.
* `qwen3-1.7b_qwen3-{4b,8b,14b}.png` — the same per pair; `*_by-length.png` — score vs prefill length per eval.

Source: `configs/pipelines/archive/tokfeat-ladder.toml` (runs/tokfeat-ladder/plots/). Paired deltas sup1k_tok - sup1k
(* = 95% CI excludes 0): RULER +.069* (4B) / +.058* and +.049* (8B, two seeds) / +.056* (14B); MRCR +.026 / +.096*,
+.058 / +.046; short tasks small and mostly n.s. (screen6 mean about -.01 to -.02; ARC / QuALITY -.038* at 4B).
Multi-hop (RULER variable tracking) stays ~.20 for every map. Details: reports/1023_datamix_round4.md, round5.md.
