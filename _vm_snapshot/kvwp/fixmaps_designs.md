# Designs to cut attention-slot K/V reconstruction error (2026-10-29, main session)

## Facts
- Qwen canonical map shapes:
  - attention slots k and v: 16 layers each, W [7168 → 1024]. The input is 2 source attention layers' k (or v) plus the tok block (embed t, t−1). Total 0.24B params, ~2% of the 10.4B map.
  - DeltaNet slots: input 20480.
- Held-out k NRMSE:
  - canonical ~.47–.49;
  - all 8 source attention layers: .448;
  - source h route (R5): .440.
  - NEEDED ≲ .25–.3 (R2 knee: e = .5 → gsminf .467 vs .167).
- Per-token input changes so far bought ~.03–.05 of the ~.2 needed, so context or nonlinearity is likely required.
- Attention slots are cheap: making them 5x more expensive adds ~10% to the map's cost.

## Designs (principle → mechanism → size → cost)
1. Causal conv over source features (taps t−1, t−2, t−4).
   - Principle: keys encode local context; receivers build it from neighbours, and the t−1 source features carry far more than embed_t_tm1.
   - Mechanism: linear, closed form; stack the taps as extra inputs.
   - Window: 1–4 taps (sweep 1, 2, 4, 8).
   - Cost: +0.24B per full-width tap (~+2.3% of the map). Compressed taps (PCA 512) are negligible.
2. Richer per-token source information (all depths / hidden states, PCA-compressed).
   - Principle: source K/V are a narrow projection made for the source's own queries.
   - Cost: small.
3. Nonlinear per-token MLP on the attention slots (hidden 512–1024), trained on slot MSE.
   - Principle: post-RMSNorm keys are a nonlinear function of the receiver's state.
   - Cost: ~+0.27B total.
4. Content-dependent local mixing: a tiny causal attention or gated conv over the last 8–32 source tokens (256–512 dims), on the attention slots only.
   - Principle: some key features depend on WHICH neighbour matters.
5. Stage-2 objective = slot MSE on the attention slots (+ KL).
   - Principle: slot error is the eval target; KL's gradient vanishes at missed positions and may drift away from native.
   - Cost: zero at inference.
6. Scale fix (renorm / centered gain).
   - Only if measured (regression to the mean flattens attention). Zero cost.

## Ceiling screen first (stage-1 ridge, minutes each; metric = held-out attention-slot k/v NRMSE)
a. Per-token, all source depths (PCA): the floor for any per-token linear map.
b. (a) + conv taps 1, 2, 4, 8: how much the neighbourhood is worth, and the window size.
c. If a and b stall above ~.35: an MLP (3) on the best inputs, trained with (5).
d. Eval (60 items) only for a variant at ≲ .3.
