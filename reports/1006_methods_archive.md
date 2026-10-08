# Archive: new-method experiments (Phase B), stopped 2026-10-08 07:00 UTC

**Status:** stopped by the user ("GIVE UP on methods"). No per-layer objective clearly beat KVLingo, and
under the "winning = clearly winning" rule every variant counts as **basically KVLingo**. The one lever that
did move long-range retrieval, distillation context length (1k → 4k → 8k: 32k needle .62 → .80 → .90, QA tied),
is a training-data knob, not a new loss. It stays in the scaling work (`reports/1006_hetero_kvlingo.md`).

Full chronology and the per-run notes are in `scratchpads/1006_scratchpad.md` (Phase B entries, 00:00–06:40 UTC).

## Setup (all 1.7B→8B)
- **Baseline `kv_r16_d500_v2@fineweb-16k-s16`:**
  - KVLingo relative-depth ridge base on 50 × 16k docs (stride 16);
  - a rank-16 adapter distilled by final-logit forward KL over a 128-token continuation;
  - 500 docs × 1k, 400 steps.
- **Each variant changes only the training target.** Base, adapter, docs, steps and checkpoint selection are
  the same; selection uses the pure held-out final KL for every variant.
- Code: `kvt/distill.py` (`PerLayerCapture`, `DistillConfig.loss_*`), `kvt/rwridge.py`. Config grammar:
  `tools/sweep1006.py parse()`.

| tag | training target |
|---|---|
| `_ao1` | + attention output (what attention adds to the residual stream), relative MSE, all layers |
| `_k0_ao1` | attention output only, **no final KL** (the user's original idea) |
| `_ao1_e4` | + attention output every 4th layer |
| `_am1_e4` | + attention-map KL every 4th layer (eager attention) |
| `_hs10_e4` | + hidden-state relative MSE every 4th layer (weight 10 ≈ KL scale) |
| `_k0_{ao1,am1,hs10}_e4` | the same, no final KL |
| `rwridge16k_s16` | closed form: ridge weighted by the target's long-range attention mass (vs `ridge16k_s16`) |

## Results vs the KVLingo baseline (paired; Δ = variant − baseline)
| method | needle acc (32k) / Δlog p | HellaSwag Δ | LongHealth Δ | ContractNLI Δ | held-out KL |
|---|---|---|---|---|---|
| baseline final KL | .906 (.70) | — | — | — | .138 |
| `ao1` | .919 (.75) / +.035 n.s. | −.008 | −.003 | +.006 | .131 |
| `k0_ao1` (no KL) | .875 (.60) / **−.074 [−.13,−.03]** | −.008 | +.018 n.s. | +.022 n.s. | .170 |
| `ao1_e4` | .919 (.75) / +.009 | −.002 | −.005 | +.018 | .138 |
| `am1_e4` | .881 (.62) / −.057 n.s. | −.002 | −.010 | +.008 | .147 |
| `hs10_e4` | .919 (.75) / **+.062 [+.02,+.11]** | +.006 n.s. | +.030 [+.00,+.06] (Holm n.s.) | +.022 n.s. | .134 |

**Reading:**
- `hs10_e4` was the strongest candidate: every sign positive, and needle log p significant. But needle accuracy is
  n.s. and LongHealth is n.s. after Holm, so it is not a clear win.
- Dropping the final KL (`k0_ao1`) hurts needle.

## Never finished (removed from the RunPod queue, 07:00 UTC)
- **`k0_ao1_e4`:** fit done (held-out KL .1663 @299, incl. the layer term); its needle eval ran on Lambda at
  06:31 UTC. The LongHealth/ContractNLI/HellaSwag evals were removed.
- **`k0_am1_e4`:** fit killed mid-run (rc 143); its evals were removed.
- **`k0_hs10_e4`:** fit and evals removed.
- **`rwridge16k_s16`:** fit and evals removed. Code is validated (CPU test plus float64 re-solve fix); never run at scale.
- **Earlier cancellations:** `ao1` / `k0_ao1` on the 200-doc base (00:50 UTC), cancelled as "ties are KVLingo".

Removed job ids, for re-queueing (`tools/sweep1006.py jobs <cfg> --pair 1.7B-8B --what fit,n2,long_longhealth,long_contractnli,short_hellaswag`):
`kv_r16_d500_v2_k0_ao1_e4@fineweb-16k-s16` (evals), `kv_r16_d500_v2_k0_am1_e4@fineweb-16k-s16`,
`kv_r16_d500_v2_k0_hs10_e4@fineweb-16k-s16`, `rwridge16k_s16`.
