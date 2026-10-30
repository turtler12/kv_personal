# Fixing the maps in the retrieval layers (Qwen3.8-27B, Gemma-4-31B)

2026-10-30, branch `fixmaps` (= `improve` + `fixmaps-qwen` @ 8d783aa5 + `fixmaps-gemma` @ a5fd2f9e). There were two
tracks on the b300, one knob per round: Qwen ran 6 rounds and Gemma 7 (about 19-20 GPU h in total: Qwen ~9, Gemma
~10, summed from the per-round logs). Per-round detail (held-fixed lists, deviations, artifacts) is in
`reports/1029_fix_maps_qwen_log.md` and `reports/1029_fix_maps_gemma_log.md`. This report gives measured results
only; the go/no-go calls are the user's.

**Training is generic; gains are measured on specific evals.** Every fitted map parameter in these rounds came from
the pair's canonical generic pools: the stage-1 DocSet `generic-mix-v4-<pair>` (200 train / 32 select docs) or the
stage-2 generic self-study prompts. One exception: the global factor 1.25 inside the Gemma R4 / R6 `k_g` gains was
picked as the best of three taus (1.25 / 1.5 / 2.0) on the docmath screen-20 items, i.e. on the eval, not on held-out
generic val loss. The per-layer RMS ratios in R6 are generic. The benchmarks (gsminf, docmath, longreason) are
otherwise only where the effect is measured. A gain that shows on one specific eval is the expected form of a result,
not a defect. The R5 in-domain fits were killed before any eval; their NRMSE appears only as a diagnostic footnote in
each log.

**Protocol.** reason4: thinking on, budget_first 16384, no retry, seed 0, loop stop. Each eval used 60 screen-20 items
(20 per bucket: 0-16k / 16k-64k / 64k+). CIs are paired 95% bootstraps over items (10,000 resamples). `*` marks a CI
that excludes 0, and n.s. means a tie. WIN = new - control >= +.10 with the CI lower bound > 0. No baseline was rerun:
every arm is compared with existing rows on the same items. "at 16k" counts rows that reach 16,384 tokens without a
loop stop; "loop" counts loop stops (the two are disjoint; the Qwen R5g log's analyzer had counted one row that
loop-stopped at token 16,384 in both). Two HF reference rows were decoded on an H200, all other HF and vLLM rows on
the B300: Qwen natkv 5466acbe3e36d7f6 and Gemma natg dcfba7d3da504962 (same engine and protocol, different GPU).
Fit caveat: both R1 stage-2 fits (Qwen aout16, Gemma aoutg) were finalized early by an external stop (Qwen at step
201, patience 2 of 4; Gemma at step 165, past canonical's best held-out KL).

## Qwen3.5-4B -> Qwen3.8-27B: gsminf@on, HF engine

Reference rows on the same 60 items:
- canonical s2 `sup1k_s2_tok`: .167 (cf78246b4417fa90); at 16k 55%, loop 28%
- stage-1-only map: .000
- oracle native k+v on the 16 attention layers (s1 base): .617 (5466acbe3e36d7f6); at 16k 38%, loop 0%
- source: .600 (de7445c717bb118f; presence_penalty 1.5, per the card)

| R | knob (16 full-attention layers 3..63 only) | deployable | gsminf | vs s2 | at 16k / loop |
|---|---|---|---|---|---|
| 1 | stage 2 + `attn_out` term (`sup1k_s2_tok_aout16`) | yes | .067 | -.100 [-.217, +.017] | 47 / 47 |
| 2 | oracle: k,v = native + e(mapped - native), e = .5 | no | **.467** | **+.300 [+.167, +.433]\*** | 52 / 2 |
| 2 | same, e = .75 | no | .217 | +.050 [-.083, +.183] | 62 / 17 |
| 3 | oracle: native norm, mapped direction (`norm_c`, k+v) | no | .050 | -.117 [-.233, .000] | 58 / 33 |
| 3 | oracle: native direction, mapped norm (`dir_c`, k+v) | no | .183 | +.017 [-.100, +.133] | 80 / 2 |
| 4 | k x tau, tau = 1.25 | yes | .033 | -.133 [-.233, -.033]\* | 67 / 30 |
| 4 | k x tau, tau = 1.5 | yes | .000 | -.167 [-.267, -.083]\* | 2 / 98 |
| 5 | generic residual MLP on the 32 k/v slots, pure MSE (`rmlp16g`) | yes | .017 | -.150 [-.250, -.067]\* | 62 / 33 |
| 5 | generic linear ridge refit, same rows (`rlin16g`) | yes | .000 | -.167 [-.267, -.083]\* | 52 / 43 |
| 6 | generic-calibrated centered per-head k gain (`kcg16`) | yes | .050 | -.117 [-.233, .000] | 52 / 40 |

What the Qwen rounds show:
- **No deployable change beat s2.** Of the six deployable arms, four lost significantly (tau 1.25, tau 1.5, rmlp16g,
  rlin16g) and two tied with a negative point estimate (aout16, kcg16).
- **Precision on k and v together is the lever.**
  - Halving the attention-slot error (e = .5, on s2) recovers most of the oracle and ties the source (-.133 [-.283,
    +.017]). The oracle endpoint (.617) sits on the s1 base; there is no s2-base e = 0 row, so the e = .5 vs oracle
    gap (-.150*) crosses stages.
  - A 25% cut (e = .75) does nothing.
  - Native norm alone or native direction alone (R3) does not recover retrieval. dir_c restores the attention
    ranking (top-32 overlap .21 -> .60) but leaves 80% of rows at the 16k cap.
- **Post-hoc rescaling never helps.** tau 1.25 and tau 1.5 lose significantly; norm_c and kcg16 tie (n.s., negative
  point estimates, upper bound at .000). Sharpening keys whose ranking is wrong (top-32 overlap with native is .21)
  makes copy loops more likely.
- **Pure-MSE refits on top of s2 erase s2's gain**, even though they lower realized NRMSE (K, layers 31-55: s2 .784,
  MLP .755, linear .766). The knee is about .40 (e = .5). Stage 2's KL moved these slots away from the MSE optimum,
  and that is where s2's .167 comes from.
- **Held-out generic NRMSE understates the eval-time error.** Realized K NRMSE on the gsminf prompts is .74-.82 in
  layers 31-63, against .43-.55 on held-out generic docs.

## Gemma-4-E4B -> Gemma-4-31B: docmath@on

Reference rows on the same 60 items:
- canonical, vLLM: .117 (1990f8c611b643f6); loop 8%
- canonical, HF: .133 (b7c38ff9e25b7dc6). HF minus vLLM is +.017 [-.050, +.100], so there is no engine bug.
- oracle native k_g on the 10 global layers, HF: .450 (dcfba7d3da504962)
- receiver: .450 (vLLM)
- source: .367 (HF)

| R | knob (10 global layers 5..59, slot k_g) | engine | deployable | docmath | vs control | at 16k / loop |
|---|---|---|---|---|---|---|
| 1 | stage 2 + `attn_out` term (`..._aoutg`) | vLLM | yes | .100 | -.017 [-.100, +.067] vs canon | 2 / 3 |
| 2 | oracle: k_g = mapped + a(native - mapped), a = .5 / .75 | HF | no | .450 / .450 | +.317\* vs HF canon (a = .5) | 0 / 0 |
| 3 | oracle: native direction, mapped norm (`dir`) | HF | no | .400 | +.267 [+.167, +.383]\* vs HF canon | 0 / 0 |
| 3 | oracle-path k_g x 1.5 | HF | (yes) | .233 | +.100 [+.033, +.183]\* vs HF canon | 0 / 0 |
| 4 | map-side k_g x 1.25 | vLLM | yes | .317 | +.200 [+.100, +.317]\* vs canon | 0 / 5 |
| 4 | map-side k_g x 1.5 / x 2.0 | vLLM | yes | .250 / .017 | +.133 [+.017, +.250]\* / -.100 [-.183, -.033]\* | 0 / 5, 0 / 7 |
| 5 | generic residual MLP overlay on k_g (`kgmlp_generic`) | vLLM | yes | .117 | +.000 [-.100, +.083] vs canon | 0 / 5 |
| 6 | R5 overlay x per-layer gain matched to x1.25's key RMS | vLLM | yes | **.417** | **+.100 [+.017, +.200]\* vs x1.25**; +.300 [+.183, +.417]\* vs canon | 0 / 0 |

R6 per-layer gains: L5-L59 = 1.264, 1.307, 1.276, 1.312, 1.338, 1.468, 1.372, 1.668, 1.542, 1.783. Each is
1.25 x RMS(canonical) / RMS(overlay). The RMS ratio was measured on the 32 generic select docs before any R6 eval row
existed. The 1.25 is R4's best tau on these same 60 screen items.

**R7, replication of the R6 map** (unchanged and untuned; fresh rows, vLLM):

| eval | items | R6 | canonical | R6 - canonical | won / lost |
|---|---|---|---|---|---|
| docmath@on | 60 disjoint (items 21-40 per bucket of the same walk) | .383 | .267 | +.117 [+.000, +.250] n.s. | 11 / 4 |
| longreason@on | screen-20 (60) | .767 | .750 | +.017 [-.083, +.117] | 5 / 4 |

On docmath, R6 scored .417 on the screen items and .383 on the fresh ones. The canonical map scored .117 on the screen
items and .267 on the fresh ones, so the screen items were unusually hard for it. On longreason both arms are near
ceiling below 64k. x1.25 alone was not rerun on the fresh items.

What the Gemma rounds show:
- **k_g precision is the lever, and the knee comes early.** Halving the error (a = .5, realized relative error .85 ->
  .43) already matches native k_g (.450).
- **Direction carries most of it; scale is a real second lever.**
  - Native direction (`dir`, HF) scores .400. On the same engine it beats the uniform x1.5 gain by +.167*.
  - A uniform gain of 1.25 with no native information scores .317* (vLLM). The response is an inverted U with
    collapse at x2. (dir .400 and x1.25 .317 come from different engines; only the HF dir vs x1.5 contrast is
    same-engine.)
  - The MSE-fit overlay improves direction (centered cosine .57 -> .71) but shrinks the keys (RMS ratio .95 -> .80),
    and the two effects cancel (R5). With the scale restored, the direction gain shows on the screen items (R6 vs
    x1.25: +.100, exactly at the bar). That contrast was not repeated on the fresh items.
- **attn_out is the wrong target.** R1 cut attention-output error by 41% with no eval change. The aoutg map's k_g is
  no closer to native (.818 vs .849).

## Proxies
- Next-token KL moved against the eval in Qwen R1 (KL -47%, gsminf -.100 n.s.) and Qwen R4 (tau 1.25 lowers KL,
  gsminf -.133*). In Qwen R2 it moved the right way but barely (-4% / -19%) while gsminf nearly tripled. In Gemma R1
  KL stayed level (.341 vs .333) and docmath tied, so KL was blind there rather than wrong.
- Attention-output error and top-k overlap misranked arms on both pairs.
- Gemma's mass on native top-8 tracked the R3 arms but overstated the benefit of extra scale (R4).
- Only the eval decides.

## Best change per pair and readiness for a full reason4 rerun
- **Gemma: R6 map** = canonical `sup1k_tad_nu4_p128_tok` + generic overlay `kgmlp_generic` (sha 71ede71e79751c4a) +
  the 10 per-layer k_g gains (arm `map:sup1k_tad_nu4_p128_tok+kgmlp@71ede71e*k_g@xLd14151`).
  - Evidence: on the screen docmath items it is the best deployable arm (.417). It is also the only deployable arm
    that beats x1.25 (+.100 [+.017, +.200]*, exactly at the bar). It is not the only deployable WIN: R4's map-side
    x1.25 (+.200*) and x1.5 (+.133*) also clear the bar vs canonical on vLLM, and HF x1.5 sits at it (+.100*). On
    fresh docmath R6 leads canonical by +.117 [+.000, +.250]. That is n.s. and so a tie by the protocol: the WIN has
    not replicated. On longreason it ties.
  - Mechanically ready: it runs on the vLLM fast path (injection verified) through a JobConfig like
    `configs/pipelines/fixg-r7-rep-docmath.toml`, with `map_overlay` + `map_gain_slots` + `map_gain_layers`.
  - Open points:
    - The overlay lives only at `b300:/root/kvt/overlays/gemma-4-e4b__gemma-4-31b/kgmlp_generic.safetensors`, not on
      /workspace.
    - The gains are a job knob, not folded into one artifact.
    - The MLP adds 12.8% to the map's MACs.
    - The 1.25 factor inside the gains was chosen as the best of three taus on the screen docmath items.
  - A reason4 rerun is the multi-eval check that R7 started.
- **Qwen: none.** The best deployable map is still canonical s2 (.167). Nothing is ready for a reason4 rerun.

## Next experiments (candidates, one knob each)
Gemma:
1. A reason4 run of the R6 map vs canonical on vLLM: screen n = 100, or full if the user asks.
2. x1.25 alone on the fresh docmath items. This separates the overlay's direction gain from the gain itself.
3. The generic linear refit plus the same RMS-matched gain. The linear refit matched the MLP to within about 1% NRMSE,
   so this tests whether the +12.8% MACs is needed.
4. Fold the per-layer gains into the overlay to make one generic artifact.

Qwen:
1. Slot-MSE inside stage 2 alongside KL (`sup1k_s2_tok_kvmse16`, already on the branch, never evaluated). This is the
   joint-training form that R5 and R6 point to.
2. Partial Recolor (S^alpha) on the attention k/v slots, then the canonical stage-2 KL.
3. Context-tap stage-1 fits (origin/fixmaps-conv) on the 32 attention slots under the canonical stage 2. Gate first on
   realized NRMSE toward the ~.40 knee.
4. Longer generic retrieval-like docs for the 32 slots, to attack the generic-vs-eval-prompt error gap (1.4-1.7x).

## Merge notes
- `fixmaps` keeps both tracks' experiment-only oracle families:
  - fixq: `oracle_blend` / `oracle_swap` -> `ArmId.native_blend` / `native_swap`
  - fixg: `oracle_mix` / `oracle_op` -> `native_mix` / `native_op`
  - shared: `oracle_tau` / `native_tau`
  - also kept: the map-side `map_gain`, `map_gain_layers` and `map_overlay`, and the earlier `rerun_tag`.
- One family per arm is enforced.
- Checks:
  - Every existing result key of both tracks is unchanged.
  - `tests/evals/test_oracle_native_keys.py`, `tests/maps/test_recon_mlp.py` and `tests/stage2/test_losses.py` pass
    on the pod (CPU).
  - Every `configs/pipelines/fix[gq]-*.toml` loads.
- The merged code has not been GPU-smoked; each branch was smoked separately.
