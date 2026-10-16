# ROUND 4 — Port G2n8 (canonical generic map v2) to Qwen2.5 → 72B (2026-10-16)

Owner: "try it out and parallelize for diff models." Source: reports/1016_canonical_generic_map.md
on lily (G2n8, 1.7B→8B: beats source native on 11/16 evals, generic data only).

## Why we expect this to move the 72B lines (from the G2n8 evidence)
- Our "ν8 hurts" and "steps>160 overfit" findings were conditioned on the FineWeb-only base +
  L1024 FineWeb distill. G2n8 shows ν8 + broad generic-mix base + self-study stage-2 + converged
  early stop is the winning combination (coverage: DevEval K/V R² .31/.15→.53/.39 from the mix).
- LongHealth (our universal collapse bench, "transfer-fails-format") went .540→.675 (tie) on
  their line — the mix contains meetings/multi-speaker data; our failure is likely coverage.
- Target deltas: 3B+anc128 needs +.008 pooled for strict dominance vs 7B native (QuALITY −.066
  is the deficit; G2n8 gained QuALITY +.070). 7B line needs ~+.04 pooled vs 14B native.

## Port decisions (documented defaults, changeable by the integrator with reason)
1. The G2n8 recipe is ONE arm per source (recipe-as-unit; the report says mix+ν8 interact).
   Optional decomposition control (ν4+mix) only if time remains.
2. Qwen2.5 has no thinking mode → ALL self-study rows non-thinking (Qwen2.5 chat template);
   response cap 2,048 tokens (their non-think median was 766; cap cost is small, halves gen).
3. Self-study responses generated ONCE by q25-72B, shared across all source pairs.
   B-side stage-1 captures of the generic-mix pool likewise shared.
4. Decontamination: keep lily's rules AND extend the eval-overlap set to our letters benches
   (quality_d50q10, contractnli_d50q10, longhealth_test, bamboo) via the existing kvt.domain rule.
5. Tokenizer: Qwen2.5/Qwen3 BPE is byte-identical on plain text (tok-gate PASS); token counting
   may use either — verify on 5 pool docs and document.
6. ν8 bands for 28→80 (7B), 36→80 (3B), 48→80 (14B) via the existing relative-depth machinery.

## Workers
- W-INT (integrator → then 7B fit): merge origin/lily into manifold-1015 → branch
  `round4-g2n8`; resolve conflicts (kvt/distill.py: our anchor_tokens/moment/muon vs their
  adapter=full; runconfig; learn); port generic_data/self-study to Qwen2.5 (template,
  non-thinking); CPU tests green both suites; push. THEN: 7B→72B G2n8 fit on deepseek.
- W-DATA (data+generation orchestrator): fetch pinned raw sources NOW (lily code, deepseek 25T
  disk); after round4-g2n8 lands: build generic-mix pool (240×32k) + selfstudy-q25 prompts
  (1,380); run 72B self-study generation sharded: deepseek 2 instances + hannah 1 + nipun 1
  (continuous batching); commit corpus manifest + sha256. Then B-side pool captures (shared).
- W-FIT-3B (hannah, after gen): stage-1 ν8 mix base + stage-2 self-study distill + eval
  (letters n=150→300, ± anchor m128/m1024, ± sink1 at m1024) + dominance verdict vs 7B native.
- W-FIT-7B (deepseek, = integrator phase 2): same, dominance vs 14B native (+anchor m1024+sink1).
- W-FIT-14B (nipun, after gen, if gen finishes early): same at r64, dominance vs 32B native.
- Evals may use yash (quality only, never timing). megha/david/lily: A-side captures, analysis,
  longhealth/bamboo generalization rows for the new arms (the 4-bench claim is the prize).

## Success criteria
- Primary: any G2n8-72B arm strictly dominates a native (pre-registered: 3B line vs 7B native
  — pooled CI>0 at n=300+ AND measured TTFT lower; 7B line vs 14B native).
- Secondary: LongHealth recovery (≥ source-native level) on any line = coverage hypothesis
  confirmed; publishes with the G2n8 story.
- All claims via tools/dominance_stats.py vs the committed full-n native rows.

## Discipline
Round-1/2/3 rules. Results → results/round4-20261016/. Mapper store keys must not collide with
1013-recipe slots (new store_tag family g2n8-*). Hard checkpoint at T+6h; report at T+12h or
when the dominance verdicts land, whichever first.
