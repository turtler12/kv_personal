# ROUND 5 — Data/context scaling ∝ mapper size (2026-10-17)

Owner hypothesis: bigger sources ⇒ bigger mappers (ν8: 3B 336M, 7B 671M, 14B 1.34B params)
⇒ need more data/context. Round-4 trained all lines on the SAME 1,380-prompt corpus:
tokens-per-mapper-param falls 4× from 3B (.0029) to 14B (.0007) — and 14B is where G2n8
regressed with the underfit signature (best KL .1009, worst evals .587). Supporting evidence:
lily G4n16s65 (ν16 base only won at 65M base tokens); generic_data.py's unused 80% scaling
stream side; stage-1 rows/feature: 3B 200 vs 14B 50.

## Arms (one knob = total stage-2 data ×4; secondary knob = distill context, separately)

- W-DATA5: build selfstudy-q25-XL = 5,520 prompts (4×1,380; same five families, scaling-
  stream side so ZERO overlap with the round-4 corpus or pool; same decontam; cap 2048) +
  72B generation (4 vLLM shards ≈ 40 min) + extended base pool (200→600 docs × 32k from the
  stream side) for a stage-1 data arm. Manifests with per-row seeds.
- W-14B5 (nipun): r64 + XL corpus (1018_g2n8_14b_r64_xl). The data-starved line; primary
  beneficiary. If pooled ≥ .77: n=300 + dominance vs 32B native (.794). Secondary (only if
  XL lands ≥ old champion .740): stage-1 base600 arm (one knob on top).
- W-7B5 (deepseek): rank16 + XL corpus (1018_g2n8_7b_xl). Chasing strict dominance vs 14B
  native: residual is −.050 QuALITY; more data is the strongest remaining lever. Secondary
  arm if XL helps: distill context 12,288→24,576 (ctx knob, memory check first).
- W-3B5 (hannah): rank16 + XL (1018_g2n8_3b_xl) — defends/extends the strict-dominance
  claim (m128+sink1 re-eval + n=300) and doubles as the scaling-law third point.
- Eval protocol, gates, sink1-mandatory, anchor points: identical to round 4 per line.
  Deliverable per line: Δ(XL − round-4 arm) with CI + the 3-point data-scaling read
  (does Δ grow with mapper size? that's the publishable curve).

GPUs: all idle (deepseek 8×, hannah 4×, nipun 4×, yash A100 quality-only). lily still down.
Results → results/round5-20261017/. Hard checkpoint T+5h.
