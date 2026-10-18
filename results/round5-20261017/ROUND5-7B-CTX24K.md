# ROUND 5 — W-7B6: ctx24k arm (q25-7B → q25-72B, G2n8 + XL corpus) — VACUOUS, closed analytically (2026-10-18)

Owner: W-7B6 (piglet). Branch: round4-g2n8. Host: deepseek (8×H100, idle at claim), checkout `~/kv_r4data` @ adefaace.
Hypothesis (coordinator-authorized, NEW after the XL data-scaling null): the 7B line's remaining −.057 QuALITY gap
vs 14B native is long-range cache use, and distill context 12,288 → 24,576
(`sweeps/1018_g2n8_7b_xl_ctx24k.json`, store g2n8-7b-b1ac092f) is the knob that teaches it.

## Verdict: the arm is VACUOUS — the knob is a provable NO-OP on this corpus. No full fit was run.

**The ctx-capacity hypothesis was not falsified; it was never testable with this corpus.** The full
fit + eval chain was skipped because the trained artifact could not differ from the XL arm's.

### Why (analytic)

`learned.context_len` flows to `DistillConfig.distill_seq_len` → `distill_docs(max_len=...)`
(kvt/reasoning_corpus.py), where it is only a **doc-length cap**: prompts longer than
`max_len − cont_len` are *skipped*, kept docs are prompt + response capped at `cont_len` 2,048.
It does not pack, concatenate, or lengthen anything.

The XL corpus (`reasoning:generic-selfstudy-q25-xl`, rev 9052ec40) was *generated* with prompt cap
**8,192 tokens** (`kvt/generic_data.py` `MAX_PROMPT`, context chunk cap 7,500). Longest doc in the
fit set: **9,578 tokens** — already under the 12,288 cap. Raising the cap to 24,576 admits zero
new docs and zero new tokens.

Verified directly on deepseek: `distill_docs` for `1018_g2n8_7b_xl.json` vs
`1018_g2n8_7b_xl_ctx24k.json` returns **byte-identical doc sets** (sha256 over train + heldout
docs + supervised lengths: `eccbfba26292aa86` for both; n = 5,120 + 400).

### Empirical closure (cheap, on the staged 5-GPU layout)

8+2-doc, 4-step fit pair at ctx 12,288 vs 24,576 (seed 0, `KVT_SHARD=q25-72B=cuda:0,1,2,3`,
train cuda:4, `KVT_STAGE1_MOMENTS=force` — stage-1 base cache HIT `d00d0fd229ae7680` in every fit),
plus a same-config 12k rerun as the nondeterminism control:

| comparison | differing tensors | max abs diff |
|---|---|---|
| 12k vs 24k | 1280/3840 | **2.4e-4** |
| 12k vs 12k rerun (control) | 1280/3840 | **3.1e-4** |

The 12k-vs-24k difference is *smaller than same-config rerun noise* (cuDNN/matmul
nondeterminism in the 1280 trained low-rank tensors; the 2560 frozen base tensors are
bit-identical). Identical supervised tokens (6,007), near-identical heldout KL
(1.4691 / 1.4679 / control 1.4531). **The context knob has no effect beyond GPU numeric noise.**

Raw: `raw/7b-ctx24k/` (vacuity_evidence.json, fit-pair + control logs, 4 selection records).
Smoke mappers were removed from the store (archived at deepseek `~/smoke-artifacts/`) so no
vacuous artifact can be mistaken for a real arm.

### Memory note (for a future real ctx24k arm)

ROUND5-7B.md's 72.2 GiB train-device projection never materializes with this corpus (docs ≤ 9.6k
tokens; smoke peak alloc 21.7 GiB). The 5-GPU shard plan is only needed once the *data* actually
reaches ~24k tokens.

### What a real test of the long-range hypothesis needs

The binding constraint is the **corpus**, not the config: stage-2 docs must themselves exceed
12,288 tokens. Options, in increasing cost:
1. `longalign` corpus (zai-org/LongAlign-10k, 8k–64k-token docs, already registered in
   kvt/reasoning_corpus.py) with `max_prefix` ≈ 22,528 — no generation needed, but it changes
   corpus + ctx at once (two knobs; still a clean test of "long docs help" as a bundle);
2. regenerate the XL self-study corpus with `MAX_PROMPT`/`CONTEXT_TOKENS` raised to ~22k/21k
   (one knob vs XL, but needs a fresh 72B response-generation pass).

Deciding between these (or accepting closure) is a coordinator call; the line's decision rule
("flat → close") is hereby satisfied in its strongest form — Δ is not just flat but *provably zero*.

**Bottom line: the 7B line remains closed per ROUND5-7B.md (parity at 1.17× TTFT, data-scaling
null), and the ctx24k arm closes at ~15 min of GPU time instead of ~8 h, with the hypothesis
untested rather than falsified — it needs a long-document corpus to be testable at all.**
