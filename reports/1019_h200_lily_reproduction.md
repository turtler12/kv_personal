# 1019: H200 reproduction of Lily's canonical 1.7B → 8B map

## Decision

The deployed `G2n8-sup1k` artifact is the correct canonical mapper. On one H200, the repository-native evaluator reproduces Lily's complete reasoning-off table exactly at the published three-decimal precision: **24/24 source, mapped, and target cells match**.

The earlier service-format quality pilot was not comparable because it used chat formatting, smaller samples, and full-prompt transfer. No mapper retraining or replacement is justified by that pilot.

## Identity

- Source: Qwen3-1.7B revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`
- Target: Qwen3-8B revision `b968826d9c46dd6066d109eabc6255188de91218`
- Mapper: `G2n8-sup1k`, recipe `rc-8660e1807241`
- Semantic mapper digest: `b77057a5a59c88db85b6858d0fd77fdea9fcf667b292248e63742399beaa215a`
- Hardware: one NVIDIA H200

## Exact Lily protocol exercised

- Short QA: HellaSwag, PIQA, ARC-Challenge, `--option-format text --examples 500`.
- Long QA: QuALITY, ContractNLI, BAMBOO PaperQA, LongHealth, LongBench v2, `--option-format letters --transfer-split ctx --examples 500`.
- Full available counts are retained: 500, 500, 84, 200, and 97 for the five long benchmarks.
- Arms: native 1.7B, canonical mapped 1.7B → 8B, and native 8B.
- The live OpenAI-compatible service remained loaded and healthy throughout the evaluation.

## Result

See `results/lily-reproduction-qwen3-1p7b-to-8b-h200-20261019/README.md` and `comparison.json`. All eight benchmark scores and all three arms match Lily's canonical table after applying the table's three-decimal reporting precision.

## Training policy going forward

All new generic-map training must start from the pinned `run-config.json` in the result directory and preserve Lily's controls:

1. Stage 1 uses the disjoint generic-mix corpus, 200 × 32,768-token documents, stride 16, relative-depth `nu=8`, uncentered ridge, and λ=0.01.
2. Stage 2 uses the receiver's own answers on the pinned 1,380 generic-selfstudy prompts, with 1,280 training and 100 held-out prompts.
3. Train a rank-16 residual with forward KL, effective batch 8, constant 3e-4 learning rate, 5% warmup, gradient clipping 1.0, and seed 0.
4. Cap supervised continuations at 1,024 tokens and early-stop on held-out KL every five steps with patience four.
5. Select changes using held-out generic KL and generic drift before opening benchmark scores. Do not select directly on the eight public quality benchmarks.
6. Run the exact evaluator in this report for every selected candidate, then run Lily's reasoning-on and generation suites before promoting an artifact.

## Remaining training blocker

The H200 currently has the canonical mapper, model weights, evaluator, and benchmark data, but not the pinned training inputs. The two final corpora are absent, and rebuilding them also requires the pinned FineWeb-long pool `rows250k-2250k.jsonl` plus the two seed-0 AM-Qwen3 corpora declared in `kvt/generic_data.py`; those three prerequisite files are also absent. Lily's former receiver-study pod no longer accepts connections, the inputs are not present in the local macOS file index, and the provided Drive folder exposes mapper safetensors but none of these five training files.

A byte-for-byte retraining replicate was therefore not started. Do not run `kvt.generic_data fetch` blindly on this 30 GB pod: it downloads multiple pinned raw shards but still cannot finish without those volume-only prerequisite files. Recover the five pinned files from the original persistent volume or backup, verify the documented SHA-256 values, then run the committed `run-config.json`. The existing canonical artifact already passes the stronger end-to-end acceptance check by reproducing all 24 published quality cells.
