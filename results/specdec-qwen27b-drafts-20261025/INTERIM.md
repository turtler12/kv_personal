# Specdec Qwen3.8-27B -> Qwen3.5-0.8B/2B: interim checkpoint (2026-10-25 ~20:20 PDT)

Campaign: `campaign/SPECDEC_QWEN38_27B_TO_QWEN35_0P8B_SWEEP.md`. Fleet: deepseek_host 8x,
hannah 4x, nipun 4x, megha 2x, lily 2x H100 (the `qwen 3.5 2->9` box untouched).
All numbers: BF16, greedy verification, max_new 128 (gates 64), committed tokens always
native-27B. Reference PyTorch DeltaNet kernels (no fla) unless noted; TPS is therefore a
lower bound and arms are compared within equal kernels.

## Stage-1 mapper artifacts (deepseek_host ~/specdec_kv/artifacts)

- `specdec-27b-to-0p8b-s1.safetensors` digest ab1947556567786f...
- `specdec-27b-to-2b-s1.safetensors` digest e7cbadc8367f87ef...
- 96 generic-mix FineWeb docs x 4096 tokens, snapshot stride 512, joint attention fit
  (4->2 KV heads), same-phase DeltaNet bands, ridge alpha default.

## Gate screens (ARC-Challenge, k=4, 20 samples, max_new 64)

| draft | arm | mean acceptance | median TPS | draft setup ms |
|---|---|---:|---:|---:|
| 0.8B | N (native draft) | 0.37 | 8.1 | 66 |
| 0.8B | M-s1 (mapped) | 0.26 | 7.2 | 10 |
| 2B | N | 0.44 | 9.2 | 66 |
| 2B | M-s1 | 0.30 | 7.6 | 10 |

Stage-1-only mapped drafts are BELOW native acceptance, replicating the Ultravox
70B->8B ridge result on a clean same-family text pair. The mapped cache is ~6x cheaper
to build than the draft's own prefill (10 vs 66 ms at ~100-token prompts).
Stage-2 verifier-teacher distillation (the pre-registered fix) is training now.

## Baseline lane summaries (V + N arms, 100 samples each, k=2/4/8)

ARC-Challenge (hannah, n=80-85 at snapshot):
- 0.8B: N acc 0.55/0.42/0.26 at k=2/4/8; V 14.1 tps vs N best 8.7
- 2B: N acc 0.62/0.48/0.32; V 13.5 tps vs N best 9.3

HellaSwag / LogiQA2 (nipun, 0.8B, n=100):
- HellaSwag N acc 0.68/0.54/0.38; LogiQA2 N acc 0.67/0.53/0.38
- V ~16.9 tps; spec arms slower at these short contexts under reference kernels
  (k-token verify forward is compute-heavy relative to 128-token greedy decode).

Notable: conventional N spec does NOT beat native 27B TPS here yet; the Ultravox
campaign only won 1.28x at k=8 with optimized kernels. With `flash-linear-attention`
now installed on deepseek/hannah/nipun, final lanes will re-measure.

Exactness: `exact_vs_native` 0.40-0.65 per lane is the known k-token batch-shape
numerics tie-flip (native-vs-native probe on deepseek was 3/3 stable); committed tokens
remain verifier-greedy by construction.

## Running

- Stage-2 `--teacher source` (verifier-agreement KL, rank-16 residual, receiver-policy
  mixed corpus, early stop on heldout KL): 0.8B on ds cuda:2/3, 2B on ds cuda:4/5.
- Lanes: PIQA 0.8B + HellaSwag-2B mapped arms (ds), LogiQA2-2B (megha), PIQA-2B (lily).

## Cost-ratio reality check (2026-10-25 ~21:10 PDT)

Measured batch-1 greedy decode on H100 (fla kernels, warm): 0.8B draft 21.8 TPS,
27B verifier ~16 TPS. The effective cost ratio is ~0.75, not the ~0.03
weight-proportional estimate in the plan: single-token hybrid decode at batch 1 is
launch/overhead-bound, not weight-bandwidth-bound, so small drafts barely decode
faster than the verifier in this harness. Consequences:

1. Conventional (N) spec cannot beat native-27B TPS in this single-sequence
   HF-transformers harness at short context; none of the k=2/4/8 lanes did.
2. The TPS case for drafting needs either batched/compiled serving kernels
   (vLLM-style) or long contexts where verifier TTFT dominates - the mapped-cache
   TTFT advantage (draft setup 10 ms vs 66 ms prefill at short prompts) scales with
   context length and stays valid.
3. The acceptance question (does verifier-cache transfer beat native drafting?)
   is unaffected and remains the campaign's primary measurement.
