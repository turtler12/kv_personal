# Llama-to-Qwen scaling and prefill optimization results

All requested experiments completed and were independently validated. The best
optimization reduced translation latency, but no tested translated path beat
native Qwen prefill. These results measure synthetic box-color recall, not
general-language capability.

- Original Llama 3.1 8B → Qwen3 14B: 726/768 correct (94.5%), native 768/768.
  At 1K tokens: translated 102.07 ms, native 66.16 ms. The original quality-gap
  gate failed at 512 and 1K.
- Original Llama 3.1 8B → Qwen3 32B: 705/768 correct (91.8%), native 767/768.
  At 1K tokens: translated 150.49 ms, native 146.72 ms. The quality-gap gate
  failed at every tested length.
- Optimized serial 14B translation: selected BF16 mapper, overlapped CPU
  metadata preparation and batched cache construction. On the fresh test,
  original and optimized translation both scored 446/448; native scored 448/448.
  At 4K: optimized 249.08 ms, original translation 327.85 ms, native 244.39 ms.
  This is a 24.0% reduction between translation medians, but a paired 1.9%
  overhead relative to native. At 8K: optimized 572.77 ms versus native 518.61 ms.
  No length from 128 through 8192 was faster than native.
- Layer pipeline: final selected group8_tf32 also scored 446/448, with exact
  generated-token/EOS parity to both serial baselines. It was slower than
  matching TF32 serial at every length: paired overhead 5.53%, 5.84%, 5.98%,
  8.02%, 0.99%, 7.15%, and 10.51% at 128/256/512/1024/2048/4096/8192 tokens.
  At 4K in this separate paired run: pipeline 312.96 ms, TF32 serial 292.20 ms,
  native 245.25 ms. A development CUDA trace measured only 0.418 ms of actual
  kernel overlap. Some gains versus FP32 serial came from precision changes,
  not a benefit of pipelining.
- Receiver-only compilation on GH200: on one development prompt with 1025
  context tokens and 20 question tokens, a compiled reusable static cache
  reduced the question forward from 38.12 to 16.29 ms. Timed compilation
  counters stayed unchanged. This was a component test; it was not integrated
  and validated as a complete translated request. GH200 times cannot be added
  to or directly compared with H100 totals.

The fresh optimization set contains 64 new factsets, one question each, reused
at seven lengths. Thus 448 case IDs are not 448 independent factsets. Both
original and optimized implementations scored 99.55% on this same fresh set;
the earlier 94.5% used a different test and is not evidence of a training gain.
Contexts above 1K are extrapolation from a checkpoint trained through 1K.

Latency is resident-model time to the first output logits, including fresh
source prefill, cold tokenization/alignment metadata, translation, device
copies and receiver question processing. It excludes model loading. H100
models used BF16 and SDPA; native used one H100 while translation used two.
Measurements were paired and used three repetitions per case on a shared host.
The pipeline also recorded completion latency. No faster-inference deployment
claim or general-language quality claim is supported.

Failed attempts and their errors were preserved. The final recovery fixed
completed-buffer retention, passed an 8K memory preflight and completed all
6272 raw pipeline rows. Checkpoint, dataset and selection hashes matched;
quality/control gates and independent summary recomputation passed. Other
GPU services were preserved, and no private checkpoint was moved between hosts.

Detailed evidence: `remote-evidence/h100/serial-final-v3/independent-validation.json`,
`remote-evidence/h100/pipeline-v5/independent-validation.json`,
`pipeline-v5-final-compact.json`, and `independent-receiver-v3-validation.json`.
Original model-pair evidence is in `../cross-family-scale-20261001/`.
