# Frozen public benchmark pilot: Llama 8B to Qwen 72B

Requested October 11, 2026 (Pacific); prepared October 12 UTC. No new quality
results are available at preparation time. Keep all outcomes, including wrong,
unparseable, and output-capped answers. Do not retrain or choose a checkpoint
using these benchmark outcomes.

## Model and execution contract

- Source: NousResearch/Meta-Llama-3.1-8B-Instruct, revision
  `d10aef7999a2b5ba950ab3974312feeedbfe0b77`.
- Receiver: Qwen/Qwen2.5-72B-Instruct, revision
  `1793d8dc84ca3da170f80213bdb82b082f9a65c0`.
- Existing expanded-facts step-512 mapper SHA-256:
  `6862f4c1a5b83dfe325a73ba066155d4b8ba02c0af4d4667dcfe47124f03cad2`.
- Four idle H100s on the user's host `192.222.53.65`; BF16 model weights,
  existing sparse BF16 mapper, source on GPU 0, receiver on GPUs 1–3.
- Compare native receiver, mapped source cache, and receiver without document.
  Native and mapped receive the same target text. Mapped receiver processes
  only the question suffix; audit actual forward lengths.
- Use a public-QA instruction in place of the mapper's synthetic color-answer
  instruction. Preserve the document-before-query cache boundary. This is a
  prompt adaptation with frozen weights, not the published tasks' exact chat
  serialization. Report it explicitly.
- Run native versus split-native mechanics controls before scored evaluation.
  Require matching cache lengths, finite logits and native-to-split KL at most
  0.01 nats (an existing repository control tolerance), chosen before inference.
  Preserve numerical/greedy differences; do not claim bit-exact equivalence.

## Public tasks

1. LongBench v1 QASPER: up to 32 cases, complete formatted input plus 128-token
   output reserve within 8,192 tokens under both tokenizers. Report official
   English QA token F1, max over references, and output-limit frequency.
2. LongBench v1 HotpotQA: up to 32 cases, same admission with 32 output tokens.
3. LongBench v2: up to 32 complete cases with target input plus 32 output tokens
   within 32,768 tokens and source input within its model limit. Report generated
   A/B/C/D accuracy, invalid-answer frequency, and output limits. This is a
   deterministic greedy adapted pilot, not the full official benchmark score.
   It extrapolates beyond the mapper's 8K training lengths.

No document truncation. Freeze all eligible IDs, token counts and exclusions,
then select by a fixed hash order before inference. Use the same selected
cases in every arm. The subset is length-filtered and is not representative
of the full long-context population. Use public dataset revisions and verify
their archived byte hashes before selection.

LongBench v1 revision `5e628be450b7e67fb7ae6e201bd6d8f7056f7672`:
data.zip SHA-256 `cb45b11a4133c6bc1d6a44b0f8e701335ff1e543195db1103472e575857f7f64`.
LongBench v2 revision `2b48e494f2c7a2f0af81aae178e05c7e1dde0fe9`:
data.json SHA-256 `15d61c22d92c96900b3c4948b6aeea218d3214b676a65df48e7b8555604c7fe2`.

Alternate native/mapped arm order, retain per-case predictions and timings,
and include source prefill in mapped first-token time. Model loading is excluded.
Report this as an offline, resident-model pilot; it is not HTTP latency,
production throughput, equal-GPU cost, or a quality noninferiority trial.

## Existing results requested by the user

Llama 8B-guided Llama 70B uses selected text followed by native target KV,
with source-choice blending in the QA system. It is not learned KV translation.
The October 6 audit records:

- HELMET / InfiniteBench LongQA multiple choice, 229 questions: native 105/229
  (45.85%), selected-context system 137/229 (59.83%). Official 10-token greedy
  audit. Median recorded first-token time: 55.464 versus 19.636 seconds.
- LongBench v2 selected clean2 holdout, 60 questions: native 17/60 (28.33%),
  selected-context system 20/60 (33.33%). Constrained A–D scoring. Median
  first-token time: 168.954 versus 52.439 seconds. Three additional correct
  answers on this subset do not establish a reliable overall quality gain.

These historical timings sum sequential phase computation and exclude model
loading, swapping, transport, and scheduling; they are not service latency.
Source: `../benchmark-quality-latency-20261006/README.md` and its raw-artifact
hash inventory.

Qwen3 8B to Qwen3 32B V4: no completed LongQA or LongBench-v2 score located.
Its separate 32-question QASPER validation diagnostic scored 42.57 native
receiver F1 versus 23.57 mapped F1. This is not the LongBench QASPER test set.
Source: `../onetriangle-qwen-generalization-20261004/QASPER-RESULTS.md`.

Official LongBench prompts, generation caps and F1 evaluator:
https://github.com/THUDM/LongBench/tree/2e00731f8d0bff23dc4325161044d0ed8af94c1e/LongBench
