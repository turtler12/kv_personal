# MuSiQue no-context control preregistration

**Status:** preregistered before control inference. This control was added to separate document use from model prior knowledge, independently of observed answer quality. It does not modify, replace, or reinterpret the frozen MuSiQue native or mapped cases.

## Fixed control

Run native `Qwen/Qwen3-32B@9216db5781bf21249d130ec9da846c4624c16137` on the same 64 frozen MuSiQue development questions selected in `data/musique-selection.json` (file SHA-256 `a93271cfc58e4b83ed354c84b9535fb4f1f4b11f528f617f51f5c8a488702dfa`, semantic SHA-256 `bcfa22ab6042fcf2f2a313e5aa6f4ef1249f792c9e3af20960c8a2e8162b441d`). Preserve the 22/21/21 two-, three-, and four-hop strata, case IDs, questions, `[answer, *answer_aliases]`, per-case seeds, and complete thinking suffixes. Keep the original selection and receipt pins unchanged.

Replace all passages and the passage instruction with the exact fixed prefilled context:

```text
Answer the question.
```

The later suffix remains `Question: {question}\nGive only a concise final answer.` with thinking enabled. Use the existing pinned tokenizer vocabulary SHA-256 `6e949d8fec10c504f4207a43cdeac7d7961f7fd9894d256f14a8153bb5479b63`, `max_new_tokens=4096`, `temperature=0.6`, `top_p=0.95`, `top_k=20`, and the already frozen per-case seed derivation. The control changes only the prefilled context; it must not expose passages, supporting labels, decomposition, answers, aliases, or other annotations.

## Integrity and scoring

Before inference, freeze a separate no-context manifest and code receipt containing the literal context, all 64 case keys, original selection identities, exact prefix/query/suffix token IDs and hashes, model/tokenizer/runtime pins, sampling controls, seeds, and expected coverage. A context or code change invalidates that control freeze; it does not alter the original MuSiQue freeze.

Require exactly 64 unique control case keys before reporting aggregate results. Missing or duplicate keys, integrity mismatches, or runtime failures make the control artifact incomplete and must be retained. Parse and score completed rows exactly as in `MUSIQUE-PLAN.md`: retain raw text, token IDs, reasoning, final text, termination, EOS, truncation, and failures; accept the final answer only after exactly one actual closing-think token; assign F1 and EM zero for missing or duplicate closing markers; and compute maximum official MuSiQue answer F1/EM over `[answer, *answer_aliases]`.

Report the no-context native-32B result beside the frozen with-context native-32B result and, if the existing native-headroom gate authorizes it, the later frozen mapped-32B result. These comparisons test whether the document cache adds information beyond native model knowledge. They introduce no acceptance threshold, do not authorize training, and do not change the original 128-row native result or conditional mapped protocol.

## Execution isolation

The control may run in parallel only on freshly confirmed idle physical GPU 7. Before launch, verify the lease, absence of foreign processes, and that the complete 32B target fits on one GPU. Use the identical pinned V3 engine with `CUDA_VISIBLE_DEVICES=7`, place the target entirely on logical `cuda:0`, and register the source 8B on CPU solely to satisfy the engine's two-model registry contract; the source must remain unused for every control request.

Before the control run, require a seeded synthetic equivalence check showing that this single-GPU target configuration matches the current sharded target's tokenization, sampling policy, generated token IDs, termination metadata, and parser behavior under identical inputs and seeds. A mismatch blocks inference rather than changing the frozen policy. Record forward audits proving the literal minimal context is the only prefix and that the source model performs no forward pass.

Timing is co-host descriptive evidence only. Do not pool it with the sharded with-context run or present it as isolated latency, throughput, or speedup evidence. Preserve the original MuSiQue artifacts untouched and save every control manifest, receipt, row, and failure separately.
