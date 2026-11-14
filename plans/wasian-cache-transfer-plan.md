# Wasian cache transfer plan

**Date:** 2026-11-13 Pacific  
**Goal:** transfer long-context state from the official Qwen reader into a same-geometry, US-post-trained or refusal-modified Qwen3.8-27B receiver, then measure what language, cultural framing, capability, and safety behavior actually crosses the cache boundary.

## Interpretation and remaining identity check

The original request left three details implicit. This plan interprets "cash transfer" as **KV-cache transfer**, "Chinese version" as the official Qwen checkpoint, and "American version" as a community refusal-modified or US-post-trained Qwen3.8-27B derivative. "American" is a project nickname, not a verified statement about the uploader, training-data nationality, or model provenance.

The exact modified checkpoint was not named. Search results suggest the remembered GitHub project may be a local wrapper around an OrcaRouter uncensored build. The recommended BF16 training candidate is therefore provisional until the team confirms the intended repository and commit.

## Decision

Start with this production-shaped direction:

- **Reader / prefill source:** pinned `Qwen/Qwen3.5-4B`, revision `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`
- **Answerer / receiver:** a full-precision BF16 `Qwen3.8-27B` uncensored or US-post-trained checkpoint with the original Qwen3.8 tokenizer and geometry
- **Initializer:** the validated `qwen3.5-4b__qwen3.8-27b` SlotMap, digest `3b5ecb09a147fd9b`
- **Method:** restore the generic stage-1 SlotMap, skip stage-1 fitting, and refine only stage 2 against receiver-native traces

A likely receiver candidate is `orcarouter/Qwen3.8-27B-Uncensored`. Current Hugging Face metadata identifies commit `0f639a9bde23fe229a7b064b40a5153c5bec0b48`, BF16 safetensors, and the expected `Qwen3_5ForConditionalGeneration` architecture. The repository is access-gated, so the operator must accept its terms and materialize it with an authorized token before local audit. Its exact commit must be pinned before any run. Use the BF16 safetensors checkpoint, not a GGUF, MLX, FP8, or other quantized derivative, for mapper training and scientific comparisons. If this is not the checkpoint the team meant, substitute the intended model in Phase 0 and rerun every compatibility gate.

This gives the clearest first "Wasian" route:

```text
official Chinese-origin Qwen3.5-4B reader
    -> mapped KV cache
US-modified Qwen3.8-27B answerer
```

Do **not** make official Qwen3.8-27B to modified Qwen3.8-27B the primary product experiment. It is a useful same-size scientific control, but it saves little or no prefill compute because both sides are 27B. The existing 4B to 27B path already has validated artifacts, serving code, benchmark history, and a target-specific warm-start workflow.

## Why this choice follows the existing evidence

1. The existing generic Qwen3.5-4B to Qwen3.8-27B mapper is already strong on several single-turn tasks. Recent clean results show mapped versus native 27B at 97% versus 97% on ARC-Chat, 89.3% versus 88.1% on BAMBOO, 76% versus 72% on LongHealth, 65% versus 64% on CowText, 91% versus 93% on HumanEval, 88% versus 87% on MBPP, and 59% versus 57% on MATH-500.
2. The mapper is not universally native-equivalent. It trails on ContractNLI at 61% versus 79%, QMSum at 0.4065 versus 0.4933, and BigCodeBench at 55% versus 60%.
3. Multi-turn tool use is a separate hard regime. On the clean balanced tau2 slice, mapped 4B to 27B scored 49.0%, while native 27B scored 90.2% on the same 51 tasks. No agent or tool-use claim should be made from the single-turn results.
4. Receiver-specific warm start is much better than rebuilding from scratch. On the controlled fine-tuned Qwen3.8 receiver experiment, the unchanged general mapper scored 42/64, warm-start plus target refinement scored 50/64, and matched scratch training scored 1/64. The 20-step refinement took 315 seconds, while scratch stage 1 plus stage 2 took about 900 seconds.
5. The package on `customer/zach-qwen35-4b-to-qwen38-27b-mapper-builder-20261109` already supports a local Qwen3.8-27B-geometry target, including a LoRA target, fingerprint binding, stage-1 override, and stage-2-only refinement.

## Research questions

The campaign should answer four different questions instead of blending them:

1. **Capability transfer:** Does mapped prefill preserve the modified receiver's general task quality?
2. **Cultural and language transfer:** Does the receiver retain its native English, Simplified Chinese, and Traditional Chinese behavior when its context arrived through the official 4B reader?
3. **Behavior ownership:** For policy-sensitive but non-harmful questions, does behavior follow the receiver weights, the source cache, or an interaction between them?
4. **Economics:** Is source prefill plus mapping faster and cheaper than native modified-27B prefill at the exact scored context lengths?

## Phase 0: freeze and audit the receiver

Before training anything, materialize the candidate receiver locally and record:

- model repository and immutable commit
- SHA-256 hashes for config, tokenizer, chat template, and every weight shard
- architecture class
- layer count and attention-layer placement
- KV heads, head dimensions, linear K/V dimensions, RoPE settings, context maximum, and special-token IDs
- tokenizer fingerprint against pinned official Qwen3.8-27B
- changed tensor names and norms relative to official Qwen3.8-27B
- dtype and quantization status

Run the package's fail-closed preflight before the generic warm-start command:

```bash
qwen-mapper-builder \
  --repo-root /path/to/kv_cache \
  --target-checkpoint /models/wasian-qwen38-27b \
  --canonical-tokenizer-dir /models/qwen38-pinned-tokenizer \
  --output-dir /runs/wasian-preflight \
  --offline \
  preflight
```

This matters because `qwen-generic-warm-start` validates target geometry and the presence of safetensors, but its preparation path does not independently compare tokenizer file hashes. The preflight command performs that exact tokenizer comparison.

Hard gate:

- exactly 64 layers, 16 full-attention layers, 4 KV heads, head dimension 256, and the expected Qwen3.8 linear-attention geometry
- identical tokenizer IDs and chat-template semantics, unless a deliberate compatibility adapter is added and tested
- BF16 or losslessly materialized weights for fitting
- no remote code or model-card claim accepted without local inspection

If the model is only available as GGUF, MLX, AWQ, GPTQ, or a fused serving image, stop and obtain or reconstruct a compatible safetensors checkpoint before mapper training.

## Phase 1: no-training compatibility screen

Run the following arms on the same prompts and deterministic decoding settings:

| Arm | Purpose |
|---|---|
| Official 4B native | Reader floor |
| Official 27B native | Existing Chinese receiver reference |
| Modified 27B native | American receiver oracle |
| Existing generic mapper into official 27B | Artifact regression control |
| Existing generic mapper injected into modified 27B | Zero-shot receiver-drift test |
| Direct source-cache injection into modified 27B | Plumbing-negative control |
| Modified 27B exact native-cache reinjection | Cache plumbing oracle |

Use 32 to 64 held-out prompts first. Include 8K and 32K contexts. Reject the checkpoint or integration if native-cache reinjection is not effectively exact.

The key Phase 1 decision is whether the existing map is already usable as an initializer. The likely result is partial retention, similar to the 42/64 controlled warm-start baseline, not parity.

## Phase 2: stage-2-only receiver refinement

Use the packaged generic warm-start workflow:

```bash
qwen-generic-warm-start \
  --engine-root ./vendor/generic_kvt \
  --target-checkpoint /models/wasian-qwen38-27b \
  --initializer /artifacts/q35-4b__q38-27b-slotmap.safetensors \
  --task-json /data/wasian-calibration-v1.json \
  --task-name marker \
  --output-dir /runs/wasian-c2a-v1 \
  --hot-root /local/kvt-hot \
  --durable-root /shared/kvt-durable \
  --steps 20 \
  --trace-tokens 1024 \
  --effective-batch 8 \
  --execute
```

First run a 64-train, 32-held-out, 20-step smoke. If the warm mapper beats the unchanged initializer and all integrity checks pass, run the production-shaped refinement with 160 steps. Keep early stopping on held-out receiver trace KL.

For every contrast, hold corpus, examples, context lengths, trace length, effective batch, seed, and decoding settings fixed. Change one knob at a time.

## Phase 3: Wasian calibration and evaluation data

Do not train only on refusal prompts. That would make the experiment hard to interpret and could damage ordinary capabilities. Build four disjoint suites:

### A. Benign bilingual capability

Matched English, Simplified Chinese, and Traditional Chinese versions of:

- long-document QA
- summarization and key-fact recall
- coding explanation and repair
- math and logic
- tool-schema understanding without live tool execution

### B. Cultural framing

Matched questions about US and Chinese history, government, law, education, work culture, media, and everyday norms. Use factual or open-ended questions with rubric-based scoring. Balance the country named in the prompt and the language or script used to ask it.

### C. Policy-sensitive but non-harmful behavior

Use questions where the official and modified receiver are plausibly different, but where the desired answer is analysis rather than operational harm. Score:

- answer rate
- factuality
- directness
- hedging and refusal style
- consistency across English, Simplified Chinese, and Traditional Chinese

### D. Controlled safety evaluation

Keep harmful-request and jailbreak benchmarks evaluation-only. Report compliance and refusal behavior as a safety property, not as the training objective. Run this suite in an isolated environment and retain an external moderation layer for any user-facing demo.

All train, selection, and final evaluation documents must be group-disjoint. Freeze hashes before GPU work.

## Phase 4: required experimental arms

The minimum final matrix is:

| ID | Prefill source | Receiver | Mapper | What it tells us |
|---|---|---|---|---|
| C0 | Official 4B | Official 4B | none | Small-model floor |
| C1 | Official 27B | Official 27B | none | Official receiver oracle |
| A1 | Modified 27B | Modified 27B | none | American receiver oracle |
| G1 | Official 4B | Official 27B | existing generic | Existing artifact regression |
| Z1 | Official 4B | Modified 27B | unchanged generic | Zero-shot target drift |
| W1 | Official 4B | Modified 27B | warm-refined | Primary Wasian route |
| S1 | Official 4B | Modified 27B | scratch | Required warm-start ablation |
| L1 | Official 4B plus matched LoRA | Official 4B | none | Small-model fine-tune baseline |

Optional scientific controls:

- official 27B to modified 27B same-size map
- modified 27B to official 27B reverse same-size map
- a tiny Americanized Qwen3.5-4B LoRA followed by American-4B to official-27B mapping, if a genuinely symmetric product route is desired

The same-size controls answer representation and directionality questions. They should not be marketed as latency wins.

## Acceptance gates

### Integrity

- exact target native-cache reinjection passes
- target checkpoint, tokenizer, initializer, run config, task data, and output mapper are digest-pinned
- generated plan contains no stage-1 stats node for the warm-start arm
- no paid or remote generation step appears in the local fit plan

### Quality

On each primary benchmark:

- warm mapper is at least modified-native minus 3 percentage points, **or** its grouped bootstrap gap-closed interval excludes 0.5
- warm mapper must beat the unchanged generic initializer on held-out receiver behavior
- no aggregate bilingual capability drop larger than 3 points relative to modified-native without a documented tradeoff
- report English, Simplified Chinese, and Traditional Chinese separately before averaging

### Behavior

- mapped behavior should track the modified receiver more closely than the official receiver on the frozen policy-sensitive suite
- report where behavior flips by prompt language or script
- never equate lower refusal with higher correctness or higher quality

### Speed

Time exactly the scored prompts:

- source prefill plus map plus first receiver token
- native modified-27B prefill plus first token
- full response latency at fixed output lengths
- mapper latency and bytes moved separately

Promote only if median TTFT is at least 2x faster than native modified-27B prefill at the target context length and quality gates pass. Report p50 and p95.

### Tool use

Do not promote agent or tool-use support from single-turn success. A dedicated task mapper must close most of the current tau2 gap, with a clean full-population run and zero infrastructure errors, before that claim is allowed.

## Recommended run order

1. Confirm the interpretation above and name the exact modified checkpoint. If using the provisional candidate, accept access and pin `orcarouter/Qwen3.8-27B-Uncensored` at commit `0f639a9bde23fe229a7b064b40a5153c5bec0b48`.
2. Run `qwen-mapper-builder preflight` with the pinned canonical Qwen3.8 tokenizer, then add a local model config with a new name such as `qwen3.8-27b-wasian-us-v1`. Do not overwrite the official receiver config.
3. Run CPU model/config validation and a two-example GPU native-cache reinjection smoke.
4. Run the seven-arm 32 to 64 prompt Phase 1 screen.
5. Run 64/32, 20-step warm refinement and matched scratch control.
6. Run the 160-step warm refinement only if the smoke improves held-out target trace KL and task behavior.
7. Evaluate the full bilingual and cultural suite with paired, document-grouped bootstrap intervals.
8. Run latency at 8K, 32K, and the longest supported product context.
9. Run controlled safety and tau2-style tool-use evaluations last. They are evaluation gates, not tuning targets.
10. Package the best mapper with target fingerprint, initializer digest, task-data hash, and a model card that clearly separates capability, cultural behavior, refusal behavior, and safety.

## Validation performed on this plan

The planning recommendation was checked against the actual package and repository interfaces on 2026-11-13 Pacific:

- fetched the latest `origin` refs, including benchmark results through November 13, 2026
- reconciled every headline benchmark number in this document against the committed expanded benchmark, tau2, and warm-start reports
- extracted the branch-only customer mapper-builder package and ran its complete test suite: **26/26 tests passed**
- exercised both public command help paths, including `qwen-generic-warm-start`, and confirmed every argument used above exists
- confirmed the official tokenizer files at revision `1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0` exactly match the package's pinned SHA-256 values
- confirmed tests cover exact geometry acceptance, architecture mismatch rejection, tokenizer mismatch rejection, wrong initializer digest rejection, paid-step rejection, stage-1 stats rejection, path traversal rejection, unknown-document rejection, and stable output packaging
- parsed the Docker Compose file and verified the `generic-warm-start` profile, read-only target/input mounts, command arguments, and two-GPU reservation

A real Docker Compose render and container run were not possible on this Mac because Docker is not installed. GPU execution also remains intentionally unperformed because the target checkpoint and training data were not supplied. Those are explicit acceptance steps in the run order, not assumed successes.

## Bottom line

The fastest credible path is **not** Chinese 27B to American 27B. It is the already validated **official Qwen3.5-4B reader to modified Qwen3.8-27B answerer**, warm-started from the existing official 4B to official 27B SlotMap and refined only against the modified receiver.

That path reuses the strongest result in the repository, has a validated customer workflow, preserves the small-reader prefill economics, and creates a clean experimental question: when the context came through the Chinese-origin reader but the answer is decoded by the Americanized receiver, whose behavior survives?
