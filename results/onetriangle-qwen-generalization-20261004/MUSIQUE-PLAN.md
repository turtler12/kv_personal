# MuSiQue real multi-hop transfer diagnostic

**Status:** preregistration only, written before model outcomes. No training or GPU run is authorized by this document.

## Why this replaces QASPER

The frozen QASPER development diagnostic completed with full 96-row coverage: native Qwen3-8B Answer F1 was `0.4200994`, native Qwen3-32B was `0.4256874`, and V4 transfer was `0.2357241`. The native advantage was only `0.005588` (0.56 F1 points), below the preregistered five-point headroom gate. Therefore there will be no QASPER training.

[MuSiQue-Ans](https://github.com/StonyBrookNLP/musique) is the next development diagnostic because it uses real human multi-hop questions over retrieved passages and explicitly spans two, three, and four hops. This protocol first asks whether native 32B is materially better than native 8B. It runs V4 transfer only if that preflight passes.

## Frozen sources and boundaries

Use only `results/onetriangle-qwen-generalization-20261004/data/musique/musique_ans_v1.0_dev.jsonl`, 30,439,728 bytes, SHA-256 `15fa63794d18a94ce12411aca6e2327e65b6e83b0b1490efab3f1962e48abf3b`. The official release archive is `musique_v1.0.zip`, 272,049,578 bytes, SHA-256 `98f839bf2fd5319f5c688aed77901a6d5c30b3b9f9f691ab9a8ecafb045ee0cd`, from upstream commit `922ac98f19a201998dbdae6d7f2887a5258dbdeb` under CC-BY-4.0. `provenance.json` is the acquisition authority and currently has SHA-256 `077e32a595fa81e4be7f2609bab4cca70e048502e4b2d1f10c21dcfc3065adbb`; `upstream-commit.json` has SHA-256 `0be50bb053937a08c9e500cf914cece7cefb2a6da4ca2a3211b3f3b1d224a888`.

The archive contains test members, but only their ZIP central-directory metadata has been listed. No test member has been opened, decompressed, extracted, parsed, or used. Preserve that boundary. This development experiment cannot support a public-test generalization claim.

Pin the official scorer files, including `evaluate_v1.0.py` SHA-256 `f5fe66ae61dbea5172cba9d428d9924a5811f3457edc945fc1d81369c30e74b7` and `metrics/answer.py` SHA-256 `10368f619b4d5ef5d83748c05a96c0afd332a14ab5c010740c98d58dfaefe974`; all remaining metric-module hashes are recorded in `provenance.json`. Pin source/tokenizer to `Qwen/Qwen3-8B@b968826d9c46dd6066d109eabc6255188de91218`, target to `Qwen/Qwen3-32B@9216db5781bf21249d130ec9da846c4624c16137`, tokenizer vocabulary SHA-256 `6e949d8fec10c504f4207a43cdeac7d7961f7fd9894d256f14a8153bb5479b63`, and V4 mapper SHA-256 `f57dc3d14946fa30189ff340c080fd22fc450d874479af4e6e04417a56f57e8c`.

## CPU-only admission and selection freeze

Before inference, the data owner creates one immutable manifest from the 2,417-row development file. Use namespace `onetriangle-musique-generalization-20261004-v1`. Admission may inspect schema and token length only, never native or mapped output.

For each row:

- require a unique nonempty `id`, the MuSiQue-Ans schema assertion `answerable=true`, a nonempty question, a decomposition length of 2, 3, or 4, a nonempty valid ordered paragraph list, a nonempty answer, and an `answer_aliases` list that may be empty;
- render **every** admitted paragraph in source-list order using only its raw `idx`, `title`, and `paragraph_text`; retain those fields, their order, and per-field hashes;
- do not render `is_supporting`, `question_decomposition`, intermediate answers, `answerable`, the final answer, or aliases anywhere in the model input;
- prefill a fixed instruction plus all provided rendered paragraphs only; place the question and answer instruction entirely in the later decode suffix;
- tokenize and retain the canonical prefix IDs/count/hash, question-only IDs/count/hash, and complete thinking decode-suffix IDs/count/hash with the pinned tokenizer; require identical Qwen3-8B and Qwen3-32B token IDs;
- admit only when canonical prefix + complete suffix + the 4,096-token output budget is at most the engine's 16,384-token session cap. Never truncate, drop a paragraph, shorten a title, or reduce the frozen output budget.

Within each hop stratum, rank admitted rows by SHA-256 of `namespace NUL id`. Select the first 22 two-hop, 21 three-hop, and 21 four-hop rows, giving 64 cases. Freeze the entire eligible/excluded population, exclusion reasons, selected rendered content, annotations used only for scoring, exact token evidence, selection code hashes, semantic selection digest, and serialized manifest SHA-256 before any model request. The live runner must accept only that exact manifest; any rerender or policy change requires a new preregistration before inference.

The fixed prefix instruction and suffix template must be stored verbatim in the manifest. Their semantic contract is:

- prefix: the passages may include irrelevant material and will be used to answer a later question;
- suffix: `Question: {question}` followed by a concise-answer instruction, with Qwen thinking enabled by the runtime.

## Seeded native preflight

Run native Qwen3-8B and native Qwen3-32B first on all 64 frozen cases. Both arms use the same prompt, `max_new_tokens=4096`, `temperature=0.6`, `top_p=0.95`, `top_k=20`, and a deterministic per-case seed derived from SHA-256 of `namespace NUL "generation" NUL id`. Reset an independent generator to that same seed for each arm. The SDK/runtime must echo the seed and sampling controls; otherwise the row fails closed. Freeze exact SDK, server, engine, runner, selection, and scoring source hashes after the seeded-sampling implementation lands and before inference.

Require exact `64 × 2 = 128` native case keys. Missing or duplicate case keys, token/forward integrity failures, or runtime failures make the artifact incomplete. Output-parse failures remain retained scored rows and count toward the 128-row coverage. A failed artifact retains expected, observed, missing, extra, and duplicate case keys. No incomplete artifact is scored.

### Thinking-output parsing and scoring

Resolve and pin the actual `</think>` token ID from the pinned tokenizer. Retain the complete raw generated text, generated token IDs, decoded reasoning, decoded final text, finish reason, EOS, truncation, and sampling metadata. Score only tokens after exactly one actual closing-think token, with surrounding whitespace removed. Never search the reasoning for an answer. A missing or duplicate closing marker is a retained parse-failure row with zero final-answer F1 and EM; it still counts toward coverage. EOS and truncation remain separately reported quality fields.

Match the official MuSiQue answer metric: normalize case, punctuation, articles, and whitespace, then take maximum token F1 and maximum exact match over `[answer, *answer_aliases]`. Verify parity against the pinned official scorer on constructed fixtures before the run. This answer-only diagnostic does not claim support-selection accuracy.

Report per-case and mean F1/EM overall and by hop count. Compute the predeclared receiver-headroom gate from the unrounded full-precision per-case means, not the official CLI's rounded aggregate:

`native_32B_mean_F1 - native_8B_mean_F1 >= 0.05`.

Report a descriptive paired 95% bootstrap interval for the F1 difference using 10,000 replicates, seed `20261004`, independent within-hop resampling, and the 2.5th/97.5th percentiles. The unrounded point-estimate rule above is the only gate. The 64-case development subset is qualitative evidence; it cannot establish broad usefulness or product readiness.

## Conditional V4 transfer arm

If the native gate fails, stop. Preserve the result and do not run V4 transfer or design MuSiQue training.

If it passes, run frozen V4 transfer on the **same 64 cases**, prompt, output budget, sampling policy, and per-case seeds. Do not refreeze, replace, or cherry-pick cases. Require 64 complete mapped rows, for 192 total rows across the three arms. For every row, verify prefix and suffix IDs/hashes/positions; mapped transfer must show zero Qwen3-32B forwards over the passage prefix, and Qwen3-32B must begin at the identical question suffix. Preserve source prefill, mapper, receiver suffix, and generation audits.

Record raw stage timings and additive first-token/full-answer timings only as co-host descriptive evidence. Make no aggregate speed, throughput, GPU-cost, or isolated-latency claim from this run.

Report the mapped-minus-8B F1 difference, the 32B-minus-mapped gap, and recovered native headroom as `(mapped_F1 - 8B_F1) / (32B_F1 - 8B_F1)`, using unrounded means and paired descriptive uncertainty. No downstream mapped-quality threshold is preregistered for this diagnostic. The result cannot validate V4 generally or authorize training. Choose any intervention only after the complete frozen baseline and primary research are reviewed. If later training is approved, every claim that the 32B decoder adds value requires an equally exposed 8B control trained on the same examples and supervised-token budget. The sealed test members remain untouched during all selection and development.

## Integration and stop conditions

- **Data owner:** implement CPU admission/rendering, freeze the 64-case manifest and exact hashes, and prove test members remain unopened.
- **SDK/runtime owner:** finish seeded Qwen sampling (`0.6/0.95/20`), per-request generator isolation, response metadata, raw generation IDs, and forward audits; freeze code hashes before use.
- **Baseline owner:** run native arms first, independently recompute coverage/F1/EM/headroom, and launch mapped rows only on a recorded native-gate pass.

Stop on any source-pin, manifest-pin, tokenizer, sampling-policy, context-boundary, forward-audit, or coverage mismatch. Do not repair the protocol after observing model answers. Save all MuSiQue manifests, receipts, raw rows, failures, and independent verification under `results/onetriangle-qwen-generalization-20261004/`; preserve QASPER and V2–V4 results unchanged.
