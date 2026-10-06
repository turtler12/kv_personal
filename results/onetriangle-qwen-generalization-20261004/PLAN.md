# Qwen3 cache-transfer generalization plan

**Status:** protocol only. This document does not authorize source changes, training, or GPU work.

## Scope and prior evidence

The immediate question is whether a Qwen3-8B paper prefill can provide useful state to a frozen Qwen3-32B decoder on human-written, full-paper questions that were not used to train the V4 cache translator.

The existing evidence does not establish this. V4 is strong on its synthetic operational distribution, but transferred Qwen3-32B scored 11/64 on unseen cross-record question types versus 20/64 for native Qwen3-32B. In the small reasoning probe, native Qwen3-8B scored 8/8 while transfer scored 4/8. A separate natural pure-KL campaign in `results/four-model-communication-20260926/natural-pure-kl-coverage-v1/` studied **Qwen→Phi**, not the present Qwen3-8B→32B pair: it used approximately 256/512-token prefixes, 64-token continuations, and 8,192 updates. Its negative generalization result informs controls but is not direct evidence that this same-family intervention will fail. The Qwen suffix-repair work in `results/abc-frontier-20260916/` also did not restore native trajectories. Preserve these limits without treating them as interchangeable experiments.

The previously proposed all-LongBench/64K HELMET baseline is not executable with the current service. `engine.py` enforces a 16,384-token session budget, many proposed cases exceed it, and the cached LongBench prompt currently includes the question in the prefix with only a blank probe suffix. That setup cannot demonstrate reusable context-before-question transfer. It will not be used or quietly truncated.

## Stage 0: freeze an executable QASPER development diagnostic

Use the official [Ai2 QASPER dataset](https://allenai.org/data/qasper), pinned to immutable [AllenAI revision `35ded0cc92de9bcb308bf5aa504d05a4c00e0c24`](https://huggingface.co/datasets/allenai/qasper/tree/35ded0cc92de9bcb308bf5aa504d05a4c00e0c24/qasper). The downloaded `qasper-train-35ded0c.parquet` is 14,374,787 bytes with SHA-256 `6530eb46c6768883502c6c379469e2529589a5c19e0c6dc01e8a0b632b906007`; `qasper-validation-35ded0c.parquet` is 4,749,368 bytes with SHA-256 `079fa59f523d1b4c7d441496e00fb4d40eed1103f691d2f7c5b548b3e71719e2`. Freeze must fail closed if either file differs. The test split has not been requested or downloaded. QASPER contains human questions and expert answers grounded in complete research papers. Its [official evaluator pinned at `afd0fb96bf78ce8cd8157639c6f6a6995e4f9089`](https://github.com/allenai/qasper-led-baseline/blob/afd0fb96bf78ce8cd8157639c6f6a6995e4f9089/scripts/evaluator.py) is saved locally with SHA-256 `781aba7cd8e524bef4f0a1b4bf3504e5b02cb1d8d5bf32a8f0a89dfa83e86bfe` and defines normalized answer F1 and multiple-reference handling.

Pin source and tokenizer to `Qwen/Qwen3-8B@b968826d9c46dd6066d109eabc6255188de91218`, target to `Qwen/Qwen3-32B@9216db5781bf21249d130ec9da846c4624c16137`, and the frozen V4 mapper to SHA-256 `f57dc3d14946fa30189ff340c080fd22fc450d874479af4e6e04417a56f57e8c`. Data preparation and the live registry must fail closed on any different identity.

Build one immutable manifest from the official **validation** split before model inference. The earlier selection file SHA-256 `035e9d76d54dab182a02f8ed6ceaa6d4950f6c7e3059ea2d4a103092eb65f896` and semantic digest `c96429216330d3601feccfdcf4d3c626b796dbd900414a95fb8cb2a62e53af25` are superseded because their renderer omitted paper metadata and captions. Preserve them as failed preregistration evidence; the live probe must reject them.

The repaired V2 freeze pins tokenizer vocabulary SHA-256 `6e949d8fec10c504f4207a43cdeac7d7961f7fd9894d256f14a8153bb5479b63`, serialized selection SHA-256 `05a6fe4d96d69721cff9ddb3d2c808e309374abed854b8eec535633700b84d92`, semantic selection SHA-256 `88909b717f58e2652a3ec9a811c00ea9cadd0d1e0b0010ec802cbb6441ae875a`, and independent receipt SHA-256 `c1a85ff46aa0d53e80bc228cefd0fb8e3d4ba2b35e8085e15899bdde14012ec0`. Across the 16 selected papers and 32 questions, canonical prefix lengths are 1,198–9,040 tokens, query-only lengths are 43–64, closed-suffix lengths are 53–74, and complete admitted session lengths including the 1,024-token response budget are 2,275–10,122.

- render each paper deterministically in this order: labeled title, labeled abstract, labeled `full_text` sections and paragraphs in source order, then paired figure and table file/caption records in dataset order. QASPER does not expose the captions' positions inside sections, so append and label them; never claim that figure/table images are included;
- render the paper alone as the reusable prefill context; the human question and answer instruction must occur only in the decode suffix;
- admit only papers whose complete rendered context plus the longest selected question, canonical chat tokens, and 1,024 output tokens fit the 16,384-token engine limit; target approximately 12K rendered context tokens to leave measured headroom;
- first run the pinned `official_answer_references` conversion for every question; an eligible paper must contain at least two questions with nonempty, scoreable references;
- reject rather than truncate an ineligible paper, and save aggregate eligible/excluded counts plus every eligibility length, exclusion reason, paper ID, source hash, rendered-context hash, and token-ID hash; exclusions must separately identify fewer than two scoreable questions, the 12K context selection cap, decode-suffix capacity, and 1,024-token response headroom against the runtime cap;
- use selection namespace `onetriangle-qasper-generalization-20261004-v2`; rank eligible papers by SHA-256 over `namespace NUL "paper" NUL paper_id` only, without rendered content or answers in the rank;
- rank scoreable questions by SHA-256 over `namespace NUL "question" NUL question_id` only, then choose two per selected paper, for 32 fixed cases.

Save the complete eligible population and selection algorithm so the subset can be reproduced. The semantic selection digest must cover full provenance, constraints, every eligibility record, selected rendered content and references, and exact token evidence. Pin the serialized manifest's file SHA-256 separately. Any re-render or selection change invalidates both hashes and requires another pre-inference freeze. Seal the official QASPER **test** split for a later frozen-mapper evaluation; do not inspect its answers or use its outcomes to choose this intervention.

### Matched arms

Run exactly three arms for every case:

1. native Qwen3-8B;
2. native Qwen3-32B;
3. frozen V4 Qwen3-8B → Qwen3-32B transfer.

Use identical paper rendering, question suffix, non-thinking chat mode, greedy decoding, and `max_new_tokens=1024`. This is an engine-compatible matched comparison, not a claim that greedy decoding is Qwen3's optimal reasoning configuration. The [official Qwen3-32B model card](https://huggingface.co/Qwen/Qwen3-32B) explicitly discourages greedy decoding for thinking mode, while the current API has no seeded sampler. A thinking baseline is deferred until the engine supports a fixed seed and the official sampling controls; it must then be a separate protocol.

For every selected case, retain the actual canonical paper-prefix token IDs/count/hash, query-only IDs/count/hash, and complete closed decode-suffix IDs/count/hash. At runtime, require exact IDs, hashes, lengths, and cache positions for all arms; require forward-hook evidence that native arms process the paper plus suffix while mapped transfer performs zero target forwards over the paper and starts target computation at the identical question suffix. Fail the run on a token, position, model-pin, mapper-pin, or forward-audit mismatch.

### Metrics and baseline decision

Score Answer F1 with the official QASPER semantics: normalize text, take the maximum token F1 across human references, and use the canonical `Yes`, `No`, and `Unanswerable` representations. The upstream per-type metric assigns each prediction to the type of its best-scoring reference, so mixed-reference questions can change type and denominator across arms; report those per-arm denominators explicitly. A fixed question-type auxiliary is allowed only if separately defined before inference. Compute F1 for every returned answer regardless of EOS, and report EOS and truncation rates as separate quality fields rather than silently zeroing or dropping rows. Retain every raw output, missing answer, reference set, and per-reference score.

Require exactly 96 successful rows: 16 papers × 2 questions × 3 arms. A failed artifact must retain expected, observed, missing, extra, and duplicate case keys; only exact complete coverage is evaluable.

Report only timings the current API measures: raw source/target prefill, map/copy, receiver suffix-to-first-token, and full decode. Derive additive first-token and full-answer times for each arm from those same raw stages, with formulas recorded. HTTP transport and model loading remain excluded. Because other admitted jobs share the host, all Stage 0 timing is descriptive and co-host exploratory. Do not require or infer peak VRAM, GPU-milliseconds, isolated speedup, per-block occupancy, or any performance acceptance decision from this run.

This 32-case baseline is a diagnostic, not a product acceptance result. Proceed to Stage 1 only if native Qwen3-32B exceeds native Qwen3-8B by at least 5 Answer-F1 points, establishing measurable receiver headroom, and all integrity checks pass. If there is no receiver headroom, stop and choose a task where the larger decoder is demonstrably better. If V4 is already within 3 F1 points of native Qwen3-32B, preserve the result and measure reuse/timing before training. Otherwise the native-to-mapped gap is the preregistered repair target; do not tune the subset or threshold after seeing outputs.

The report must retain the task-training confound: V4's translator saw synthetic QA supervision while native Qwen3-8B did not. A transferred result above the unadapted 8B does not by itself prove that the larger receiver created the gain.

## Stage 1 candidates pending Stage 0 and research review

Stage 1 is proposed work, not a committed rerun of the prior failed natural-KL approach. Do not choose or prepare an objective until Stage 0 is complete and frozen and the receiver-side adaptation literature review is recorded. From the official QASPER **training** split, a later approved candidate may deterministically select 240 eligible, mutually distinct papers by the same complete-render and hash procedure: 192 for optimization and 48 unseen papers for development selection. Keep the 16 validation papers and all test papers out of optimization and checkpoint selection.

Two bounded objective families are plausible, subject to the research review:

1. **Human-QA receiver conditioning.** QASPER train questions are real expert-authored behavior data, not synthetic templates. Teacher-force their annotated answers through the frozen Qwen3-32B receiver using mapped paper caches, with answer CE and native-receiver distribution KL at supervised positions. Select only on human questions from the 48 unseen training-split papers. This tests task adaptation and must be labeled as such.
2. **Full-prompt receiver conditioning.** [KV-Lingo](https://arxiv.org/html/2609.32610v1) motivates a distinct future mode with a much broader attention-weighted least-squares initialization, a mapped full prompt with a held-back token processed by the receiver, and long continuation KL. Its published heterogeneous evidence does not establish dense Qwen3-8B→32B quality. This mode also differs from the current product shape, where a document cache is built before a late user question, so do not commit to it until Stage 0 and the primary-research review identify an applicable protocol.

For whichever family is preregistered, train a native Qwen3-8B control on the same 192 papers, examples, supervised-token budget, and selection split using an explicitly reported source-side adapter or equivalent bounded adaptation. Report trainable parameters, optimizer steps, and training FLOPs for both paths. A mapped improvement over the unadapted 8B is insufficient; the frozen QASPER test claim requires the mapped path to beat this equally exposed 8B control while retaining native Qwen3-32B as the ceiling.

Compare a fresh ridge initialization with the V4 warm start at most once if the selected objective requires mapper training; do not sweep ranks or use the 16-case QASPER validation diagnostic for checkpoint selection. Re-run that diagnostic only after checkpoint selection. There is no claim that either candidate will work. If development improves but the diagnostic does not, preserve it as a failed behavioral transfer and do not switch objectives based on QASPER test outcomes.

## Later frozen generalization and code work

Keep QASPER test sealed until a mapper is frozen without using test outcomes. Its first run is the scientific generalization result, with the same three arms, prompt contract, F1 evaluator, integrity evidence, and timing fields.

Keep RepoQA repositories and cases sealed during QASPER development. Official [RepoQA](https://github.com/evalplus/repoqa) evaluates long-context code retrieval by asking for a target function from repository context; it is not a code-execution benchmark. Before using it, admit only upstream cases whose complete required context and suffix fit the 16,384-token session budget, save all exclusions, and never truncate silently. Pair it with a real code-comprehension or execution-grounded benchmark only when upstream cases, deterministic scoring, and the same context-before-question boundary can be represented within the deployed limit. A retrieval score must not be presented as execution correctness.

## Hardware and stop conditions

The only candidate execution host is `ubuntu@209.20.157.40`, limited to GPUs 4–6 and subject to the existing admission/occupancy checks. The old RunPod endpoint is unreachable and is not a fallback. No process may launch until the host check confirms those exact GPUs are available and no conflicting campaign owns them.

Stage 0 ends after the immutable 32-case artifact and independent recomputation are saved. If Stage 1 is justified, preregister exactly one objective family and at most the single fresh-versus-warm-start comparison above. If it does not improve the fixed QASPER diagnostic over the equally exposed 8B control, stop that intervention and publish the negative result. Do not respond with more synthetic task templates, needle QA, silent truncation, or a changed evaluation subset.

Preserve every V2–V4 artifact under `results/onetriangle-qwen-studio-20261003/` unchanged. Save this campaign's manifests, pins, raw generations, forward audits, timing rows, training history, exclusions, and independent verification only under `results/onetriangle-qwen-generalization-20261004/`.
