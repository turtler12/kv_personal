# Held-out length evaluation of the selected curriculum translator

The completed `training-v1/mps-v2` experiment passed its frozen development advancement gates. This evaluation tests the already selected step256 checkpoint on new factual documents. It is a narrow test of eight-record synthetic color recall with neutral filler; it cannot certify the four-model mesh, other tasks, natural text, longer contexts, or speed.

## Fixed candidate and prerequisites

Use only step256, SHA256 `0d5282333850621e12a6d628925738feb6e28dab4d4fb890e7c5b308092b0bf6`. Its selection was frozen before controls, SHA256 `0871a24504241b30445a5e3ca833680d42fca5d0988944382942f5a93c2d6f7c`. The independent completion audit is SHA256 `d6dbea4862827c0f8ff13fa0512bf273d2a520aefc61bd31248bc1f6c1b1eef4`. Require the original development score, completed stage/parent/supervisor exit0 records, and process release. Do not reselect a checkpoint or change the candidate after seeing these held-out outcomes. Preserve previous failures and every held-out result.

Keep the exact TinyLlama1.1B and Qwen3-4B-Instruct-2507 revisions, model file hashes, tokenizer revisions, overlap alignment, rank64 translator, BF16 source/SDPA and FP16 recipient/eager execution used in training protocol-v4. Use the archived scientific implementation with eight maximum generated tokens. No training, gradient computation, parameter updates, compression, or new alignment backend is part of this evaluation.

## Held-out data

Generate 192 new independent factual documents with seed20261004. Each has eight named boxes and one queried box. Render that same factual document and query at nominal Qwen prefix lengths90,256,512,1024 using the existing filler renderer and tokenizer calibration: 768 cases,192 per bucket. Length variants of a document are correlated and must not be presented as768 independent documents.

Query position is `index % 8`; the queried answer color is `COLORS[(index // 8) % 8]`. This produces three examples of every position/color combination in every bucket. Other names and colors are sampled deterministically. Filler placement is `PLACEMENTS[(index + bucket_index) % 3]`: every position/color cell has exactly one document at each placement in each bucket, and every bucket has64 documents per placement. Verify eight unique names, the queried fact and color formula, and a swap of exactly two different-color records. Original and swapped prefixes must retain identical source and target token counts, with a genuinely changed answer and an unchanged suffix.

Factual identity is the canonical sorted list of eight unique `(name,color)` assignments, independent of record order, query, or rendering, hashed with SHA256. Exclude every original and swapped factual identity from previous training, development, pilot, and held-out case artifacts, including both curriculum data versions and expanded development questions. Also prevent overlap between different new base documents and their counterfactual variants. Repeated identities across length variants of the same new document are allowed. Before freezing, advance the seeded RNG deterministically and retry the same accepted index only for factual-identity collisions or failure to find a length-preserving counterfactual; reject after a bounded attempt limit. This CPU-only sequence never consults model outputs. Once the manifest is frozen, no filtering, resampling, or data replacement is allowed.

Verify tokenization boundaries, actual token lengths, source context limit2048, labels, query identity, and the complete exclusion inventory before GPU work. Bind all input and tokenizer hashes in an immutable manifest. Record SHA256s of compact JSON flat token-ID lists for each source original/swapped prefix and target original/swapped prefix, suffix, original/swapped full prompt and empty-record prompt. Runtime hooks must match those identities. There is no timing warmup because this is not a latency benchmark.

## Eight required arms

Evaluate all768 cases in each arm, once, for6,144 rows:

1. `native`: recipient full prefill on the original prefix and question.
2. `split_native`: recipient native prefix cache followed by the question; a reference, not transfer.
3. `mapped`: source prefix cache translated for the recipient, which receives only the question and generated tokens.
4. `wrong_source`: translated cache from the length-preserving swapped facts with the original question.
5. `wrong_native`: recipient full prefill on the swapped facts and original question.
6. `targetzero`: zero the translated target content; retain this as distinct from source-zero.
7. `no_context`: recipient receives the question without records.
8. `sourcezero`: physically zero the aligned source features BEFORE the learned mapper.

Use the frozen implementation's internal names (`zero` for targetzero; `mapped` inside the sourcezero context), recording both the raw name and external control identity. Require exactly768 rows per arm in frozen case order, plus complete per-case hook groups. Persist unmodified raw rows and combined rows, actual token-ID hashes, input/cache geometry, physical zero samples, and memory observations. The exact initial-forward contract is:

- Native and wrong-native: no source forward; one recipient original/swapped full prompt with no incoming past cache.
- Split-native: no source forward; recipient original prefix with no past, then the suffix with native cache length equal to the original prefix length.
- Mapped: original source prefix, then recipient suffix with translated cache of the declared target prefix length.
- Wrong-source: swapped source prefix, then the same recipient suffix with translated cache of that same length.
- Targetzero: original source prefix, exactly zero target content sampled immediately before cache construction, then recipient suffix with the zero-content cache. Require768 zero samples.
- No-context: no source forward; the frozen empty-record prompt (system instructions and question) with no past cache.
- Sourcezero: original source prefix, exactly zero aligned source features sampled before the mapper, then recipient suffix with the translated zero-source cache. Require768 pre-mapper zero samples.

Every subsequent generation forward uses exactly the preceding generated token, with the expected cache-length growth. No source-only arm may forward any recipient prefix tokens. Native and split-native references never count as transferred results. Freeze base models and translator; hash the checkpoint before and after. Process exit and safe cleanup must be verified separately from scientific gate outcomes.

## Predeclared empirical gates

Apply the original narrow heldout-v3 quality thresholds separately to every length bucket, adding the required physical source-zero control. Do not pool short and long lengths to hide a regression. Recompute strict answer equality plus EOS from the saved answer, rather than trusting normalized legacy boolean fields.

- Complete, unique192 rows for every bucket/arm; correct case IDs, labels and geometry.
- Native exact answer plus EOS at least95% (183/192).
- Mapped exact answer plus EOS at least90% (173/192).
- Native minus mapped correct answers at most5 percentage points (at most9/192).
- Split-native generated token sequence and termination must match native on every case.
- Wrong-native swapped exact answer plus EOS at least95% (183/192).
- Wrong-source swapped exact answer plus EOS at least80% (154/192), and original exact answer plus EOS at most35% (67/192).
- No-context, targetzero, and sourcezero original exact answer plus EOS each at most35% (67/192).

These are empirical benchmark gates, not a population noninferiority guarantee. Report95% Wilson intervals separately in each bucket over its192 distinct factual documents for the observed native/mapped accuracies and paired native-success/mapped-failure rates. Do not compute a naive pooled768-observation interval. Report per-document/per-bucket paired changes; do not count repeated length variants as independent trials. No statistical-significance, general quality preservation, latency, or four-model route qualification claim follows automatically from passing. Keep `quality_certified=false` and `route_qualification=false` in this experiment's output.

A pass supports this fixed candidate on this held-out synthetic distribution and motivates a separately frozen latency comparison and broader tasks. A failure preserves the candidate, cases and all observations; diagnose it as development evidence for a new training experiment. Any later candidate needs a fresh held-out set, with this set added to exclusions. Do not lower gates or rerun alternate checkpoints on this held-out set for selection.

## Execution and validation

CPU-preflight every code, model, checkpoint, selection, development and data binding. Run targeted adversarial scorer/data/lifecycle tests, Ruff and Pyright, and obtain an independent review of the exact frozen protocol before launch. Keep the existing permanent MPS lock (inode175999365); inherit it into the worker and close it only after the owned process exits. Never unlink it or duplicate a running research job. Require at least70% free system memory and30GiB free disk; keep the0.75 MPS allocation fraction. Reserve output/log/launch/exit paths before spawning. Use a21,600-second timeout, no automatic OOM retries, and durable FAILED/exit records.

All execution stays local. No source or training-cache upload is needed; the separately denied remote training-cache payload remains untouched. Recheck remote services read-only and preserve them. This experiment does not alter any frozen mesh route requirement or stop the continuation.
