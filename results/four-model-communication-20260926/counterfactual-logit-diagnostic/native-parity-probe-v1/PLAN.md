# Native parity probe v2

This is a diagnostic-only protocol with a CPU-verified implementation. It does not authorize GPU execution, change the frozen `0.01` token-log-probability or `0.02` preference-delta references, certify quality, or permit promotion. The case is deliberately post-selected from the completed 384-row `mps-v2` result, so its evidence can localize a mechanism but cannot estimate prevalence or qualify a route.

## Frozen selection

Bind the finalized raw rows, score, completion marker, protocol v4, selection v4, and tokenization v1 listed in `protocol-proposal-v2.json`. For every `(case_id, variant)`, recompute the maximum absolute `split_native` versus `full_native` per-token log-probability difference across both gold teachers. Sort by descending difference, then case ID, then `original` before `counterfactual`. The unique first item is:

- case `mesh-comparison-16-202d38cae3300b616fd2df50`
- variant `counterfactual`
- observed selection metric `0.15059423446655273`
- target prefix 442 tokens, suffix 31 tokens
- teachers: original content `[1034, 284]`; counterfactual content `[301, 309, 562]`; append EOS `32007`

Selection must be recomputed from the bound rows before any model import. A mismatch blocks execution.

## Paths and inventory

Measure both gold teachers twice through five paths:

- **A — full:** one forward over prefix, suffix, and teacher content.
- **B — live split:** a fresh prefix-only forward retained on device, immediately followed by suffix and teacher content. It never crosses CPU.
- **C — current reconstruction:** one shared prefix-only forward is copied as the current immutable CPU FP16 artifact, then reconstructed with `DynamicCache(ddp_cache_data=...)` without config. Each score gets a fresh clone.
- **D — config-aware reconstruction:** use the exact same CPU K/V bytes as C, reconstructing with `DynamicCache(config=model.config)`. C and D input K/V must be bitwise identical.
- **E — full-derived prefix:** slice the first 442 K/V positions from every layer of the corresponding A returned cache, rebuild a config-aware prefix cache, then forward suffix and teacher content.

There are **20 scored teacher forwards plus 5 prefix-preparation forwards, 25 model forwards total**. The five preparations are four fresh B prefills and one shared C/D prefill. E reuses its corresponding A output and adds no preparation forward.

Treat dependent A/E as one block and rotate the four blocks `AE`, `B`, `C`, `D`:

1. original repeat 1: `A,E,B,C,D`
2. counterfactual repeat 1: `B,C,D,A,E`
3. counterfactual repeat 2: `C,D,A,E,B`
4. original repeat 2: `D,A,E,B,C`

B preparation occurs immediately before B, and B consumes that exact live cache object. Every C/D call uses a fresh nonaliased cache from the same immutable artifact; C uses the frozen `CacheArtifact.new_cache` path and D differs only by adding `config=model.config` to `DynamicCache(ddp_cache_data=...)`. Every E cache is fresh and has exactly one corresponding A parent. B–E must preserve their immutable prefix while legal suffix tokens append.

B preparation occurs immediately before B. The proposal JSON freezes every preparation and scored event in physical order. Missing, duplicate, extra, or reordered events fail the run.

## Evidence contract

Every forward records a unique instance ID; exact input IDs/hash and shape; model/device/dtype/autocast state; cache class, identity, and length before/after; explicit position IDs and cache positions; external attention-mask absence or value; and the derived per-layer mask shape, dtype, and digest. Positions must equal the full absolute positions implied by the prefix length. No padding is introduced.

Labels are exactly `content_ids + [32007]`. A receives `prefix + suffix + content`; B–E receive `suffix + content`; scoring takes the last `len(labels)` logits. Record every selected-token logit and FP32 log-probability. For every scored position in all 20 scored forwards, retain a content-addressed FP32 full-vocabulary logit vector, its digest, shape, dtype, and selected-token value. FP32 conversion occurs before `log_softmax`, matching the completed runtime; it does not claim the underlying FP16 model computation was FP32.

For each layer, record K/V shape, dtype, stride, digest, concrete cache-layer class, constructor/config digest, norm, and pairwise max/RMS differences. Prove C and D receive identical K/V bytes and prove the CPU round trip preserves those bytes. B/C attribution is conditional on independent B and shared-C prefills producing bitwise-equal prefix K/V; otherwise report an input-variance confound. Preserve A-derived, live-B, and shared-C/D prefix evidence separately.

Report repeat variation and A/B, B/C, C/D, A/E, and live-B/full-A-prefix K/V comparisons. The unchanged `0.01` and `0.02` values are descriptive overlays only and cannot pass or fail another experiment.

Interpretation is bounded:

- B/C separates the live cache from CPU/artifact reconstruction; C/D then isolates the cache-class/config portion while holding bytes fixed.
- Comparing live-B prefix K/V with A's prefix slice tests prefix-only versus full-shape K/V computation.
- A/E tests whether full-derived prefix K/V closes the split-continuation gap.
- Repeat differences bound run variance.
- A/E disagreement is not uniquely an attention-mask effect. Query shape, projections, normalization, MLPs, the output head, or other execution-shape behavior may contribute.

## Gates and resources

Before GPU use, validate the bound kernel-probe independent review and release. They preserve a completed, independently evaluated expected failure and assert all recorded processes exited. This probe still requires its own independent protocol review, CPU implementation verification, immutable launch plan, and launch review.

Bind Transformers 4.57.3, Torch 2.9.1, and the exact installed `modeling_phi3.py` and `cache_utils.py` source hashes. Use the existing nonblocking shared MPS lock. Keep MPS memory fraction `0.75`, FP16, eager attention, 30 GiB disk, 2 GiB cache, and 4 GiB spool limits. Load only the Phi recipient. Do not start a source stage, read or mutate source artifacts, contact the network, or upload results. Retain one canonical 173,801,472-byte C/D prefix plus at most one pending A/B comparison snapshot. Account every live CPU/GPU clone before allocation under 2 GiB, release unit-local caches and logits after durable writes, and keep the spool below 4 GiB.

## CPU verification before launch

Pure CPU tests must recompute selection and tie ordering; validate the exact 25-event inventory and dependencies; reject token, hash, teacher, repeat, cache, position, mask, dtype, and instance drift; exercise live/current/config-aware/full-derived cache construction with tiny tensors; prove C/D byte identity; recompute all comparisons; and verify the original descriptive thresholds remain unchanged. Ruff and Pyright must pass. The implementation and tests must then be hash-bound and independently reviewed.

Outputs are raw forward records, prefix-K/V evidence, a diagnostic score, and an immutable terminal marker. All outputs retain `quality_certified=false` and `promotion_allowed=false`.
