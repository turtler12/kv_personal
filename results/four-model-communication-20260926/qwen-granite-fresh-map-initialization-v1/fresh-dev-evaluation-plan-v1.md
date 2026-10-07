# Fresh DEV64 paired evaluation plan

Status: prospective and blocked. This plan authorizes no build, upload, tensor read, GPU run, or outcome access. It implements only the already approved **Fresh paired evaluation** section of `PROPOSAL.md`. Freeze is allowed only after independent acceptance of both fresh `00960` endpoints and the frozen DEV64 source capture.

## Fixed scientific contract

Evaluate exactly two candidates, sequentially, in this order:

1. `fresh_normalized_depth_endpoint_00960`
2. `fresh_evaluated_direct_primary_monotone_2ff7d727_endpoint_00960`

Use the frozen DEV64 cohort (`32` approximately-256 and `32` approximately-512 cases) in its accepted order. Both candidates must receive identical case IDs, article hashes, source tensors, target IDs, deterministic within-bucket donors, native references, score domains, and scorer. Each case scores exactly `64` tokens. Source transfer remains source-only and Granite execution remains cached-suffix-only; target prefix K/V, target hidden states, and oracle prefills may not enter a mapped or zero path.

For every candidate/case retain exactly `native_cached`, `mapped_correct_source`, physical pre-adapter `physical_source_zero`, deterministic within-bucket `wrong_source`, and route-matched `seeded_untrained`. Preserve all failures and outliers. No layer ranking, case exclusion, retuning, outcome-conditioned retry, or additional quality claim is allowed.

The per-bucket relative gates are unchanged:

1. mean `KL_normalized - KL_direct >= 0.10`;
2. direct KL is strictly lower on at least `20/32` cases;
3. mean direct-minus-normalized native-relative NLL delta is at most `0.05`;
4. at most `8/32` cases have NLL degradation greater than `0.10`;
5. direct strictly beats physical zero, wrong source, and its route-matched seeded control in both KL and NLL on at least `20/32` cases;
6. native parity passes `32/32` for both candidates with KL at most `1e-5`, absolute NLL delta at most `1e-4`, and `64/64` argmax matches.

Mean mapped-native KL and mean native-relative NLL gap at most `0.02` remain separate descriptive absolute references. Missing either reference prevents qualification. These references and all relative thresholds must be encoded before any DEV tensor is read.

## Smallest additive evaluator seam

Fork the accepted direct-map evaluator structure, retaining its reviewed model loading, rendering, scoring, trace/proof, resource, cleanup, launcher, and collector boundaries. Make only these scientific changes:

- Replace historical `03456` checkpoint inputs with the two independently accepted fresh `00960` endpoints. Strictly bind each endpoint's accepted result, metadata, physical closure, map label/SHA, step `960`, initialization manifest, fresh optimizer lineage, tensor SHA, and same-FD stat identity. Hash no historical tensor; each new endpoint must already have its one accepted finalization hash and is only stat-checked here.
- Replace the historical source capture with the future independently accepted fresh DEV64 source capture. Bind its selection, result, physical closure, source manifest, and ordered stat inventory. Read exactly those 64 source tensors during evaluation; hash, copy, and transport none of them.
- Replace disk-backed native references with `native_references_in_memory`. Produce exactly one Granite full-forward logit tensor for each of the 64 cases, as in the accepted evaluator; validate shape `[1,64,49159]`, FP32, finiteness, and target-ID/domain binding, then freeze a metadata-only manifest before either candidate begins. The freeze proof may compute one reviewed canonical content digest directly over each newly created in-memory CPU tensor. That digest is not a file hash: there is no serialization, tensor file, historical-tensor hash, copy, or transport. Retain the 64 CPU tensors in RAM through both candidates. Candidate-specific native cached/full parity remains part of each candidate/case scoring row, where the accepted evaluator already performs it; native-bank construction adds no cached-prefix forward and no resource row beyond the fixed 64 native-generation rows.
- Replace the historical seeded checkpoint loader with a reviewed `construct_seeded_route_controls` helper. Reset CPU and visible-CUDA RNG to seed `2026100222` at the same boundary for each control; construct two fresh adapters from the same constructor; record the pre-route floating-state manifest; install only the exact accepted normalized route or evaluated direct route; and require byte-identical floating state, exact but distinct selected buffers, frozen parameters, evaluation mode, no optimizer, and no checkpoint input. The helper must use the reviewed exact-route initializer (`777a0c7a...`) and reject the historical primary-monotone route.
- Keep candidate execution sequential. For each case, load only the correct and deterministic wrong source payloads, score all fixed controls, persist scalar/proof metadata, and promptly release case source/cache/logit intermediates. The native CPU bank remains the only all-case tensor residency.
- Remove native tensor records from the tensor-file inventory. Success must state `new_tensor_files_written=0`, `native_reference_tensor_files=0`, `native_reference_file_hashes=0`, `persisted_native_reference_bytes=0`, and `historical_tensor_files_hashed=0`. Any in-memory content digest belongs only to the native-bank metadata freeze proof and must not be represented as a tensor-file hash.

This is an additive evaluation path; the accepted evaluator and all accepted artifacts remain immutable.

## Resource and deadline projection

The accepted direct-map evaluation completed the same `2 x 64` candidate-case topology in `279.2838089466095` seconds. Keep the fixed `600`-second outer and `480`-second inner deadlines; the accepted run leaves `200.7161910533905` seconds of inner headroom. Native-reference generation and candidate scoring remain the same numerical workload. Removing 64 tensor serializations is not used to lower the deadline or memory caps.

One FP32 native tensor is `64 * 49159 * 4 = 12,584,704` bytes. All 64 tensors require exactly `805,421,056` bytes. Set a hard `1,073,741,824`-byte CPU resident-native cap. The 64 target-ID vectors require `32,768` bytes as int64. The future accepted source capture must supply an exact maximum source payload size; freeze must prove that the correct-plus-wrong per-case residency, native bank, metadata, and runtime overhead fit the unchanged caps. No unmeasured lower peak is assumed.

Keep the accepted GH200 UUID and lock plus deterministic algorithms, disabled TF32, 44-GiB allocator cap, 43-GiB process-GPU cap, 64-GiB RSS ceiling, 64-GiB host-available floor, and 30-GiB disk reserve. The accepted run observed maxima of `36,236,689,408` own GPU bytes, `35,525,754,880` peak reserved bytes, and `4,291,887,104` RSS bytes. Resource rows remain exactly `199`: target-model-loaded (`1`), native generation (`64`), native-bank-frozen (`1`), two candidate sequences of loaded + 64 cases + complete (`132`), and completed (`1`).

## Freeze and stop gates

Before implementation freeze, require independent review of the evaluator, launcher, collector, operator, resource projection, and exact payload; CPU validation must prove DEV tensors are not loaded, Torch is imported without CUDA initialization, endpoint/source tensors are not hashed, and all prerequisite bindings are exact. Before dispatch, require accepted endpoint and source-capture artifacts, a fresh capacity/lock receipt, exact installed bytes, and a physical closure plan that retains no native tensor.

Stop without GPU execution if either endpoint or capture acceptance is absent, any fixed identity/order/control differs, the two seeded controls do not have byte-identical floating state before route application, the source-pair or native-bank residency cannot be bounded under the caps, or any numerical gate differs from `PROPOSAL.md`.
