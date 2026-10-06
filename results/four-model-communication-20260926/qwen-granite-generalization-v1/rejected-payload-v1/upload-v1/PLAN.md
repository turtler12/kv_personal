# Qwen3 → Granite: fixed held-out generalization probe

Prospective study selected after the independently accepted corrected 64-update TRAIN fit and before reading any OLMo coverage-extension DEV outcomes. This plan is frozen before implementation; GPU launch still requires verified code, a hash-bound payload, actual CPU validation and fresh capacity/ownership admission. Independent proposal: /root/parallel_fit_review.

## Question and fixed candidates

Does the accepted 64-update translator improve held-out prediction fidelity compared with its initialized-start checkpoint? This is evaluation-only: zero new TRAIN articles and zero new updates. Historical TRAIN remains exactly16initializer+4fit articles. No checkpoint selection, reseeding, adaptive extension, retry based on outcomes, or new fitting.

Use accepted `qwen-granite-adapter-fit-map-retry-v1`, physical closure00d1da66511d4747a4bd7d1ed0dcd041040759d83aa24f2483b81ea41dbd2a49, result2f90b5cfdeeafe36da49139c3a5d4756eda7c5625e2505441df3ce2b206cb827 and independent acceptance. Initialized-start step0:278287609B/SHA9d089474108b65b3d9593fddded778d3fb3cfa6e4e9230be0959b1571a41605e. Fit-endpoint step64:278287545B/SHA0a4ef148ca330a493d107d6e36d914a1f813b934e0a4fa459190b20ff3e3e620. Seeded-untrained is control only:278287609B/SHA097cb1f6192fc6755de3f675b61df60aa356815f6bca258c513fe1c5c3a61cf3. Allthreecheckpoints remain in the accepted GHstudy; stat-only lineage checks, no historical tensor hashing/transport.

Qwen3-4B-Instruct-2507 FP16load→FP32execution, Granite3.3-8B BF16load→FP32execution, exactly accepted revisions/artifact manifests. Adapter source36×2048,target40×2048,rank256,residual64,seed2026100222. Bind corrected selected-layer helper a93dc942903284e0bd0f36b02ee236f57ecaa68d7e8408d653d55f2edb2d55aa and pre-model mapping guard. Target-to-source map is round(i*35/39), exactly [0,1,2,3,4,4,5,6,7,8,9,10,11,12,13,13,14,15,16,17,18,19,20,21,22,22,23,24,25,26,27,28,29,30,31,31,32,33,34,35].

## Held-out cohort and source-only execution

Reuse only the frozen64 DEV article/render/donor definitions in olmo-granite-coverage-extension-v1/data-v1/cases-v1.json SHA349df740d1fea4ca2a0bfb42afc34ccc9801e7e306efe051664fe8c62347d5fb.32approximately256token cases+32approximately512,8perquartile perbucket. Independent metadata replay found zero case-ID/article overlap with Qwen fit20 and coverageTRAIN2048, exact64donor bijection, no self/samearticle/crossbucket donors. Recheck and bind this separation in the producer. Preserve validation_ids order and frozen wrong_source_ids/evidence; never regenerate donors or use nonexistent validation_order_sha256.

Capture64fresh Qwen prefixes on GH, then release source model before Granite. Create64fresh Granite native references and freeze them before evaluating either candidate. Both candidates use identicalcaseorder/nativefiles/donors/controls. Never reuse OLMo source/adapter/control tensors, H100 native/evaluation tensors, or OLMo outcome measurements. Rerender Qwen+Granite and bind actual tokenizer/alignment digests against frozen definitions. Five arms: native_cached, mapped_correct_source, physical_source_zero (physically zero source tensors before the adapter), within_bucket_wrong_source with Qwengeometry/resampling, seeded_untrained. Preserve protocol-v2 controls and cached-suffix-only transferred-arm proof.128candidate rows;64continuationtokens each.

## Predeclared gates

Apply unchanged original route comparator arithmetic, separately in each32casebucket. Require mean(KL_start−KL_endpoint)>=0.10;>=20/32KLimprovements;mean(endpoint−start)native-relativeNLLdelta<=0.05;<=8/32cases withNLLdegradation>0.10;endpoint strictly beats allthreecontrols in bothKL andNLL on>=20/32samecases. Bothcandidates must pass all32nativeparityrows:KL<=1e-5,absNLLdelta<=1e-4,argmax64/64;rejectKL<−1e-5. Finite values/model/checkpoint invariance/sourceproof/cleanup are validity gates before scientific classification.

SUPPORTED onlyif allgates bothbuckets;HARMFUL_TRADEOFF onlyif bothKLgates bothbuckets pass andanNLLpreservationgatefails;otherwiseNOT_SUPPORTED. Retain separate descriptive absolute references meanKL<=.02 and native-relativeNLL<=.02. Relative success plus absolute failure remains unqualified. Allfivequality/qualification/route/promotion/winner flags remainfalse regardless; this diagnostic cannot complete48routecertification.

## Resources, evidence and interpretation

Use authorized GHroot /home/ubuntu/model-mesh-20260926/qwen-granite-generalization-v1/, noexisting-artifact overwrite. Fresh current process/GPU/lock/service baseline required: original protectedPID25085 was present at successfulfitcollection butabsent in two later snapshots; no service mutation/restart/delete is authorized by this plan. Freeze correct current owner expectations rather than inheriting a stale PID. Preserve original lock identity/device and allunrelatedprocesses. Retain existing admission/allocator/ownGPU/RSS/hostmemory/diskreserve caps; predeclare an exact conservative newtensor budget from actual64prefix lengths before launch.1800outer/1680inner bounds unless reviewed prelaunch feasibility requires a separately documented operational correction.

Verify exact128newphysical tensor paths(64source+64native), rejectextras/symlinks before thefirsthash; verifynewfiles once under600s bound, stat3acceptedcheckpoints only, zerohistoricalhashes/no tensortransport. Metadata-only collection. Preservefailed evidence; noimplicitreruns.

A commonarticlebenchmark makes cross-route results correlated and descriptive. It is not independent replication or source-family causality. OLMo outcomes must not choose this cohort, gates, checkpoints or retries. Freeze implementation/payload before reading any OLMo coverage-extension DEV outcomes. Whole-task status remains0/48qualified.
