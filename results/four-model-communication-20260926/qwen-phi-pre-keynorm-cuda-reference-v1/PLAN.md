# Additive CUDA-reference validation repair

This is a separate attempt; preserve the original pre-keynorm parent protocol e096e08535e4cad6cc2dd567a079aef29881587399785280fee015e43bd8397d, FAILED 10afb13d50cfa4f5820ae5a9f3abf19e55a866733aa5db32be5a5d474d46aa26, two remote feature tensors, and accepted failure closure5d0af210 unchanged. Bind the completed one-third-case diagnostic and its independent acceptance into the new bundle before launch.

Evidence: the frozen third TRAIN case produced bit-identical hooked/native-module/direct-forward/CUDA-formula outputs at all36layers, with exact historical/fresh K/V and raw/gamma roundtrips. The identical formula on CPU had NRMSE2.455705e-5 and maximum error/referenceRMS.012297654, failing onlylayer5 at the unchanged.01 maximum threshold. Thus the CPU computation is an unsuitable reference for this native CUDA parity check on this case. This does not establish generalization, improve any representation, or justify relaxing thresholds.

Change only the validation reference backend: recompute native FP32 variance/rsqrt then FP16 cast-before-FP16gamma multiplication on the same CUDA device as the source model, and copy the reference back to CPU for existing parity statistics. Require CUDA at the production boundary. Keep the CPU-formula comparison as descriptive metadata with its per-layer pass/fail fields; it cannot admit/reject the run. The mandatory native-CUDA parity check retains NRMSE<=.002 and maximum absolute error/referenceRMS<=.01, floor1e-8, on every36layers of all128sourcecases. Fresh/historical K/V guards remain mandatory and unchanged. No bypass on failure.

All four feature arms, including d, treatment T, rotated null R, overlap pooling and hashes, continue to use the original CPU arithmetic and same FP16 hook/FP32 deRoPE boundaries. Numerical regression must prove aligned_features and d bit-identical to the original implementation on passing synthetic cases when given the same captured tensors; changing this validation reference must not change any model input. Statistical code/probe_math/queue/source hooks remain byte-identical. CPU-reference disagreement is neither a failed experiment outcome nor a quality signal.

Use a new remote directory /home/ubuntu/model-mesh-20260926/qwen-phi-pre-keynorm-cuda-reference-v1/ under the existing upload authorization. Reuse the original GH200 lock, protected25085,900s bound and memory ceilings. No MPS, target model, tensor transfer, extra cases, tuning or threshold changes. Create128new remote-only feature files in this attempt and freeze all source evidence before any target sample loads. Hash only these new files once at physical closure; historical and failed-parent tensors remain stat-only/no-rehash. Retrieve metadata once. If any guard fails, preserve the invalid attempt; no automatic tolerance relaxation.

The original plan below is incorporated unchanged except for this explicitly scoped native-parity reference correction, its extra descriptive CPU evidence, additive provenance and new artifact paths. Its A/C/T/R gates, splits, seed, bootstrap, negative NOT_SUPPORTED classification and all-false qualification/promotion flags are unchanged. A negative ends the RMS/pre-normalization branch. A positive permits only a separately frozen receiver experiment, not route qualification.

---

# Native pre-key-normalization source information probe

Status: prospective plan only; no implementation, upload, or GPU run. Complete independent plan review before implementation.

## Evidence and question

The prior source-RMS restoration experiment is invalid and must remain unchanged: its first case failed the fixed .01 maximum error/reference RMS guard. The independently accepted one-case decomposition found identical fresh and historical K/V, maximum per-layer normalized RMS error .000383952, but maximum element error/reference RMS .0290826; native FP16 hook-post multiplied by RMS alone reached .0260675. Never relax that parent guard or reinterpret its failed run as a scientific negative/positive.

Ask a NEW source-representation question: does direct access to the native pre-key-normalization projection improve linear prediction of Phi keys? This input is not available from the existing normalized KV cache. It requires a sender hook/new source representation; a positive diagnostic cannot certify current cache-only transport or route quality. The existing source-only receiver proof and protocol-v2 controls remain untouched.

## Fixed data and native domain

Reuse the same128historically exposedTRAIN articles:32FIT/32SELECTION/64OUTER, eight previously fixed positions, all32Phi layers, unchanged primary-monotone source map and layer0anchor, unchanged semantic overlap. OUTER is held out only within this experiment, not fresh DEV. Source feature selection and alignment must be fixed before reading target tensors. No target model, new DEV, optimizer, target prefill or decoded answer. Use original FP16 SourceRuntime/eager execution/model/tokenization and frozen source dtype/buffer manifests.

Before any scoring, all128 source forwards must pass the original fresh-versus-historical K/V guards (NRMSE<=.002, max error/reference RMS<=.01, RMSfloor1e-8), and native keynorm model-order formula/hook geometry/finite checks. Historical V remains bit-identical in all arms. Keep original input stat bindings; no historical tensor rehash. Do not apply or relax the abandoned oldK*d-to-rawgamma restoration identity guard: this experiment never defines its treatment as oldK*d. Record its failure as prior evidence, not a repaired result.

## Four equal-width source arms

Per native pre-keynorm input u and learned gamma, define d=sqrt(mean(float32(u)**2)+epsilon), in the actual36layer/8head/128dim source shape.

A: literal historical de-RoPE K + historical V.
C: the actual native FP16 k_norm HOOK OUTPUT, already pre-RoPE, packed directly into source-content coordinates + historical V. Do NOT apply inverse RoPE to this hook output. This nuisance control removes cache rotary-rounding effects; it is an auxiliary source feature, not reconstructed historical cache.
T: float32(u)*float32(gamma), captured directly before normalization, + historical V. No normalization inverse or oldK*d restoration.
R: T/d multiplied by a one-token cyclic rotation of d within the validated single semantic document, retaining T's per-token key direction while permuting scalar magnitudes; all operations FP32. Preserve per-layer/head magnitude multiset; unchanged V.

Apply the identical fixed overlap AFTER defining these arms; same two2048blocks (4096features) for every arm. Keep anchor-only and FIT-target-mean descriptive references. No clipping/outlier removal/parameter tuning. Record source magnitude distributions and numerical conditioning. Preserve the frozen source/model/input identities and hook feature hashes. Before freeze, retain one REMOTE-ONLY `probe_features/<case_id>.pt` per ordered case. Its dictionary contains schema, case/article/source-input-ID hash, epsilon, contiguous CPU FP32 d[36,tokens,8], and contiguous CPU FP32 aligned_features[4,2,32,8,2048] in fixed arm order[A,C,T,R]/block order[primary,anchor]. This is approximately2GiB of aligned features plus small d tensors, generated remotely and never transported. d plus the historical normalized cache alone cannot exactly recover native T after the demonstrated FP16 information loss; saved aligned blocks permit exact model-free scoring replay without rerunning Qwen.

Collect only an ordered128row JSONL binding manifest: case/split, original source+sample stat identities, render/alignment/probe-position hashes, newfile path/bytes/SHA, tensor shapes/dtypes/canonical hashes, gamma+epsilon manifest hash, pre-overlap/post-overlap A/C/T/R hashes and bit-identical historical-V hash, plus per-layer/head d summaries/quantiles/floor counts. R preserves the multiset of d scalars; do not claim it preserves actual gamma-weighted key-vector norms, which also depend on direction.

Keep ordered per-article R² for every split/layer/arm/channel; lambda, FIT-normalization-stat hashes/summaries; Gram rank/condition/effectiveDOF; sharedbootstrap-index hash/seed; rawgates/allfalseflags. Physical closure hashes each of the128 NEWfeaturefiles once and stats/crosslinks historical inputs without content rehash. Bind model manifests/resources/cleanup/PIDs/lock/service. T-versus-C changes both the normalization boundary and its FP16 rounding; T-versus-R is the precision-matched magnitude-association contrast. No pure magnitude-only causal or cache-only deployment claim.

## Fitting and gates

Use the unchanged accepted probe_math.py per-coordinate FIT normalization (floor1e-6), target centering and FP64 dualridge, lambda=.01 mean FIT Gram diagonal, deterministic CUDA/TF32off. First FIT32->SELECTION32, then refit64->OUTER64 once, all32layers. Source transformations above independent of targets; each arm uses its own FIT-only standardization.

On BOTHsplits require T beat BOTH A and C in key article-macro R²: mean gain>=.02, paired-article bootstrap95% lower>0, and strictly positive K gain in>=20/32layers. Against BOTH baselines require V mean gain>=-.01 and V paired bootstrap95% lower>=-.01. Require T-R key mean gain>=.01 and paired bootstrap95% lower>0. Use10000 bootstrap samples, seed2026100214, shared article indices across all arms/layers/channels. Report all raw scores and C-A nuisance differences; C-A is not mechanistic support. No posthoc tolerance changes or subset selection.

A pass means only NATIVE_PRE_KEYNORM_INFORMATION_LINEAR_SIGNAL; otherwise NOT_SUPPORTED. Every qualification/promotion/winner flag remains false. A negative ends this RMS/pre-norm research branch; a positive only justifies a separately predeclared receiver experiment on fresh DEV with physical source-zero/shuffle/matched-untrained controls/native parity and original route-quality gates. No full receiver training is queued by this PLAN.

## Authorized execution

Only authorized GH200 task directory, after existing jobs/artifacts/capacity and immutable payload hashes are checked. Original lock/device/inode and protected25085;50GiBfree/44GiBallocator/48GiBownGPU/64GiBhost/900schild. No localMPS. Independent plan, focused implementation checks, exact installed CPU imports and launch review. Collect only small metadata once; no historical tensor rehash or tensor transport. Preserve failed evidence and strict cleanup/absentPIDs/original lock/service closure.
