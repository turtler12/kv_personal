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
