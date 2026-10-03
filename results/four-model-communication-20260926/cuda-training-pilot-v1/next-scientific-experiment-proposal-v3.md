# Next scientific experiment v3: controlled paired-source objective ablation

This proposal supersedes v2. The pilot's `selection.json` was an inert runtime byproduct: **no quality checkpoint was selected**. Both arms below reset to the exact bound step-4608 parent.

## Hypothesis

The CUDA pilot established finite FP32 adapter training, but its factual smoke moved from mapped 1/4 at initialization to 0/4 after 64 updates. The separate 32-case counterfactual development diagnostic found that native generations changed for 32/32 source swaps while mapped generations were unchanged for 27/32; all 30 native-valid cases had weak normalized mapped response.

Test whether CE+KL+MSE permits a source-insensitive shortcut and an explicit same-query counterfactual ranking term makes the mapper use factual source changes. A matched control separates the objective from more updates. Failure to fit controlled TRAIN pairs points toward mapper/source representation; training fit without development transfer points toward coverage or generalization. Neither result alone proves causality.

## Controlled TRAIN inputs

Use factual cases only from the pilot's predeclared schedule: comparison 7, lookup 4, prose 7, relation 11. A CPU audit found all 29 geometry-eligible. Freeze the lexicographically first four IDs per category before training:

- comparison: `mesh-comparison-16-8b5ea9aeb2ecdec34190d892`, `mesh-comparison-16-9ef0a2fe94f9d69b50343b09`, `mesh-comparison-16-bfe1ee0edb707ed7544b0fbd`, `mesh-comparison-32-2cba586ed54406a464bf56c0`
- lookup: `mesh-lookup-16-d0862dc68259fba4f25083bb`, `mesh-lookup-32-15c17142544ed089ee428679`, `mesh-lookup-32-3d5dc80ea9c748d5b0929649`, `mesh-lookup-32-a269620f9b38d4fba922eca7`
- prose: `mesh-prose-16-4b8204bfa36ead9589aee93b`, `mesh-prose-32-193f922aee54f5067430367d`, `mesh-prose-32-62b09c5ac813e771e55e2471`, `mesh-prose-32-635d72e5b2dbe7e9ca494d5d`
- relation: `mesh-relation-16-6aba0424be5feaadeb3220b1`, `mesh-relation-16-78b16ecd91a4ef93b61a9a71`, `mesh-relation-16-9cff6f3fbd68ffc8f544ba93`, `mesh-relation-16-9e61fb4abed75000a6b33c6f`

Each case supplies original and counterfactual documents/answers for the same instruction and question. Reuse the frozen renderer and `counterfactual-logit-diagnostic/tokenizer_prepare.py` checks. Require identical source and target cache/content shapes, prefix counts, positions, masks, suffix IDs, empty IDs, and valid answer boundaries; require distinct nonempty golds and bind all token-ID hashes. Any failure stops preparation.

The pilot's 65 original Qwen captures came from MPS. Mixing them with new CUDA counterfactual captures would confound fact variant with platform numerics. A separately reviewed GH200 capture protocol must regenerate **both** variants with the identical bound CUDA Qwen runtime: 32 caches, one original/counterfactual pair per selected case. Bind runtime/model, case, variant, tokens, geometry, hashes, and bytes; release Qwen before Phi loads. Preserve the 65 MPS captures as provenance and never mix them into this experiment. This requires no H100 transfer.

## Matched experiment and controls

Run two sequential arms from the common parent with fresh optimizers. Each performs 64 updates, four fixed epochs over the 16 cases. Every update uses both source variants, the same question, and their respective native Phi teachers.

- Control: unchanged CE=1, KL=1, MSE=.02, optimizer, clipping, dtypes, and kernels.
- Sensitivity: control objective plus symmetric token-normalized ranking loss. Each gold must score at least 1 nat/token higher with its matching source than the other source. Fix coefficient 1.0 and margin 1.0.
- Both arms execute identical own-source and crossed-source forwards and record identical statistics; control uses ranking coefficient zero. Question, geometry, category, masks, and forward count alone cannot identify the branch. Changed source fact content is the intended signal.

Evaluate the parent and endpoints on the frozen 32-case counterfactual **development diagnostic**. The eight pilot development cases may be repeated only as an optional small regression guard; repetition does not certify natural-text quality. Retain native/split-native parity, physical pre-mapper source-zero, target-zero, no-context, frozen Phi, source-only forwarding, cache immutability, exact+EOS, and token-preference evidence. These are reused exploratory development cases, never pristine held-out evidence or checkpoint-selection inputs.

## Prospective exploratory decision

Advance only to a separately planned larger development study if sensitivity versus fresh control has: source-consistent generation changes on at least 16/32 pairs and eight more than control; native-direction preference shifts on at least 24/30 native-valid cases with median normalized response at least 0.05; combined exact+EOS gain at least 8/64 with original loss at most 2/32; and source-zero exact+EOS at most 2/32 per variant with every parity/zero gate passing.

Similar improvement in both arms means exposure, not the new term. Positive margins on at least 28/32 unique TRAIN directions without development transfer means investigate generalization. Missing 28/32 despite finite gradients and verified updates means stop objective tuning and test mapper/source capacity. No result qualifies a route, changes 0/48, promotes a checkpoint, or authorizes held-out screening.

## Conditional resources

The complete pilot took 155.443 seconds; its 64 update durations sum to 78.369 seconds. Neither bounds this study because paired forwards, 32 new captures, controls, model transitions, and verification add unmeasured work. Use sequential arms, fresh GH200 admission, existing locks/ceilings, and zero-allocation cleanup. Derive disk, VRAM, and runtime bounds from an exact inventory and small execution check; make no hard duration commitment.

Bindings: schedule `748c3550a42495f1223f90bb8b5100ee1c256e4e78ecb010771189fe525dca3f`; pilot result `01e3d134609425d239c340ce76616b885427b0592c343f2a88b6246b42e7e4c6`; counterfactual score `930af7d8566cd2ef1864f177dfdec3df1614f1d78bab200d6ced12b02eecd8f0`.
