# Next scientific experiment v2: controlled paired-source objective ablation

This proposal supersedes v1. The CUDA pilot's `selection.json` was an inert runtime byproduct: **no quality checkpoint was selected**. The common initialization below is the exact bound step-4608 parent used by the pilot, not a selected step 0.

## Question and hypothesis

The completed runtime pilot established finite FP32 adapter training, but its four factual smoke cases moved from mapped 1/4 at initialization to 0/4 after 64 updates, while natural-document mean NLL excess moved from 0.44636 to 0.52779. The separate frozen 32-case counterfactual development diagnostic found native generations changed on 32/32 source swaps while mapped generations were unchanged on 27/32; all 30 native-valid cases had weak normalized mapped response.

Test one hypothesis: **the CE+KL+MSE objective permits a source-insensitive shortcut, and an explicit same-query counterfactual ranking term can make the mapper use factual changes present in the source cache.** A matched control separates the objective from additional updates. Failure to fit controlled training pairs would support investigating the mapper/source representation; training-pair fit without development transfer would instead implicate coverage or generalization. Neither result alone establishes causality.

## Required input preparation

Use only factual TRAIN cases from the pilot's predeclared 64-case schedule: comparison 7, lookup 4, prose 7, relation 11, natural 35. Before any model load, take the lexicographically first four geometry-eligible case IDs per factual category, yielding 16 cases. Eligibility is outcome-blind and must be frozen before training.

Each selected case already contains one original document/answer and a controlled counterfactual document/answer for the **same instruction and question**. Reuse the frozen renderer and the checks in `counterfactual-logit-diagnostic/tokenizer_prepare.py`: original and counterfactual source and target renderings must have identical cache/content shapes, prefix token count, token positions, attention-mask geometry, suffix IDs, empty IDs, and valid answer-token boundaries. Require different nonempty gold answers and bind both rendered token-ID hashes. If four eligible cases do not exist in every category, the experiment is not ready; do not relax geometry or substitute cases based on outcomes.

The existing pilot inventory has original scheduled Qwen captures only. A separate reviewed capture protocol must generate exactly 16 counterfactual Qwen source caches from the bound TRAIN metadata and already approved public Qwen model/runtime on GH200, verify case/variant/token hashes, then release the source model before Phi loads. This is new generated evidence, not an H100 upload or reuse of the development diagnostic. Existing source tensors, metadata, and checkpoints remain immutable.

## One matched experiment

Run two sequential arms from the identical step-4608 parent with fresh optimizers. Each arm performs 64 updates: four fixed epochs over the same 16-case order. Every update uses the original and counterfactual source caches with the same query and their respective native target teachers.

- **Control:** unchanged CE=1, KL=1, MSE=.02, optimizer, clipping, dtypes, and kernels.
- **Sensitivity arm:** the control objective plus a symmetric token-normalized ranking loss. For each pair, the original gold must score at least one nat/token higher with the original source than with the counterfactual source, and conversely for the counterfactual gold. Fix coefficient 1.0 and margin 1.0 before execution.
- Both arms execute the same own-source and crossed-source forwards and record the same ranking statistics; the control uses coefficient zero. Thus source, query, length, category, masks, and forward count cannot identify the desired branch.

Evaluate the common parent and both endpoints on the exact frozen 32-case counterfactual **development diagnostic**, plus the exact eight pilot development cases as a small factual/natural guard. These cases are reused exploratory development evidence, not pristine held-out data. They cannot select or promote a checkpoint. Preserve full-native/split-native parity, physical pre-mapper source-zero, target-zero, no-context, frozen Phi, source-only mapped forwarding, cache immutability, exact+EOS, and token-preference evidence.

## Prospective exploratory decision rule

The sensitivity hypothesis earns a larger separately planned development study only if, versus the fresh matched control, all hold: source-consistent mapped generations change on at least 16/32 diagnostic pairs and at least eight more pairs than control; on the 30 previously native-valid cases, at least 24/30 preference shifts have the native direction and median native-normalized response is at least 0.05; combined original+counterfactual exact+EOS improves by at least 8/64, original exact+EOS loses at most 2/32, and the four natural-document mean NLL excess worsens by at most 0.05; source-zero exact+EOS is at most 2/32 per variant and all frozen parity/zero controls pass.

If both arms improve similarly, exposure rather than the added term explains the result. If the sensitivity arm has positive final margins on at least 28/32 unique TRAIN directions but misses development criteria, investigate generalization. If it misses 28/32 despite finite nonzero gradients and verified updates, stop objective tuning and test mapper capacity/source information. All thresholds are prospective exploratory criteria on reused development cases. No outcome qualifies a route, changes the 0/48 status, or authorizes held-out screening.

## Conditional resource estimate

The prior 64-update training segment took about 155 seconds, but paired/crossed forwards, a new Qwen counterfactual capture stage, controls, model transitions, and durable verification add unmeasured work. Use 155 seconds only as a lower-component observation. Run arms sequentially under a newly reviewed GH200 admission, existing lock/process ceilings, and zero-allocation cleanup; budget two adapter endpoints plus journals, but derive the final disk/VRAM/time bounds from a CPU inventory and a small execution check. Do not promise the earlier 15-minute bound.

Evidence: pilot schedule SHA-256 `748c3550a42495f1223f90bb8b5100ee1c256e4e78ecb010771189fe525dca3f`; pilot result `01e3d134609425d239c340ce76616b885427b0592c343f2a88b6246b42e7e4c6`; counterfactual development score `930af7d8566cd2ef1864f177dfdec3df1614f1d78bab200d6ced12b02eecd8f0`.
