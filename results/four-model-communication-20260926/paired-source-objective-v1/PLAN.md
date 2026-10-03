# Paired-source objective study

This is an exploratory Qwen3-4B to Phi3.5-mini development experiment. It does not qualify any mesh route. The source-only receiver and protocol-v2 physical pre-adapter source-zero controls remain required.

The inherited proposal is `../cuda-training-pilot-v1/next-scientific-experiment-proposal-v3.md` (SHA256 `06617cf6722994afca6706abdf78be6b606dbd49833114509f7b18325e85c811`). Use its exact 16 outcome-blind TRAIN cases and regenerate both source variants on the same CUDA Qwen runtime. No MPS/CUDA mixing. The H100 payload awaiting authorization is unrelated and is not used here.

## Stages

1. Capture 32 Qwen prefix caches. The existing immutable CUDA plan validates model/runtime artifacts and the GH200 UUID, protected service and resource limits. Hold the existing persistent lock. Record every source prefix trace and artifact hash. Exit the source process before Phi loads. The capture-only protocol permits no training or qualification.
2. Independently train control and sensitivity arms from the exact failed step4608 parent, fresh AdamW (lr3e-5, eps1e-6, foreach=False, original clipping). Four fixed epochs over the same16 pairs give64 updates per arm. Both arms execute the same teacher and mapped calls. Average CE, KL, normalized cache MSE and ranking over the two variants; coefficients1/1/.02 and ranking0 or1. For direction v, margin=NLL(other source, gold_v)-NLL(matching source, gold_v), per supervised token including the same target EOS. Ranking loss is max(0,1-margin). Backpropagate one variant at a time and release graphs before the next variant.
3. Evaluate the common parent and endpoints on the previously used32 development pairs, with the unchanged frozen scorer. Recompute all6 arms to preserve honest runtime and norm crosslinks. Reused source tensors keep their original capture-plan identity; new mapped tensors carry the actual endpoint SHA and evaluation-plan identity. Do not fake checkpoint step4608 for endpoints. No held-out data or endpoint selection is permitted.

## Prospective definitions before outcomes

The proposal's source-consistent generation change means both original and counterfactual generations exactly match their respective distinct gold answers and acceptable EOS. Require at least16/32 such pairs for sensitivity and at least8 more than control. Record simple output changes separately; they are not a success metric.

Use the frozen scorer's R=(S_mapped-S_source_zero)/S_native. Bind the30 native-valid IDs from the completed original CUDA diagnostic before training. Require sensitivity R>0 on at least24 of those30 and median sensitivity R>=.05. Also require improvement R_sensitivity-R_control>0 on at least24/30 with median improvement>=.05, so a control improvement cannot be attributed to the new term.

Require sensitivity minus control exact+EOS improvement>=8 across64 answers, with at most2 control-correct/sensitivity-wrong original answers. Source-zero exact+EOS must be<=2/32 for each variant, with all original native parity, zero, source-only, finite and immutable-cache gates passing. The fixed30-case set cannot be reduced after outcomes.

For TRAIN fit report positive margins (>0) and fully satisfied margins (>=1) separately on all32 unique directions. The inherited28/32 fit diagnostic uses positive margins. The optional four natural pilot cases are descriptive only; there was no natural-NLL advancement gate in proposal-v3. Broader natural quality remains unproven regardless of this study's result.

Advancement means planning a larger development study, never route qualification or checkpoint promotion. Preserve both failed and successful evidence. Similar gains in both arms support additional exposure rather than the new loss. Failed TRAIN fit calls for a capacity experiment; TRAIN fit without DEV transfer calls for broader training coverage.

## Resource boundaries

Use only the already authorized GH200 task directory. Preserve service PID25085 and the existing lock inode. No source and recipient model coexistence. The frozen CUDA boundary retains64GiB free pre-admission,52GiB allocator,60GiB observed own-process ceiling and30GiB free disk. Capture has a1200-second owned-process timeout; later training/evaluation must declare their own exact limits before launch. A timeout is a failure, not an ETA. CPU tests and capture completion are not quality results.
