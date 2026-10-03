# Objective-ablation descriptive evaluation v1

Status: **prospective evaluation-only completion; no execution yet**.

The original objective-ablation run froze its starting checkpoint and both trained endpoints before opening the fixed 64-case study-DEV cohort. Evaluation then stopped after 24 starting-checkpoint rows because the predeclared native full-versus-cached parity gate required exact argmax identity. The observed failed row had maximum NLL delta `4.76837158203125e-7` and native-to-cached KL `1.0416599138807214e-8`, but a different argmax. The original execution remains a valid failed execution, its gate remains failed, and its DEV cohort is exposed and retired from all future selection.

This bounded study evaluates the same ordered 64 cases against the same three already-frozen checkpoints: starting `0bbb5ecb…`, unchanged-objective `5843ccaf…`, and KL/cache ablation `db9b3839…`. It reuses the existing 576 immutable source captures, Qwen/Phi model identities, rendering, controls, seed, and all source-only and suffix-only proofs. It performs no training, checkpoint selection, data change, threshold change, or relabeling.

For each candidate and case, the native full-prefix-plus-suffix logits remain the common distribution reference. Native cached parity is measured with the original exact-argmax, NLL `1e-4`, and KL `1e-5` conjunctive rule. A failure is saved on the row and in the result but does not abort collection. Mapped arms receive only their mapped cache plus the 64-token suffix; they never receive the native prefix cache. Physical zero is applied before the adapter, shuffled source uses the frozen within-split/bucket donor and resampling proof, and the frozen default mapper copies normalization buffers only.

The postprocessor reports, by prefix bucket and candidate, mean mapped NLL delta, mean KL from native, mapped advantages over physical-zero/shuffled/default controls, and paired differences between candidates. It also reports all original strict-parity failures. These are descriptive statistics. It does not rerun the original decision, choose a winner, qualify a route, certify quality, permit promotion, or change the original failure classification.

Execution requires exact checkpoint/source/code/protocol bindings, unchanged model and adapter manifests, zero optimizer updates on all 192 rows, all 576 source files unchanged, strict-zero CUDA cleanup, the GH200 persistent lock and protected service, and an 1800-second direct deadline. Any execution failure is retained separately.
