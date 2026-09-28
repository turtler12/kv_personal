# Independent review and response

Reviewer: native critic /root/alignment_opt_review, before integration.
Initial verdict: REJECT pending concrete API and benchmark contracts.

Findings: sparse/GEMM accumulation order and MPS determinism were unspecified;
mesh needed coalesced FP32 arithmetic and no-dense DirectedAdapter integration;
source IDs had to be available before the background target preparation joined;
cache identity/mutation/concurrency needed a contract; cold/warm benchmark arms
and retained controls were insufficiently explicit.

Root accepted the findings and added the integration contract to PLAN.md before
writing session integration. Scope is opt-in overlap mode, with deterministic
ordered reductions and a deliberately single-caller bounded cache. Concurrent
session operations fail rather than introducing shared-cache/single-flight state.
Five balanced timing arms are explicit. No default change or quality promotion
is authorized by design review. Final implementation and numerical/GPU evidence
remain required.
