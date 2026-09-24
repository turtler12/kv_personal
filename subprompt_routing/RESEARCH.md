# Research Appendix: Subprompt Routing

**Retrieval date:** 2026-09-23

**Scope:** Primary documentation and upstream source research for the planning artifact in this directory. This appendix does not prescribe an implementation.

## Evidence boundary

The requested `jcode` reference is best identified as [1jehuang/jcode](https://github.com/1jehuang/jcode), not other similarly named repositories. The sibling checkout at `/Users/medha/Desktop/yc/jcode` has that repository as its `origin` remote.

Its checked-out commit, `e994903a7d011905784710c9ce02bda3cf1a7c6a` (2026-09-08), is local-only from the available clone: local `origin/master` is older and no locally known remote branch contains that commit. The `jcode@e994…` citations below are therefore local-source evidence, not a claim that the commit is publicly available.

The public project is MIT licensed, as shown by its [GitHub repository](https://github.com/1jehuang/jcode). Its public README documents OpenAI-compatible endpoints, local vLLM use, and per-model context-window configuration; it does **not** document cross-model KV-cache mapping.

## Jcode: implemented substrate

The local checkout has an implemented task-DAG substrate, not just a design document:

- [`jcode-plan` HandoffArtifact](/Users/medha/Desktop/yc/jcode/crates/jcode-plan/src/dag/mod.rs:253)
  defines a typed completion payload containing findings, evidence, validation, edge cases, questions, confidence, and unexplored surface. It renders that payload for downstream nodes, so it is a useful semantic-handoff reference.

- [`complete_node` server handler](/Users/medha/Desktop/yc/jcode/crates/jcode-app-core/src/server/comm_graph.rs:404)
  deserializes the artifact, applies DAG completion, persists the graph, and increments the plan version. This demonstrates a server-owned handoff contract rather than an unstructured prompt relay.

- [Deep-mode selection and downgrade protection](/Users/medha/Desktop/yc/jcode/crates/jcode-app-core/src/server/comm_graph.rs:254)
  makes deep mode the default for a deep-effort session and rejects a downgrade that would remove its gates and artifact validation.

- [Assignment protocol model and effort overrides](/Users/medha/Desktop/yc/jcode/crates/jcode-protocol/src/wire.rs:639)
  provides a per-assignment worker `model` and `effort` field.

- [Headless worker model verification](/Users/medha/Desktop/yc/jcode/crates/jcode-app-core/src/server/headless.rs:113)
  switches the worker through its session route and rejects a mismatch between requested and resolved model. This is concrete model pinning, not a measured cost or quality router.

- [Global spawned-worker configuration](/Users/medha/Desktop/yc/jcode/crates/jcode-base/src/config/default_file.rs:383)
  supports inheritance or a fixed default worker model and a concurrency budget.

### What to borrow

Use a server-owned DAG with validated transitions, typed artifacts on edges, worker model identity verification, and bounded concurrency. A reader → doer → checker flow should be a graph with a conditional repair loop, rather than a single opaque prompt chain.

### What is not already implemented

The inspected code has no user-configurable mapping from a semantic role or task class (for example, `reader`, `doer`, `checker`) to a distinct model. It also has no cross-model KV mapper. Those are new product requirements.

## Jcode: proposal-only reference

[`SWARM_TASK_GRAPH.md`](/Users/medha/Desktop/yc/jcode/docs/SWARM_TASK_GRAPH.md:1) labels itself “Being implemented.” It proposes task DAGs, deep/light modes, artifact dataflow, gate nodes, and validated graph operations. Its sections on
[DAG scheduling](/Users/medha/Desktop/yc/jcode/docs/SWARM_TASK_GRAPH.md:25),
[deep/light behavior](/Users/medha/Desktop/yc/jcode/docs/SWARM_TASK_GRAPH.md:54),
and [validated graph operations](/Users/medha/Desktop/yc/jcode/docs/SWARM_TASK_GRAPH.md:360)
are design guidance. They should not be cited as proof that every described surface is shipped.

## Routing and graph references

### RouteLLM — routing policy and evaluation

[RouteLLM](https://github.com/lm-sys/RouteLLM) is Apache-2.0 licensed ([license](https://raw.githubusercontent.com/lm-sys/RouteLLM/main/LICENSE)). Its upstream README describes an OpenAI-compatible router server, router strategies, threshold calibration, and a benchmark evaluation framework. It recommends calibrating on traffic similar to the deployment workload because the routed-model fraction changes with the workload. See
[threshold calibration and evaluation](https://github.com/lm-sys/RouteLLM#threshold-calibration).

Borrow route-policy versioning, threshold calibration, and evaluation against a non-routed baseline. Do not adopt its two-model strong/weak premise as the product model: a three-role graph needs per-node policies, verification outcomes, and repair/fallback decisions.

The accompanying [2024 paper](https://arxiv.org/abs/2406.18665) is evidence for
preference-data routing research, not evidence that a particular model pair or
the proposed workload will save cost.

### LangGraph — explicit conditional execution

[LangGraph](https://github.com/langchain-ai/langgraph) is MIT licensed
([license](https://raw.githubusercontent.com/langchain-ai/langgraph/main/LICENSE)).
The official [SQL-agent tutorial](https://langchain-ai.github.io/langgraph/tutorials/sql-agent/)
shows explicit nodes and conditional routing to a checking step. It is a useful
reference for expressing checker gates and repair loops as state transitions.

Borrow the graph idea, state schema, and conditional edge discipline. This plan
does not require adopting the framework or its managed platform.

### vLLM — exact cache transport, not cross-model reuse

vLLM is Apache-2.0 licensed
([license](https://raw.githubusercontent.com/vllm-project/vllm/main/LICENSE)).
Its [disaggregated-prefill documentation](https://docs.vllm.ai/en/latest/features/disagg_prefill/)
describes transferring KV caches from a prefill instance to a decode instance
and marks the feature experimental. The same page explicitly says
disaggregated prefill does not improve throughput.

The [NIXL connector compatibility matrix](https://docs.vllm.ai/en/latest/features/nixl_connector_compatibility/),
dated 2026-09-15, requires compatible cache settings; mismatched cache dtypes
fail its compatibility handshake. Treat this as evidence for exact compatible
cache transport and fallback behavior, not proof that unrelated checkpoints can
exchange KV tensors.

## Cross-model KV transfer: experimental evidence

Heo et al., [*Cross-Model KV Cache Transfer in LLM Families*](https://arxiv.org/abs/2608.03893),
was posted 2026-08-04. It proposes per-head ridge mapping between selected
same-family source and target caches, with RoPE handling and a calibration set.
The paper reports that two of six evaluated transfer directions degrade sharply.

Accordingly, a mapped-cache route must be an opt-in, pair-specific experimental
mode. It needs a compatibility manifest (checkpoint pair, tokenizer, cache
layout, RoPE assumptions, mapper version), pair-level quality measurement, and
a target-native-prefill fallback. Do not describe mapped output as exact or
assume a universal map across families.

## Open-weight model and license evidence

Qwen3 is the most appropriate first research family because its official model
cards identify both [Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B) and
[Qwen3-32B](https://huggingface.co/Qwen/Qwen3-32B) as Apache-2.0, and the
[Qwen3 technical report](https://arxiv.org/abs/2505.09388) states that all
Qwen3 models are publicly accessible under Apache-2.0. It is also a family
examined in the cross-model KV-transfer paper.

IBM Granite is an independent permissively licensed candidate pool: the
official [Granite 3.3 2B card](https://huggingface.co/ibm-granite/granite-3.3-2b-instruct)
and [8B card](https://huggingface.co/ibm-granite/granite-3.3-8b-instruct)
state Apache-2.0. That makes it a reasonable configurable model family, not a
candidate for direct cache transfer from Qwen.

Keep code and weight licensing separate. For example,
[DeepSeek-V3](https://github.com/deepseek-ai/DeepSeek-V3) says repository code
is MIT while its model weights are under a separate Model License. A model
registry should record the exact weight-license URL and revision; an inference
server’s Apache/MIT license does not license model weights.

Mistral Small 3.1 was Apache-2.0, but its official
[model page](https://docs.mistral.ai/models/mistral-small-3-1-25-03) says it is
retired. Do not use it as a fresh default without checking the replacement’s
weights and serving compatibility.

## Reusable research conclusion

Build routing around observable, versioned decisions: task class and role →
selected model/profile → semantic artifact or exact-compatible cache handoff →
checker result → repair, fallback, or acceptance. Measure end-to-end latency,
quality/pass rate, fallback rate, route distribution, and router overhead on the
actual workload before claiming it is faster or cheaper.
