# Subprompt routing: implementation and research plan

**Status:** Initial plan retained for reference. User authorized implementation on 23 September 2026; see [README.md](README.md) for the implemented scope, [RESULTS.md](RESULTS.md) for measured outcomes, and [EXECUTION.md](EXECUTION.md) for the iteration ledger. The full roadmap below is broader than the implemented research prototype.

**Date:** 23 September 2026.

**Location:** `/Users/medha/Desktop/yc/kv_cache/subprompt_routing`.

**Objective:** Let the user assign open-weight models to reading, doing, and checking, then minimize time to a correct, checked result through routing, context reuse, and validated cross-model KV transfer. Cost reduction is a secondary measured objective.

## 1. Recommended direction

Build a small, cache-aware workflow runtime with three independently configurable roles:

- **Reader:** understands the request, selects source material, and produces a concise evidence packet.
- **Doer:** produces the answer or proposed artifact and invokes authorized tools.
- **Checker:** independently checks the result against the original request, source material, and executable validators.

Model selection and cache compatibility are separate capabilities. The user can select any supported open-weight model for a role. A particular handoff uses one of three explicit modes: **native replay**, **exact KV reuse**, or **experimental mapped KV**. Unsupported transfer falls back to prefilling the selected destination model; it does not silently switch models.

The essential correction to the initial premise is that **KV transfer is an optimization for moving model state, not a requirement for communicating context**. The transcript, source artifacts, and tool results remain the authoritative context. Different models can already communicate through these; reliable cross-model KV translation is the difficult research component. This distinction lets us build a useful router while testing the part that could make it substantially faster.

Do not promise that arbitrary model A, B, and C caches will interoperate. Existing serving connectors transport compatible caches; learned heterogeneous conversion requires a validated, directed model-pair adapter. The [vLLM compatibility contract](https://docs.vllm.ai/en/latest/features/nixl_connector_compatibility/) and [cross-model transfer paper](https://arxiv.org/abs/2608.03893) support this distinction.

**Initial recommendation:** a Python runtime and CLI, an OpenAI-compatible text backend, a Hugging Face research backend for cache experiments, and one pinned vLLM serving integration. Start with a Qwen3 family profile, exact reuse as the systems control, and one reader-to-doer mapped edge. Keep the checker native initially. Add a thin user interface after the routing and measurement contracts work.

**Definition of success:** a reproducible quality-preserving improvement in complete, checked task latency, against both the same workflow with native prefill and a strong single-model workflow. A first-token improvement alone is insufficient.

**First acceleration envelope:** long, preassembled document/file bundles whose shared prefix exists before the reader's role-specific work. General tool-driven reading remains supported, but material discovered during A's tool loop is a semantic/native-prefill handoff in v1. Making KV transfer pay for dynamically discovered context is a subsequent measured extension, not an assumed benefit.

## 2. Scope and assumptions for this draft

### Included

1. User-defined model assignments by task class and role, plus per-run overrides.
2. A default reader → doer → checker workflow with bounded repair.
3. Explicit context and artifact handoffs, tool permissions, cancellation, recovery, and traceability.
4. Same-model prefix reuse and same-checkpoint cache transport.
5. Pair-specific heterogeneous KV mapping, training/evaluation tooling, and promotion gates.
6. Reproducible latency, quality, memory, and cost evaluation.
7. A local CLI first, then a small model-assignment and run-inspection interface.

### Working assumptions, which you can revise

- First workloads: repository question answering, bounded code changes, document synthesis, and structured extraction. These exercise reading, acting, and checking without assuming one universal verifier.
- First deployment: one trusted user/project on a Linux CUDA machine; development and fake-backend tests can run on this Mac. Multi-user access is a later packaging step, but cache namespaces are included immediately.
- Model weights remain open and self-hosted. No proprietary model is a runtime dependency, including the task classifier, checker, or offline quality judge.
- “Open source” initially means open source runtime plus model weights with an acceptable license, preferably Apache-2.0. This does not assert that every training dataset is available. The catalog displays the actual weight license.
- The user prioritizes lower time to a checked result over marginal token savings. Exact GPU hardware, deployment budget, target concurrency, and the first workload distribution remain configurable inputs.
- A role is a responsibility, not a requirement to keep three distinct checkpoints resident. A and C can use the same checkpoint with independent role state.

### Deferred

Arbitrary cross-tokenizer cache translation, multimodal transfer, automatic training for every user-selected pair, nationwide/distributed GPU placement, model co-training, an unrestricted agent swarm, and a fork of jcode. These may follow evidence; they are not prerequisites for the first usable release.

## 3. What the existing evidence changes

These are evidence boundaries, not estimates of this product's performance.

- The repository's Qwen3 8B → 32B experiment reports a **2.089× held-out median TTFT improvement**, but the corresponding total-latency geometric speedup was **0.851×** with no exact native outputs in that arm. This is a promising prefill result and a failed end-to-end result. See [the experiment record](/Users/medha/Desktop/yc/kv_cache/COMPLETE_KV_CACHE_TRANSFER_EXPERIMENTS.md:157).
- The repository also records meaningful **Ultravox cross-model successes**. They justify pursuing behavioral training, but audio-domain results are not evidence that a text coding workflow will retain quality. See [the consolidated conclusions](/Users/medha/Desktop/yc/kv_cache/COMPLETE_KV_CACHE_TRANSFER_EXPERIMENTS.md:8) and [the conversational training result](/Users/medha/Desktop/yc/kv_cache/COMPLETE_KV_CACHE_TRANSFER_EXPERIMENTS.md:274).
- Exact same-target repeated-prefix transport has reported **2.83× serial TTFT reduction** and matching output hashes across 127 deterministic rows. This is a valuable integration control, not heterogeneous model translation or a cold-request saving. See [the exact transfer campaign](/Users/medha/Desktop/yc/kv_cache/DEEPSEEK_V4_FULL_KV_TRANSFER_CAMPAIGN.md:29).
- Newer Llama 8B → 70B benchmark artifacts exist, but inspection did not find a completed final promotion verdict. Treat them as candidate evidence, not a certified default pair. See [the current benchmark directory](/Users/medha/Desktop/yc/kv_cache/results/llama-8b-to-70b-kv-transfer/benchmarks) and [its acceptance implementation](/Users/medha/Desktop/yc/kv_cache/research/router/research/real_kv_transfer/llama_8b_to_70b_acceptance.py:178).
- The existing [mapped-cache acceptance protocol](/Users/medha/Desktop/yc/kv_cache/docs/mapped-cache-acceptance-protocol.md:5) already requires held-out behavior, native controls, latency accounting, and fallback. We should extend it to complete workflows rather than replace it with tensor-similarity scores.
- [jcode](https://github.com/1jehuang/jcode) supplies useful agent orchestration patterns. Its local code has typed handoffs and enforced worker model assignments, but this is not cross-model KV transfer. See the detailed [research notes](/Users/medha/Desktop/yc/kv_cache/subprompt_routing/RESEARCH.md).

**Implication:** build the product baseline and the transfer evaluator together. Do not repeat broad mapper sweeps without a concrete hypothesis, and do not make the usable routing product depend on universal cache translation succeeding.

## 4. User experience and configuration

### Model assignment

The user chooses a task class, then assigns a reader, doer, and checker. Every role shows the effective model identifier/revision, generation settings, available tool capabilities, and expected context limit. Every handoff shows **native replay**, **exact reuse**, **mapped transfer: experimental**, or **unavailable**.

Example initial profiles, subject to workload measurement:

- **Coding:** Qwen3-8B reader, Qwen3-32B doer, Qwen3-8B checker plus tests.
- **Extraction:** Qwen3-8B in all three roles with schema and source-span validation.
- **Document synthesis:** Qwen3-8B reader, Qwen3-32B doer, a user-selected checker; native replay whenever the pair is unsupported.

The Qwen3 [8B](https://huggingface.co/Qwen/Qwen3-8B) and [32B](https://huggingface.co/Qwen/Qwen3-32B) cards are representative Apache-2.0 candidates. These are practical starting points informed by existing repository code, not a claim that they are the best available models or that their caches transfer reliably. Additional families, such as [Granite 3.3](https://huggingface.co/ibm-granite/granite-3.3-8b-instruct), enter through the native-replay path first.

Checker qualification belongs to `(model revision, task class, prompt/profile, validators)`, not to a model name globally. The user may select an uncalibrated checker, but the result and trace then carry `reviewed_unvalidated`; they are excluded from verified-latency/quality claims. A qualified profile can produce `checked_by_profile` after its required checks pass. Neither label claims mathematical proof or eliminates the need for independent benchmark scoring.

**Precedence:** explicit run override → task-specific role assignment → project default role assignment → application default. A pinned model is never replaced by an optimizer without a configured fallback list. If the pinned model is unavailable and no approved fallback exists, the run reports that condition.

Task classes start with `code_change`, `repo_qa`, `document_synthesis`, and `structured_extraction`. The user can add named classes and profiles. Explicit task selection wins. Otherwise use deterministic request metadata/rules first; optionally use a small open-model classifier once its benefit is measured. Low-confidence classification uses the configured general profile. Classification output cannot change tool permissions.

### Proposed configuration shape

This is a design example, not an installed configuration. Immutable model revisions are resolved into a lockfile before execution.

```toml
schema_version = 1

[models.reader_small]
id = "Qwen/Qwen3-8B"
backend = "vllm"
revision = "resolve-and-lock"
thinking = false

[models.doer_large]
id = "Qwen/Qwen3-32B"
backend = "vllm"
revision = "resolve-and-lock"
thinking = false

[defaults]
reader = "reader_small"
doer = "doer_large"
checker = "reader_small"
workflow = "read_do_check"
allow_model_substitution = false

[tasks.code_change]
reader = "reader_small"
doer = "doer_large"
checker = "reader_small"
validators = ["patch_scope", "targeted_tests", "typecheck"]

[execution]
max_repair_rounds = 1
max_total_model_calls = 8
max_tool_calls = 12
deadline_seconds = 120
max_parallel_model_calls = 2

[verification]
protocol = "checklist_then_verdict"
uncalibrated_profile_result = "reviewed_unvalidated"

[cache]
mode = "exact_or_native"
allow_mapped = false
fallback = "native_prefill_same_model"
require_transfer = false
checker_context = "native"

[optimization]
objective = "verified_latency"
allow_role_elision = false
max_incremental_gpu_seconds = 240
```

An experimental profile explicitly enables mapped transfer and names an allowlisted mapper release. `require_transfer = true` means reject an unsupported edge during preflight; it does not coerce incompatible tensors into the destination. Normal profiles use same-model native fallback. Token caps, stop sequences, context budgets, and thinking/tool modes are part of the locked generation profile.

### Proposed surfaces

- `subprompt models list`: model capabilities, licenses, backend availability, context limits, and approximate memory requirements.
- `subprompt route explain --task code_change`: resolved role assignments, transfer eligibility, estimated cost/latency, and reasons for each choice.
- `subprompt run --profile coding ...`: progress through reading, doing, and checking; an explicit terminal verdict.
- `subprompt eval ...`: paired benchmark and report generation.
- A later UI presents the same configuration as role dropdowns and task profiles, with a run trace showing actual assignments and why a fallback happened. It uses the same validated configuration contract as the CLI.

A streaming draft is labeled provisional. The result becomes final only after required validators and the checker complete. “First token” and “checked result ready” are separate metrics.

## 5. Workflow and component boundaries

```mermaid
flowchart TD
    U[Request and user model policy] --> R[Resolve task and role assignments]
    R --> P[Immutable source context and route preflight]
    P --> A[Reader A]
    P --> C1[Checker C1 freezes checklist]
    A --> H[Evidence packet]
    H --> B[Doer B and authorized tools]
    B --> V[Deterministic validators]
    V --> C[Checker C2 evaluates artifact]
    C1 --> C
    C -->|pass| F[Checked result]
    C -->|repair within budget| B
    C -->|fail or budget exhausted| X[Explicit incomplete or failed result]
    P -.-> K[Cache broker and compatibility registry]
    K -.-> A
    K -.-> B
    K -.-> C
```

### Control plane

1. **Model registry:** model/revision/license, tokenizer/template fingerprints, supported tool and schema modes, runtime endpoint, memory estimate, and health.
2. **Policy resolver:** task and role assignment, allowed candidate sets, workflow template, budgets, and permissions.
3. **Workflow executor:** typed dependency graph, context materialization, bounded repair, cancellation, artifacts, and terminal state. Initially execute fixed templates; do not ask another LLM to invent a DAG for each simple request.
4. **Scheduler:** backend queues, model residency, cache availability, GPU-memory reservations, and concurrency limits.
5. **Cache broker:** eligibility, exact references, mapper selection, lifetime, transport, and fallback.
6. **Verifier:** deterministic checks plus independent checker-model evaluation.
7. **Trace/evaluator:** reproducible measurements and release gates.

### Data plane

Separate adapters implement text generation, local experimental cache operations, and serving-engine cache operations. An OpenAI-compatible generation endpoint alone does **not** expose portable KV export/import. Use an authenticated internal worker/connector interface for KV, with opaque cache handles; never put multi-gigabyte tensors into chat JSON.

Proposed backend capability interface:

```text
capabilities() -> generation, tools, schemas, exact_prefix, export, import, mapping
prefill(prefix_tokens, contract) -> cache_handle
generate(cache_handle?, suffix_tokens, settings) -> output, usage, updated_handle
export_cache(handle, prefix_length) -> transfer_descriptor
import_cache(descriptor, expected_contract) -> target_handle
cancel(run_id), release(handle), health()
```

These are internal design contracts, not claims that vLLM already has these public methods. Research adapters can implement them using local tensors; a production adapter needs a supported connector or a small pinned engine extension and integration tests.

### Serving feasibility spike, before adapter training

Prove the complete import path in Phase 2 using **destination-native tensors as the identity control**. The intended heterogeneous path is A's export → mapper worker → tensors laid out for B → B-owned cache-block allocation/import → B suffix execution. A normal NIXL handshake between different A/B architectures is not this path. Do not disable its compatibility checks to force a transfer.

The B worker must validate every layer/shard, positions, processed-token count, and completion acknowledgment before scheduling decode. The spike must prove an externally supplied B-format prefix can resume with a suffix and that cancellation releases its blocks. If the pinned vLLM connector cannot express this safely, retain a small explicit extension or use the Hugging Face worker for research only; record production integration as blocked rather than treating a reference-worker result as a serving result. Freeze that engineering choice before spending the main training budget. [LMCache's compatibility guidance](https://docs.lmcache.ai/getting_started/compatibility.html) likewise recommends validating the exact runtime tuple and cold/warm/cross-process correctness.

The thin application API mirrors the CLI: model/profile listing, route explanation, run creation, event streaming, artifact retrieval, and cancellation. Version its JSON contracts. Route explanation is read-only; creating a run resolves and locks the effective configuration. An OpenAI-compatible facade can follow once provisional-versus-checked streaming behavior is defined for its clients.

## 6. What actually crosses a handoff

Every semantic handoff contains both **explicit evidence** and an optional **cache reference**. The cache never replaces durable task records.

### Reader → doer: `ReadResult`

- Original task ID, immutable source snapshot ID, requirements, and acceptance conditions.
- Relevant file/document references with content hashes and source spans.
- Concise findings, unresolved questions, and known limitations.
- Suggested actions clearly labeled as model suggestions.
- Optional source-native cache reference for the shared prefix.

### Doer → checker: `WorkResult`

- Proposed answer or artifact/diff and exact base/artifact hashes.
- Tool calls, recorded results, and test logs with exit codes.
- Requirements-to-artifact mapping and remaining uncertainty.
- Original source references, not only the doer's summary of them.
- Optional cache reference, whose eligibility is evaluated independently.

### Checker → executor: `CheckResult`

- `pass`, `repair`, or `fail`; never “pass because the doer said it passed.”
- Findings tied to source/artifact locations and validator results.
- Concrete repair instructions and required rechecks.
- Result/artifact hash to prevent applying a verdict to a later edit.

The packet schema bounds narrative fields and keeps large artifacts out of band. Start with a 512-token reader narrative budget, a 256-token checklist budget, and a 512-token verdict narrative budget, configurable by profile; output limits do not truncate source artifacts.

**Checker protocol:** C1 receives only the original task and source snapshot, produces a checklist, and freezes/hashes it before B's artifact or rationale is exposed. It can run alongside reading/doing subject to GPU contention. C2 receives that checklist, original sources, actual artifact, and independently recorded validator results. Omit B's self-justification and claims of success from C2's primary verdict prompt; expose them only after a verdict if useful for repair diagnosis. C2 can continue C1's native state when the serialization matches. These are two counted model calls; the default route therefore uses four calls before tool continuations or repair, and the eight-call budget may terminate an elaborate task explicitly. Repairs retain the checklist unless the user changes the requirements, in which case it is regenerated.

Independence here means native checker state not descended from B's mapped cache, criteria fixed without B's answer, and source/artifact evidence separation. It does not mean statistical independence merely because model names differ. Both C1 and C2 settings are included in checker qualification and latency/cost accounting.

Tool authority belongs to the executor: the reader is read-only; the doer writes into an isolated workspace; the checker reads artifacts and runs approved validators. Imported KV conveys no tool permissions. Proposed external side effects remain staged until the caller's authorization policy permits them. A crash retry must not execute an already-completed side effect twice.

Within a doer tool loop, append the exact assistant tool call and recorded tool response to that role's durable transcript, then continue its own cache with those tokenized suffixes. A recovery rebuilds that transcript on the same selected model and reuses recorded tool results. Persist tool intent, execution ID, and outcome separately from generation attempts. If a non-idempotent action has an unknown outcome after a crash, stop for reconciliation instead of retrying it. Repair starts from a new artifact version, invalidates the prior checker verdict, and resumes only the context whose prefix still matches.

## 7. Canonical context and correct prefix reuse

### Materialize the transferable context before reading

A `context_materialization` step resolves supplied documents, explicit file paths, or deterministic repository retrieval into a bounded source bundle with content hashes and provenance. Freeze this snapshot before creating `P`; include retrieval/materialization time in every arm. A then analyzes that bundle and selects evidence. This step has a real contract and timing span; the diagram's immutable-source-context node is not free or assumed to contain files the system has not read.

If A discovers additional files through tool calls, preserve those results in A's event log and evidence packet. B and C tokenize and process the additional material themselves as explicit suffix context in v1. B's computed suffix still inherits any approximation in its mapped prefix; it is not an oracle-native state. The transferable `P` still contains only the frozen initial bundle; report transferred coverage and dynamically appended tokens so a small cache hit is not advertised as transferring everything A read. C1 can include checks to verify later evidence; C2 receives new sources without B's self-justification.

For a later dynamic-context experiment, rebuild a role-neutral canonical bundle after discovery and either re-prefill A before mapping or prefill B directly. Charge the extra A pass and measure the crossover. An alternative longer-transcript mapper can preserve A's complete role/tool history as target input, but requires a separately specified prompt/alignment contract and native-target control for that exact history. Neither extension is silently covered by a mapper trained only on static `P`.

### Why different role prompts matter

In a causal transformer, a token's state depends on earlier tokens. Identical document text after different system prompts is not an identical cache prefix. Chat templates, tool definitions, role markers, position IDs, and thinking tokens also affect the prefix. Therefore sharing “the document cache” by document hash alone is incorrect.

Use a canonical, append-stable layout wherever the model template permits:

```text
P = shared trusted system policy + original task + immutable source context
reader_input   = P + reader instructions
doer_input     = P + reader evidence/new sources + doer instructions
checker_C1     = P + checklist instructions
checker_C2     = checker_C1 + frozen checklist + new sources/artifact/validator evidence + verdict instructions
```

The common system policy defines how role instructions work and treats retrieved material as data. Tool catalogs are either identical in the shared prefix with runtime permission enforcement, or they create distinct prefix identities. If a model requires a different system/template arrangement, use its correct native prompt and a shorter common prefix or no reusable prefix.

Serialize each full input, tokenize it, and verify the actual shared token-ID prefix. Do not assume separately tokenized strings concatenate cleanly at a boundary. Hash the token IDs and their positions. Preserve native chat-template correctness over a larger cache hit.

**Hard cross-model v1 gate:** independently render/tokenize A's and B's canonical prefix and require byte-identical rendered `P`, matching tokenizer vocabulary/merge/special-token semantics, `alignment = identical_token_ids`, equal sequence length, and an explicit one-to-one position map. Store both render/template fingerprints and token/position hashes in the pair manifest. The same decoded text, tokenizer family, or vocabulary size alone is insufficient. If this gate fails, native replay handles the route; cross-tokenizer alignment is deferred. This is additional to testing append stability within each model's own role inputs.

### Initial transfer topology

1. A prefills `P` and retains a **source-native snapshot before reader-specific continuation**.
2. A emits its evidence packet. B consumes the packet as explicit suffix tokens.
3. If enabled and certified, transform A's native `P` snapshot directly into B's representation. Otherwise B natively prefills `P` or reuses its own exact prefix.
4. C starts with its own native `P`. When C uses A's exact checkpoint/configuration, it can reuse A's native snapshot. Otherwise C natively prefills `P` initially.
5. C consumes the actual B artifact and validator evidence as new suffix tokens.

This deliberately avoids an A → approximate B → approximate C chain in the first release. A mapped B cache includes translation error, and an adapter trained on native B caches has not necessarily learned to accept it. Later certify A-native → C or native B → C as separate directed edges. Chained mapping needs its own training distribution and full-chain acceptance suite.

This still provides useful A → B → C work routing: the semantic work flows between roles, while the large shared context can flow directly from a native source. If the research target is **latent communication of A's generated reasoning**, that is a separate experimental arm requiring a trained fuser and full role-sequence evaluation. We do not equate reusing `P` with transferring unspoken reasoning.

### Multi-turn and tool updates

- Keep an append-only event log and versioned source snapshots. File changes invalidate the affected snapshot; edits to an earlier prefix invalidate subsequent cached state.
- Reuse only the verified common token prefix after a prompt change. Compaction, reordered documents, updated tool schemas, or modified instructions create new identities.
- Generated tokens must actually have been fed through the model before being represented in an exported cache. Record processed-token count and any pending final sampled token; test EOS and the last-token boundary.
- A future handoff can export a longer canonical transcript prefix, but both the source computation and target suffix must match that exact transcript version. Per-role private context is never silently merged into it.
- Handle context overflow before execution: retrieve/select source spans, preserve required evidence, and report any omitted scope. Native replay is not a solution to exceeding a model's context limit.

## 8. Cache modes, compatibility, and lifecycle

### Mode 1: native replay

Render the destination's full prompt from durable context and prefill it normally. This supports heterogeneous models and tokenizers and is the correctness baseline. A compact-evidence-only route is a separate information-reduction policy, not equivalent to full native replay; benchmark it separately.

### Mode 2: exact KV reuse/transport

Use a resident prefix first, then compatible same-checkpoint transport if it is cheaper than recomputation. “Exact” means the same model-state computation and validated cache representation; it does not promise bit-identical generation across arbitrary hardware, kernels, or sampling implementations.

The cache contract records:

- Checkpoint and weight revision/hash; all active adapters/LoRA and weight quantization configuration.
- Tokenizer and chat-template fingerprints; prefix token-ID hash and length; prompt/system/tool-schema version.
- Architecture, layers, KV heads, head dimensions, attention type, sliding-window behavior, RoPE configuration, absolute/cache positions, and masks.
- KV dtype, quantization scales, layout, block size, shard topology, engine/kernel/connector versions, and supported transport conversion.
- Tenant/project/authorization namespace, source snapshot hash, lineage (`native` or `mapped`), and artifact checksums.

Require matching semantics and either identical physical format or a tested lossless layout conversion. Different tensor-parallel degrees or block sizes are allowed only when the pinned connector explicitly supports them. A handshake cannot prove checkpoint identity by geometry alone; the broker must enforce weight identity. See [vLLM's documented compatibility rules](https://docs.vllm.ai/en/latest/features/nixl_connector_compatibility/).

### Mode 3: mapped KV, opt-in and approximate

A directed registry entry binds `(source contract, target contract, mapper revision)` to a calibration manifest, training-code revision, supported contexts/tasks, quality evidence, measured costs, and release state. States are `experimental`, `validated_for_slice`, `disabled`. Shape compatibility makes an experiment possible; it is not sufficient for promotion.

Prefer an existing exact destination cache over translation. Reject unsupported tokenization, positions, context lengths, adapters, or domains before moving tensors. Quantized weights, a changed checkpoint, and a changed prompt template all require revalidation. Do not activate downloaded mapper weights based only on a matching filename.

**Prevent cache contamination:** native B state and mapped B state for the same token prefix must have different execution-state identities. Include origin contract, mapper hash, generation of the source snapshot, and the complete mapping lineage in the mapped namespace. A mapped cache is never inserted as a native automatic-prefix-cache entry. The first experimental serving worker disables automatic prefix caching for mapped execution unless the engine demonstrably honors this extra identity; the broker still manages explicit qualified handles. A fallback that promises native computation must discard mapped descendants and recompute the affected prefix, not reuse a suffix that attended to mapped state. Promotion includes a collision test that alternates native and mapped requests with identical token IDs.

### Lifetime and fault handling

Use opaque handles with leases, TTL, reference counts, cancellation, and explicit ownership. Proposed state machine:

```text
created → validated → reserved → exporting → transporting → mapping?
        → imported → acknowledged → released
any active state → failed/cancelled → cleanup → native fallback or terminal error
```

Native replay has its own budget reservation. Reserve destination memory before transfer, cap cache/mapper memory separately, and release abandoned imports. A checksum or compatibility failure must produce a typed fallback reason. Do not endlessly retry OOM, corrupt data, or a missing adapter. Use one transfer attempt, then configured fallback within the run's remaining budget.

Cache storage initially stays process/GPU-local or within a trusted node. Cross-node transport comes later with authenticated channels and namespace enforcement. Treat KV as sensitive derived input, forbid cross-project sharing by default, avoid raw prompt/KV telemetry, and load tensor-only formats rather than executable pickle objects.

## 9. Cross-model research program

### Initial pair and search budget

Use **Qwen3-8B → Qwen3-32B** as the first text candidate because this repository already has that path and known failure evidence. Pin exact variants, templates, tokenizers, and BF16 settings. Inspect configurations before certifying the matched-head assumptions. Qwen3-14B → 32B is a secondary reproduction candidate if the first diagnosis justifies the larger reader; it is not an automatic expansion.

Do not start with N² adapters. A catalog of N models has up to N(N−1) directed cross-model edges. First support one reader source, one actor target, and a native checker. Train only for frequently used, beneficial edges. Same-family membership is a shortlist heuristic, never an eligibility verdict.

### Experimental sequence

1. **Runtime control:** native destination versus same-checkpoint extraction/reinjection on the canonical role prompts. Verify prefix length, masks, positions, suffix continuation, and last-token handling.
2. **Reproduce a known baseline:** native prefill, direct/nearest-layer transfer where shapes safely allow it, and the existing packed linear mapper. Never pass raw mismatched tensors merely to fill a control arm; use an explicitly defined geometry-compatible baseline or mark the arm inapplicable.
3. **Test the actual product distribution:** train/map only the source-native frozen `P` snapshots for mapped-v1. Evaluate B's continuation with reader evidence, newly discovered sources, code/tool results, and multi-turn suffixes, and evaluate the complete workflow with native C1/C2. Those suffixes exercise the mapped prefix; they are not fresh mapper inputs. Text-completion perplexity alone is inadequate.
4. **Behavioral repair:** at most two bounded candidates after baseline diagnosis: a low-rank/context-conditioned residual and a behavior-trained projector/fuser. Train against destination-native next-token distributions and multi-token continuations; evaluate free-running task behavior. Tensor reconstruction is auxiliary.
5. **Integration:** only a candidate that passes held-out quality proceeds to GPU-resident mapping and serving import. If faster kernels are needed to pass the systems gate, preserve the same accepted model/artifact and rerun final tests.

The [cross-model ridge paper](https://arxiv.org/abs/2608.03893) motivates layer selection and positional normalization; it also reports failing directions, so its results do not certify our pair. [C2C](https://github.com/thu-nics/C2C) provides a separate trained projection/fusion reference. Its fused receiver is a modified inference path, which may still require destination computation; do not cost it as if it automatically eliminates all target prefill. [KVLink](https://github.com/UCSB-NLP-Chang/KVLink) concerns reusable document caches and attention repair, not a ready-made arbitrary-model translator.

### Training and evidence contracts

- Freeze source and target weights initially; save adapter weights separately with licenses and hashes.
- Collect matched source-native and target-native states for the eligible `P` prefixes with the hard token/position-alignment gate. Keep prefix-training examples and downstream continuation-evaluation transcripts distinct. Split by repository/document/task before generating prompt variants, preventing near-duplicate leakage.
- Separate train, development, calibration, and sealed confirmation sets. Do not tune on the final test after a failure.
- Maintain position-aware K handling, V mapping, target-layer routing, dtype and head-geometry metadata. Reject positions beyond the validated interval.
- Track attention/logit diagnostics, first-token agreement, teacher-forced KL over 32 steps, and free-running rollout divergence. None substitutes for downstream task correctness.
- Train on native source caches unless explicitly certifying mapped-input chains. Keep any target-native oracle splice or repair as a separately costed research control.
- B's tool-loop descendants remain marked as mapped lineage even when the new suffix tokens were computed by B. A mapper trained on A-native `P` cannot consume them. Longer canonical transcript edges require new source computation, a new declared input distribution, and separate certification.
- Limit the initial research round to the baseline plus two candidates, three training seeds for the selected candidate, and a fixed GPU-hour cap configured before launch. Stop expanding architectures when the sealed quality or latency gate fails.

**Research stop condition:** if no candidate meets the agreed quality and full-workflow speed gate within that bounded round, mapped transfer remains experimental. Deliver the configurable router with exact reuse and native replay, and report that the heterogeneous acceleration goal remains unproven. Do not describe the fallback product as completion of the cross-model performance objective.

## 10. Routing for latency and cost

The optimization unit is a complete route, including queueing, context handoffs, checker work, and possible repair. Selecting the individually fastest model for every node can create expensive cache conversions and lose overall.

### Initial policy

Use transparent measured rules, not a learned router at launch:

1. Resolve the user's pinned assignments and allowed alternatives.
2. Filter by tool/schema support, context capacity, residency/memory, permissions, and certified cache modes.
3. Prefer an exact resident cache; otherwise compare native replay with eligible transfer.
4. Select a mode only when measured whole-route latency and quality constraints allow it. If the user permits alternative models, score the small allowed set of complete routes.
5. Enforce total deadline, GPU-time budget, model-call budget, repair budget, and tool budget.
6. Record the selected route, rejected alternatives, and actual model identity returned by each backend.

Use profiled context/output-length buckets and current queue/residency observations. Once traces exist, add calibrated predictive routing as a separate change, borrowing evaluation discipline from [RouteLLM](https://github.com/lm-sys/RouteLLM). Its strong/weak router does not directly solve a three-role dependency graph.

### Latency model

For a handoff where the source-native prefix already exists:

```text
native_edge = destination_queue + destination_prefill(P)
transfer_edge = export + transport + map + import + destination_queue
edge_saving = native_edge - transfer_edge
```

Suffix prefill and decode still occur in both paths. If source prefill was performed solely to enable transfer, include it in `transfer_edge`. For the whole workflow include source reading and evidence generation in all relevant arms; never declare them “free” merely because the local handoff timer starts afterward.

```text
T_checked = makespan(all scheduled stages, transfers, queues and validators)
          + repair/retry delays on the realized critical path

E[T_candidate] = T_attempt + p_fallback * additional_native_recovery_time
```

Measured fallback attempts and full end-to-end samples determine the tail. Do not add component p95s or subtract unrelated p95s to claim a p95 improvement. Estimate from paired complete-run distributions.

Amdahl's law is a useful early rejection test: if removable repeated prefill is only 20% of total latency, even eliminating it entirely caps speedup at 1.25× before new overhead. Prioritize long repeated contexts and short-to-medium outputs where prefill is a meaningful fraction.

### Parallel work that is actually safe

- Overlap destination model warmup or a certified prefix transfer with reader suffix generation when memory/bandwidth allow it.
- Run checker C1 and native prefix preparation while the doer runs where resources permit; C2 cannot judge an artifact before that artifact exists. Include both calls and any contention in the timing.
- Run independent deterministic validators in parallel with model checking after the artifact is frozen.
- Reuse a same-model native prefix across role branches with immutable references/copy-on-write.

Measure contention: on a single GPU, simultaneous prefills may worsen decode and p95 latency. Scheduling chooses serialization when profiling supports it. Optional role elision or direct-answer routes require an explicit user-enabled preset and separate quality evaluation; the default retains reader, doer, and checker.

### Memory and economics

For a standard dense-attention cache, an illustrative uncompressed footprint is:

```text
KV_bytes = batch * tokens * 2 * layers * kv_heads * head_dim * bytes_per_element
```

For the repository's Qwen3-32B shape (64 layers, 8 KV heads, head dimension 128, BF16), this is **2 GiB at 8,192 tokens** or **8 GiB at 32,768 tokens**, excluding allocator/workspace overhead. Sending 2 GiB over ideal 100 Gbit/s takes about **172 ms** before protocol and copy overhead. These are arithmetic illustrations, not hardware benchmarks. The existing [economics module](/Users/medha/Desktop/yc/kv_cache/research/router/research/kv_transfer_economics.py:26) provides a starting point, but its [sunk-source and excluded-decode assumptions](/Users/medha/Desktop/yc/kv_cache/research/router/research/kv_transfer_economics.py:114) must not become product claims.

Budget source and destination caches, mapper parameters, transient mapping buffers, model weights, and concurrent sequences simultaneously. Reference copies are cheap; cloning or materializing translated caches may not be. Admission control uses measured peak memory with a configurable reserve, initially 15%.

For the initial BF16 8B/32B experiment, use a provisional two-GPU, same-node configuration with roughly 80 GB per GPU, subject to measured reservations. Parameter-only arithmetic is about 16 GB and 64 GB respectively, before caches and runtime buffers; a single 80 GB card is not a credible assumption for keeping both fully resident. This is a capacity planning example, not an instruction to rent hardware. If the available machine cannot meet the measured budget, use smaller models for plumbing tests and keep the proposed 8B→32B performance claim untested; quantization creates a new contract and needs new evidence. Three distinct resident checkpoints require a separate capacity calculation.

Cost reporting separates:

- Active GPU-seconds and network/storage usage per run.
- Allocated GPU wall-clock cost, including idle resident models and warmup.
- One-time adapter training/evaluation and amortized maintenance costs.
- **Cost per accepted result:** total workload cost, including failures/repairs, divided by accepted results.

Marginal compute savings on a fixed rented GPU do not automatically reduce the invoice. A monetary claim needs the actual deployment rate and utilization. No current cloud prices or unmeasured dollar savings are assumed in this plan.

## 11. Verification and release gates

All thresholds below are proposed product gates to freeze before confirmation, not achieved results. Native replay on the same selected models is the primary control for transfer quality. A strong single-model agent under the same tool/checking requirements is the product-value control.

### Required comparison arms

1. **Single checkpoint:** the strongest selected checkpoint performs combined reading/doing plus clean C1/C2 review sessions on that same checkpoint. It gets the same sources, tools, deterministic validators, and native prefix-cache optimizations. Its minimum topology is three calls: checklist, combined read/do, verdict; tool continuations remain allowed.
2. **Three roles, native replay:** same models, topology, prompts, tools, output budgets, and decoding settings as the candidate.
3. **Three roles, compact evidence:** destination receives selected evidence/summary; quality-loss and token-saving baseline.
4. **Three roles, exact cache reuse:** same-checkpoint compatible edges only.
5. **Three roles, mapped KV:** one certified candidate edge, with realized fallbacks included.
6. **Ablations:** routing alone, cache reuse alone, overlap on/off, native versus mapped checker, and bounded repair on/off as appropriate. Report new comparisons as exploratory until frozen.

Freeze per-stage and aggregate generation-token caps, model-call/tool-call limits, repair count, deadline, thinking settings, and review prompts for every arm. Keep aggregate budgets equal for the main product comparison; the single-checkpoint control may spend the omitted reader's token allowance in its combined read/do stage. Also run the identical four-call reader/doer/C1/C2 graph entirely on that checkpoint as a topology-matched diagnostic. Select the primary single-checkpoint control topology on development data before confirmation and publish both controls, preventing post-hoc selection of a weak or artificially overburdened baseline.

At mapper level also run no-context, wrong/shuffled cache, native reinjection, and safe direct-transfer controls from the [existing acceptance protocol](/Users/medha/Desktop/yc/kv_cache/docs/mapped-cache-acceptance-protocol.md:14). A destructive control only proves context use on items that require that context; a trivial self-contained prompt is not a valid negative-control test.

### Datasets and workload shape

- Start with the existing [40-case functional suite](/Users/medha/Desktop/yc/kv_cache/benchmarks/kv_transfer_functional_v1/README.md) and [RULER suite](/Users/medha/Desktop/yc/kv_cache/benchmarks/kv_transfer_ruler_recall_v1/README.md). These are integration/recall gates, not proof of workflow quality.
- Add a development suite of at least 120 route tasks across the four initial classes, with golden sources, executable checks, and known deliberately flawed artifacts for checker calibration.
- Run a sealed confirmation suite of at least 1,000 independent tasks and at least 100 per critical declared slice. Estimate paired sample size from development discordance before freezing the test; increase it if required to resolve the non-inferiority margin. An underpowered or wide interval is inconclusive, not a pass.
- Measure context buckets near 2K, 8K, 16K, and 32K within each model's validated limit; output caps around 128, 512, and 2,048 where appropriate. Record truncation and thinking tokens rather than treating short cutoffs as speed wins.
- Cover cold model/cache, warm model/cold cache, warm reusable prefix, concurrency 1/4/8 when hardware allows, tool-heavy tasks, repairs, changed files, and multi-turn reuse. Freeze the target workload mix before aggregation.
- Randomize arm order; warm up separately; synchronize GPU timing; retain all failures and timeouts. Repeat timings at least three times per selected item, with confidence intervals clustered by independent task/repository rather than treating repetitions as independent examples.

Avoid survivorship bias in latency: report successful-result latency, success probability by deadline, and all-run terminal latency separately. For the primary promotion aggregate, assign tasks that do not reach an independently accepted result within the shared deadline that deadline as a fixed failure penalty, and report how many are penalized. Use the same preregistered policy for every arm and also compare latency on the paired subset both arms solve. A fast rejection, truncated answer, or unchecked draft never counts as a fast correct result.

Use deterministic evidence for extraction and coding whenever possible. Human-adjudicated samples and a frozen open-weight rubric judge can supplement synthesis evaluation; judge agreement is not ground truth. Do not use the same checker as the sole evaluator of its own release.

**Scoring manifest:** define an independent artifact scorer for each task, mapping to `[0, 1]`, before running comparisons: executable acceptance tests for coding, exact/schema/source-span checks for extraction, gold evidence/answer criteria for repository QA, and a frozen adjudicated rubric for synthesis. Record category-specific scores as well as the workload-weighted mean. Freeze category weights, critical slices, scorer/judge revisions, failure scoring (unsolved tasks score zero), the paired task/repository bootstrap procedure, and the simultaneous interval family. A percentage-point margin applies to that normalized score; it is not a raw mixture of unrelated benchmark units or C's pass rate.

### Proposed acceptance criteria

**AC1 — User control.** All precedence and per-task/per-run assignments are covered by contract tests. The trace records the actual resolved model revision. No unconfigured model substitution, checker removal, or budget increase occurs.

**AC2 — Baseline workflow.** Every benchmark task reaches a typed terminal state with artifact/evidence references. A pass requires all mandatory deterministic validators and the checker verdict on the exact output hash. Repair is bounded; no infinite loop.

**AC3 — Cache correctness.** On a pinned deterministic runtime, exact reinjection matches native token outputs on all fixed fixtures; measured logit tolerance is documented for any accepted alternate backend. All tested checkpoint, prompt, position, namespace, adapter, and checksum mismatches reject exact reuse. Alternating native/mapped requests with identical tokens cannot collide, and native fallback cannot retain mapped descendants. Numeric tolerance does not automatically justify marking a different checkpoint exact.

**AC4 — Transfer fidelity and product quality.** Each mapped edge passes the existing diagnostic gates or a preregistered justified stricter replacement, then achieves a lower bound of the paired 95% confidence interval for independently scored task-quality change of at least **−2 percentage points overall** versus the same workflow with native prefill. Every critical slice must meet **−5 points** with simultaneous/multiplicity-aware intervals. Separately, require these same paired overall/slice non-inferiority gates versus arm 1's single-model control before claiming a faster/better product than that control. Use the frozen normalized scoring manifest and include all failures. Passing a 40-case smoke gate is insufficient. Never describe approximate mapping as native equivalence.

**AC5 — Checked-result latency.** On the frozen intended deployment mix, mapped/reuse candidate p50 and p95 time to checked result must each be at least **20% lower** than three-role native replay; paired bootstrap intervals must exclude no improvement. Separately require at least **10% lower p95** than the single-model control, with the same quality margin, before claiming the router improves the user experience over that control. If only a prespecified workload slice wins, expose and label that slice only.

**AC6 — Cost.** Latency-first promotion permits at most **5% greater cost per accepted result** than its comparison baseline, using declared accounting. Claim “cheaper” only when this cost is at least **10% lower** with uncertainty reported. A user-specified hard monetary/GPU budget still overrides the default tradeoff.

**AC7 — Checker quality.** Qualify each `(checker revision, task class, C1/C2 prompt/profile, validator set)` on a preregistered artifact suite. The upper 95% confidence bound on accepting a materially bad artifact is at most **5%**; the lower bound on accepting a valid artifact is at least **90%**, preventing a reject-everything checker from qualifying. Record issue-detection recall separately. All unauthorized-side-effect fixtures are blocked by executor policy. An unqualified override produces `reviewed_unvalidated` and is excluded from verified-result claims. These finite-suite criteria do not establish universal safety.

**AC8 — Recovery and isolation.** Fault tests cover transfer timeout, partial import, expired handles, corrupt tensors, OOM, engine restart, mapper revocation, cancellation, and cross-project handles. Each yields cleanup plus permitted native fallback or explicit failure. No double tool execution; no successful cross-namespace read in the suite.

**AC9 — Control overhead.** Warm rule-based route resolution and bookkeeping have p95 below **10 ms** in a local no-network benchmark; measure network/tool/GPU time separately. This target is not a complete-request latency target.

**AC10 — Reproduction.** Every report contains model/runtime/artifact hashes, hardware, workload version, decoding settings, paired rows, timing boundaries, quality intervals, cache bytes, memory peaks, fallbacks, costs, and exact rerun commands. A missing or invalid arm makes a gate inconclusive/fail, not silently successful.

### Online guardrails

There is no cheap oracle that can detect every bad mapped cache. Online checks cover contracts, finite values, supported slices, output schemas, validators, and observed failure patterns; semantic confidence alone is insufficient. Keep an independently native checker initially. During canary, sample full native replay as separately accounted shadow work and disable a mapper on critical violations or sustained quality drift. Roll back by registry flag to the same selected models with native prefill.

## 12. Proposed folder and implementation boundaries

Everything new lives under this folder. The structure below is proposed; only the Markdown planning artifacts exist now.

```text
subprompt_routing/
  PLAN.md
  RESEARCH.md
  pyproject.toml
  configs/                  # profiles, model lock, budgets, mapper allowlist
  src/subprompt_routing/
    contracts.py            # role packets, states, verdicts, trace schema
    registry.py             # models, capabilities, immutable model lock
    policy.py               # precedence, task classes, candidate filtering
    context.py              # materialization, snapshots, alignment, prefix identity
    executor.py             # fixed DAGs, budgets, repair, cancellation
    scheduler.py            # residency, queues, memory reservations
    tools.py                # permissions, sandbox, idempotency, artifacts
    verification.py         # deterministic checks and checker contract
    backends/               # fake, text endpoint, research worker, vLLM
    cache/                  # contracts, broker, handles, transport, registry
    research_adapter.py     # narrow reuse of existing research interfaces
    telemetry.py            # trace events and cost accounting
    cli.py
  experiments/              # pair manifests and bounded training/eval recipes
  benchmarks/               # tasks, paired runner, gates, workload manifest
  tests/                    # unit, contract, integration, fault, end-to-end
  serving/                  # separate pinned serving environment and recipes
  ui/                       # later thin assignment/trace interface
  results/                  # manifests and reports; large tensors excluded
```

Use a lean Python control plane, TOML configuration, JSON event/artifact contracts, and standard-library persistence initially. Follow existing NumPy/PyTorch/pytest/ruff/pyright conventions through a narrow research adapter. Do not import experiment CLIs into the request path or force the control plane to load torch. Keep training, reference inference, and serving environments separate to avoid overwriting the repository's pinned research stack.

Existing code to reuse or adapt, after compatibility tests:

- [Cache representation validation](/Users/medha/Desktop/yc/kv_cache/research/router/research/real_kv_transfer/cache_adapter.py:108) and [tensor serialization](/Users/medha/Desktop/yc/kv_cache/research/router/research/real_kv_transfer/cache_adapter.py:132).
- [Capture and positional handling](/Users/medha/Desktop/yc/kv_cache/research/router/research/real_kv_transfer/cache_capture.py:62).
- [Versioned transfer artifacts](/Users/medha/Desktop/yc/kv_cache/research/router/research/real_kv_transfer/mapper.py:92), [packed runtime](/Users/medha/Desktop/yc/kv_cache/research/router/research/real_kv_transfer/mapper.py:178), and [packed mapping](/Users/medha/Desktop/yc/kv_cache/research/router/research/real_kv_transfer/mapper.py:337).
- [Atomic artifact writes](/Users/medha/Desktop/yc/kv_cache/research/router/research/real_kv_transfer/artifacts.py:69) and [checksum verification](/Users/medha/Desktop/yc/kv_cache/research/router/research/real_kv_transfer/artifacts.py:144).
- [RULER acceptance](/Users/medha/Desktop/yc/kv_cache/research/router/research/real_kv_transfer/ruler_recall_acceptance.py:189) and [behavioral proposer loss](/Users/medha/Desktop/yc/kv_cache/research/router/research/real_kv_transfer/target_kv_proposer.py:166).

The workspace currently has unrelated in-progress edits, including the existing transfer pipeline and tests. This plan does not modify them. Freeze a source revision and record any intentionally reused working-tree changes before implementation results become reproducible evidence.

## 13. Delivery sequence and exit conditions

Estimates assume one engineer with bounded parallel review, available GPUs, and no new model training infrastructure. They are planning ranges, not deadlines. Cross-model research can fail its gates.

### Phase 0 — Freeze contracts and evaluation (2–3 engineering days)

Produce `contracts.py`, model/config schemas, source snapshot rules, benchmark manifest, and explicit quality/latency/cost thresholds. Add a fake backend and fixtures for a three-role run. Lock dependencies only after checking the selected serving versions.

Record available GPU inventory and measured capacity requirements; choose the first workload and a concrete training GPU-hour cap before any paid run. These are execution prerequisites, not assumptions that this planning turn provisions hardware.

**Exit:** configuration precedence, model identity, task/artifact schemas, budget transitions, and terminal-state tests pass; at least 120 development tasks are defined or a documented acquisition plan blocks benchmark promotion.

### Phase 1 — Usable native-replay router (3–5 days)

Implement `registry.py`, `policy.py`, `executor.py`, `tools.py`, `verification.py`, text backend, CLI, and traces. Include per-task selection, pinned models, context materialization, C1/C2 isolation, one repair cycle, artifact hashes, failure states, and cancellation. Produce single-model and three-role native baselines with equivalent verification protocols.

**Exit:** AC1/AC2/AC9 pass on local tests and end-to-end development tasks; traces reproduce actual model choices. A user can choose three supported open models and receive a result with explicit review/qualification status even when no KV pair is supported. `checked_by_profile` is reserved for AC7-qualified profiles.

### Phase 2 — Canonical prefixes and exact cache control (4–7 days)

Implement `context.py`, cache contracts/broker/lifetimes, research cache adapter, and one vLLM exact-reuse/transport path. Complete the external destination-tensor import spike described in Section 5 and demonstrate native/mapped namespace separation. Pin engine/connector versions. Begin within one process or node; cross-host transfer is unnecessary for the first heterogeneous result.

**Exit:** AC3/AC8 pass, including distinct role prompts, same-prefix append behavior, pending tokens, invalidation, and cancellation. Publish complete-workflow exact-reuse timings; a transfer demo alone does not meet the exit.

### Phase 3 — Reproduce and diagnose one heterogeneous edge (3–5 days plus bounded GPU runs)

Create the Qwen3 pair manifest and reproduce native, direct-compatible, and packed-mapper arms on actual role prompts. Run functional and recall gates plus stage-continuation tests. Train no new model before reproducing the baseline.

**Exit:** reproducible pass/fail diagnosis with paired quality, total latency, memory, and transfer bytes. A failure is a completed experiment, not permission to enable the edge.

### Phase 4 — Behavioral adapter round (1–3 weeks, explicitly uncertain)

Test up to two justified repair/fusion candidates within the preregistered training budget; choose using development data, then confirm once. Reuse `target_kv_proposer.py` concepts where appropriate. Record training cost and evaluate the full source→destination suffix behavior.

**Exit:** either an adapter meets AC4 on the sealed suite and proceeds, or the heterogeneous path remains experimental with a specific failure report. This phase has no guaranteed successful model artifact.

### Phase 5 — Serving and route optimization (4–7 days; basic scheduler work can overlap Phase 4)

Integrate a passing adapter into the pinned serving worker; test mapped-cache import, fused/blockwise mapping where worthwhile, memory reservations, overlap, and fallback. Profile route buckets and build explainable break-even policy. Do not optimize a low-quality adapter into the default path.

**Exit:** AC5/AC6/AC8/AC10 pass on intended hardware for the advertised workload slices. Compare against the optimized same-engine controls, not just a slow reference backend.

### Phase 6 — User interface, canary, and documentation (3–5 days)

Build model-per-task/role controls, transfer-status display, route explanation, and run trace. Add mapper revocation, a native-replay switch, deployment recipes, and reproducible examples. Canary experimental mapping only after the offline gates; include shadow overhead in costs.

**Exit:** all applicable acceptance criteria pass, UI and CLI resolve identical assignments, canary evidence is recorded, and rollback is tested.

**Expected sequencing:** a usable text-routing prototype in roughly 1–2 weeks, exact-cache support and measurement in roughly 2–3 weeks, and a gated heterogeneous prototype in roughly 4–7+ weeks if the pair succeeds. These ranges overlap some work and exclude hardware procurement. Broad arbitrary-model transfer has no defensible fixed delivery date.

## 14. Validation commands and evidence to collect during implementation

Commands below describe the planned interface; they are not runnable artifacts yet.

```bash
uv run --project subprompt_routing pytest subprompt_routing/tests
uv run --project subprompt_routing ruff check subprompt_routing
uv run --project subprompt_routing pyright subprompt_routing/src
uv run --project subprompt_routing subprompt route explain --task code_change
uv run --project subprompt_routing subprompt eval --manifest subprompt_routing/benchmarks/confirmation.toml
```

Use targeted tests after each slice, then the package checks. GPU integration is an explicit lane, never silently skipped while claiming cache support. Each phase saves an acceptance report and trace IDs; benchmark failures retain raw paired rows. CPU/fake tests prove orchestration, not GPU-transfer correctness.

Test categories:

- **Unit:** precedence, route filters, budgets, hashes, cache-contract mismatches, tensor geometry, token boundaries, cost arithmetic, verdict parsing.
- **Integration:** actual selected checkpoints, exact reinjection, role suffixes, mapper import, all worker ranks/shards, streaming cancellation, native fallback.
- **End-to-end:** code changes with tests, extraction with provenance, source-grounded answers, C1/C2 information isolation, checker qualification overrides, dynamic discoveries outside `P`, checker repairs, multi-turn file changes, context overflow.
- **Fault/adversarial:** stale/cross-project handles, crash after tool completion, injected source instructions, forged doer success, corrupted or missing cache blocks, unsupported schema, output truncation, degenerate generation.
- **Observability:** no unclassified terminal outcome, reconciled stage/total timing, complete failed-run costs, redacted logs, monotonic local clocks and correlated multi-worker spans.

## 15. Risks, alternatives, and decision record

### Principal risks and responses

- **Translation preserves tensors but loses behavior.** Gate on complete tasks and free-running continuations; keep native fallback and stop the bounded research round when it fails.
- **The useful context is discovered after A's transferable prefix.** Scope mapped-v1 to static/preassembled bundles, account for dynamic sources as native suffix work, and separately measure whether canonical rematerialization or a longer-transcript contract pays off.
- **The checker inherits the same mistake.** Use native checker state initially, independent source-based criteria, deterministic validators, and adversarial checker calibration. Different models alone do not guarantee independence.
- **Three models make short tasks slower.** Measure the single-model control; limit marketing/recommended profiles to winning workloads. Offer direct routes only through explicit user policy.
- **Transfer bytes erase prefill savings.** Begin on one node, keep tensors GPU-resident, measure copies/synchronization, and disable transfer below measured crossover lengths.
- **Residency and queueing erase cost savings.** Account for idle allocations and concurrent memory; favor two resident checkpoints for three roles where quality permits.
- **Template/tokenizer or runtime changes invalidate results.** Lock full contracts, run compatibility fixtures, and revoke affected adapters until revalidated.
- **Replay causes duplicate side effects or stale reviews.** Persist tool execution IDs and artifact hashes; validate work in an isolated workspace; bind verdicts to immutable artifacts.
- **Training results do not generalize to user task classes.** Split by source project/document, retain unsupported-domain native paths, and re-evaluate on workload drift.

### Alternatives considered

1. **Text-only router.** Fastest useful delivery and supports arbitrary model choices; repeated prefill can be expensive. Keep as baseline and fallback, not as the claimed cross-model innovation.
2. **Exact same-checkpoint reuse only.** Strongest correctness starting point and useful across roles; cannot by itself satisfy heterogeneous state-transfer research. Adopt as a required control.
3. **Universal pairwise mapper at launch.** Attractive UX, but pair count, tokenization differences, quality failures, and training/maintenance cost make it ungrounded. Reject for initial scope.
4. **One cache-compatible model family with shared computation.** Could offer a cleaner long-term state interface, but requires suitable checkpoints or co-training and restricts model choice. Keep as a later model-design lane; shared-layer oracle experiments do not establish an available deployable family.
5. **Adopt an entire agent framework or fork jcode immediately.** Gains an interface but couples serving research to a larger application. Borrow tested typed-handoff/model-pinning ideas now; integrate through a thin API after the core is proven.

### Decision

Build a configurable workflow runtime whose route choices include cache mode and model residency. Retain durable explicit context. Ship native replay and exact cache reuse first, while validating one heterogeneous edge in parallel. Enable mapped transfer only for demonstrated model/task/runtime slices. Keep the checker independent and evaluate time and cost to an accepted result.

**Why:** this supports the user's model choices immediately, reuses the repository's research, makes the KV component measurable, and does not hide failed transfer behind provisional TTFT gains.

**Consequences:** some user-selected routes will re-prefill; an experimental route may be unavailable; cache eligibility is visible in the UI; preserving independent checking can consume part of the prefill saving. These are explicit tradeoffs, not implementation surprises.

## 16. Review points and handoff

The draft assumes coding and source-grounded text tasks, a two-checkpoint Qwen3 starting profile, a native two-step checker, opt-in approximate transfer first for static bundles, and the quality/performance gates above. The most consequential changes you could make are the first workload, acceptable quality loss, available GPU budget, and whether every route must use three distinct model checkpoints.

All new work is scoped to `subprompt_routing`. During this planning turn, no dependencies are installed, no GPU jobs run, no existing research code changes, and no implementation begins. After your edits to the plan, execute phase by phase with evidence at each exit; independent implementation lanes can cover contracts/orchestration, cache/serving, and evaluation, with one integration owner.

### Planning verification

The draft's existing local file links and line bounds were checked, its example TOML parsed, and its arithmetic/cache-mode distinctions reviewed. Independent architecture review found no remaining blocker to user review after adding the materialization boundary, checker isolation, token alignment, cache namespaces, serving-import spike, and independent benchmark controls. Application tests and GPU benchmarks have not run because the implementation does not exist yet. Architecture review is a planning check, not evidence that any proposed performance target has been achieved.
