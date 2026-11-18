# Cache-Aware Coding Agent Router: Dynamic DAG Architecture

**Date:** 2026-11-18

## Recommendation in one paragraph

Build a **dynamic DAG runtime**, but keep four decisions separate: graph planning, cache allocation, per-node model routing, and verification. One source model should prefill each stable repository snapshot once. The runtime should fork immutable cache branches for independent DAG nodes and lazily map that shared prefix into destination models. A tiny learned policy can choose the execution arm for each node, while deterministic tools and stronger models validate outputs and trigger escalation. Parallelize independent read-heavy work aggressively. Parallelize writes only when their write sets are disjoint. Do not make one model both decompose the job and decide every execution route.

## 1. The four policies

The current logistic regressor is useful, but it solves only one part of the system. The production router should expose four policies with separate training data and metrics.

| Policy | Decision | Recommended first implementation |
|---|---|---|
| `graph_policy` | What tasks exist and which depend on which? | 8B planner, conservative typed output |
| `cache_policy` | Which context snapshot, prefix, and mapped cache should a node use? | Deterministic runtime rules |
| `arm_policy` | Which model arm should execute a ready node? | Current logistic regression plus calibrated thresholds |
| `verification_policy` | Accept, retry, repair, or escalate? | Tests and static tools first, model judge second |

This separation matters because the current post-generation classifier observes cheap-arm behavior. It can decide whether an attempted cheap result is promising. It cannot reliably decide how to decompose an unseen repository task before any work has happened.

## 2. Model hierarchy

### Tier 0: CPU controller

No language model.

Responsibilities:

- Maintain the DAG and readiness queue.
- Track repository snapshot versions and cache keys.
- Detect read and write conflicts.
- Calculate predicted latency, GPU cost, and escalation cost.
- Run the logistic regression and threshold policy.
- Cancel redundant speculative work.

### Tier 1: shared context reader and prefill model

Use the smallest source model that preserves useful mapped-cache quality, initially 1.7B or 4B.

Responsibilities:

- Prefill the canonical repository or selected context once.
- Produce reusable hidden-state and cache features.
- Optionally produce cheap drafts used by the behavioral classifier.
- Retain an immutable source cache for every versioned context snapshot.

The reader does not need to generate a natural-language summary for every branch. The cache is the fast state transport. Explicit artifacts remain the authoritative communication format.

### Tier 2: planner and difficulty judge

Use an 8B model, preferably over a mapped cache when that path is validated.

Responsibilities:

- Convert the user request into a shallow typed DAG.
- Assign node kinds, dependencies, read sets, write sets, deliverables, and verifiers.
- Estimate coupling and uncertainty.
- Act as the pre-generation gate for predictably hard nodes.

The existing experiments support an 8B judge, not a 0.6B or 1.7B judge. Small judges were near noise, while behavioral features and an 8B judge were useful.

### Tier 3: cheap executors

Use native 1.7B or 4B for bounded and strongly specified nodes.

Good candidates:

- symbol lookup and localization
- boilerplate
- focused test generation
- documentation updates
- simple single-function patches
- formatting and mechanical transformations

Run multiple cheap executors in parallel only when their combined expected value exceeds the extra decode cost. Two cheap drafts are useful when their behavior feeds the classifier or when tests can select the winner.

### Tier 4: mapped specialist executors

Use mapped 4B to 32B, or a later mapped 4B to 8B path, for the main coding workload.

Potential specialist roles:

- localizer
- patch generator
- test author
- dependency or API researcher
- reviewer

Prefer one receiver base model with role-specific prompts before maintaining many full specialist checkpoints.

A useful future option is a **suffix-only specialist adapter**. Keep the receiver's prefix cache contract fixed, activate a role adapter only during suffix processing, and train the adapter in exactly that asymmetric configuration. This can let multiple specialists consume the same mapped prefix. It must be validated as its own execution arm.

### Tier 5: authority model

Use native 32B for:

- architecture changes
- high-coupling multi-file edits
- nodes with no reliable verifier
- low-confidence or distribution-shifted tasks
- repair after integration failure
- final synthesis when branch outputs conflict

The 32B is a fallback authority, not an assumption that it always dominates. Current DevEval results include items solved by cheap arms that the 32B misses, so verified cheap outputs should not be discarded merely because the big model disagrees.

## 3. Dynamic DAG, not a fixed role chain

Use a dynamic DAG whose nodes have explicit contracts. The initial plan should be shallow. Nodes can add children after discovering new information.

```mermaid
flowchart TD
    U[User request] --> X[Context compiler and snapshot]
    X --> P[8B graph planner]
    P --> L[Localization and repo research]
    P --> E[External API or dependency research]
    L --> I[Implementation]
    E --> I
    L --> T[Test planning]
    I --> V[Local validation]
    T --> V
    V -->|pass| G[Global integration checks]
    V -->|fail| R[Repair or escalation]
    R --> V
    G -->|pass| F[Final response]
    G -->|fail| B[32B integration repair]
    B --> G
```

The graph planner should produce nodes resembling:

```json
{
  "id": "implement-auth-fix",
  "kind": "patch",
  "depends_on": ["locate-auth-flow", "research-library-contract"],
  "snapshot_id": "repo@abc123",
  "read_set": ["src/auth/**", "tests/auth/**"],
  "write_set": ["src/auth/session.py"],
  "deliverable": "unified_diff",
  "verifier": ["pytest tests/auth", "ruff check"],
  "risk": "medium",
  "allowed_arms": ["native_4b", "mapped_4b_to_32b", "native_32b"]
}
```

## 4. Cache topology

```mermaid
flowchart LR
    S[Repository snapshot] --> C[Canonical context compiler]
    C --> A[Small source prefill once]
    A --> AK[Immutable source KV]
    AK --> M8[Lazy map to 8B]
    AK --> M32[Lazy map to 32B]
    AK --> N1[Cheap branch cache]
    M8 --> N2[Planner or judge branch]
    M32 --> N3[Patch branch]
    M32 --> N4[Research branch]
    M32 --> N5[Verification branch]
```

Rules:

1. Cache objects are immutable prefixes. Every node gets a forked suffix state.
2. Cache keys include repository snapshot hash, selected files, serialization format, source model revision, destination model revision, mapper revision, and specialist adapter revision.
3. Destination caches are created lazily. Do not map to every resident model before a node needs it.
4. Tool outputs and patches are explicit artifacts. Do not rely on hidden cache state as the only communication channel.
5. A repository mutation creates a new snapshot version. Nodes that require the new state must not silently use the old prefix.
6. Read-only nodes can continue on an older snapshot if their contracts permit it. Write nodes must rebase before merge.

### Important fine-tuning constraint

A cache cannot safely be transferred to an arbitrary fine-tuned destination just because its tensor shapes match. The destination weights determine the prefix K and V values. A different LoRA or fine-tuned checkpoint changes that contract.

Use one of these supported patterns:

- Train and validate a directed mapper for each destination checkpoint.
- Keep one receiver checkpoint and specialize through prompts.
- Train suffix-only adapters against the frozen mapped-prefix contract.
- Restrict a specialization so prefix cache formation is provably invariant, then validate that claim.

## 5. When to split into parallel nodes

Split when all of the following are true:

1. There are at least two ready nodes with no dependency edge between them.
2. Their required context is already available or shares a substantial prefix.
3. Their outputs have explicit contracts such as evidence, a patch, tests, or a structured decision.
4. Failure in one branch can be detected or isolated.
5. Their write sets are disjoint, or they are read-only.
6. Each branch has enough work to amortize scheduling, mapping, and merge overhead.

Use a simple expected-wall-time test:

```text
parallel_value = serial_time
                 - expected_critical_path
                 - cache_map_overhead
                 - scheduling_overhead
                 - expected_merge_and_rework
```

Parallelize only when `parallel_value` is positive by a safety margin.

### Usually worth splitting

- repository localization and external documentation research
- two independent dependency questions
- implementation and test authoring after the interface is fixed
- several read-only repository investigations
- independent patches to disjoint files
- speculative candidates when a fast deterministic verifier can select one

### Usually not worth splitting

- a short one-file patch
- research that directly determines the implementation contract
- tightly coupled edits to the same function or API
- sequential debugging where each step depends on the latest traceback
- work with no reliable verifier and high semantic coupling
- tasks whose shared context is small enough that cache reuse saves little

## 6. Three forms of parallelism

Keep these separate in metrics.

### Task parallelism

Different nodes do different useful work. This is the default and highest-value form.

Example: localize code, inspect tests, and research an external API concurrently.

### Candidate speculation

Several models attempt the same node. Use this only for uncertain, high-value nodes with a cheap verifier. Cancel losing branches when one candidate passes.

Example: 4B and mapped-32B produce patches concurrently, then tests choose the first passing candidate.

### Pipeline overlap

Later-stage preparation overlaps with earlier work without violating dependencies.

Example: test discovery can run while implementation is in progress, but final test generation waits until the changed interface is known.

## 7. Per-node routing policy

Use a two-stage gate around each execution node.

```mermaid
flowchart TD
    N[Ready DAG node] --> H{Hard or shifted?}
    H -->|yes| B[Native 32B]
    H -->|no| C[Cheap or mapped attempt]
    C --> Q[Behavioral features plus 8B judge]
    Q -->|promising| T[Run node verifier]
    Q -->|bad| B
    T -->|pass| A[Accept artifact]
    T -->|fail| B
    B --> V[Run verifier]
    V -->|pass| A
    V -->|fail| R[Repair, replan, or report blocked]
```

Recommended initial policy:

- **Pre-generation gate:** static node features plus 8B judge. Skip cheap work for clearly hard nodes.
- **Post-generation gate:** current behavioral logistic regression. Escalate obvious rambling, looping, truncation, or abnormal-length outputs before expensive test execution when that is economically justified.
- **Verifier:** run exact tools whenever available.
- **Escalation:** preserve the cheap artifact and test evidence so the larger model repairs rather than restarts blindly.

Do not route solely by task labels such as `research` or `coding`. Route by task type, context shape, coupling, verifier availability, behavior, and current system load.

## 8. Merge and quality preservation

### Artifact bus

Branches exchange typed artifacts, not free-form conversations:

- `EvidencePacket`: claim, source, file or URL, confidence, snapshot
- `LocalizationResult`: symbols, files, call paths, uncertainty
- `PatchArtifact`: diff, base snapshot, write set, assumptions
- `TestArtifact`: tests added, commands, results
- `ReviewArtifact`: defect, severity, evidence, proposed repair

### Merge policy

1. Reject patches whose base snapshot does not match and cannot rebase cleanly.
2. Serialize overlapping write sets.
3. Apply independent patches in a deterministic order.
4. Run node-local checks after each patch.
5. Run the full integration suite at the join.
6. Send failures and all branch artifacts to the repair node.

### Verification hierarchy

1. Compiler, type checker, unit tests, integration tests, linters, schema validation.
2. Invariants and task-specific executable checks.
3. Independent model review over the original request, artifact, and evidence.
4. Strong-model synthesis or repair.

A model checker should never override a failing deterministic verifier. A passing model review should not be treated as proof when executable validation exists.

## 9. Quality can improve, not just remain equal

Parallel models improve quality when they create **diverse verified evidence**, not when they merely vote.

Useful quality-improving patterns:

- localizer and implementer are separate, reducing premature commitment
- independent test author catches assumptions made by the patcher
- research branch supplies source-backed API constraints
- cheap and big models produce diverse candidates, tests choose the actual winner
- global integration model sees every artifact and failure trace

The important observation from current DevEval work is that the 32B is not a strict superset of the cheap models. A router with execution-based selection can outperform always-32B by retaining solutions that actually pass.

## 10. What to build next

### Milestone 1: typed DAG simulator

Extend `subprompt_routing` with backend-neutral types:

- `TaskNode`
- `Artifact`
- `ContextSnapshot`
- `CacheHandle`
- `RouteDecision`
- `VerificationResult`
- `DagScheduler`

Use fake backends and measured cost distributions first. Simulate critical-path latency, GPU cost, cancellations, and escalation.

### Milestone 2: fixed coding workflow

Implement one bounded graph:

```text
localize || inspect_tests || dependency_research
          -> implement
          -> local_verify
          -> integration_verify
          -> repair if needed
```

Use the existing source prefill and mapped-cache branch mechanism. Keep writes serialized in this milestone.

### Milestone 3: node-level arm router

Integrate the current logistic regressor as `arm_policy`. Add node features:

- node kind
- verifier availability
- read and write set sizes
- dependency depth
- context tokens
- selected-file count
- changed-file count
- cheap generation behavior
- mapped generation behavior
- 8B judge score

Train against cost at episode-level quality parity, not only per-call AUC.

### Milestone 4: real parallel execution

Run independent ready nodes concurrently. Add:

- GPU admission control
- cache residency and eviction
- cancellation
- write-set locking
- snapshot rebasing
- global integration checks

### Milestone 5: learn the split policy

After collecting real traces, train a separate `split_policy` to predict whether decomposition reduces critical-path latency without increasing episode failure. Labels should come from replaying the same task as single-model, serial DAG, and parallel DAG executions.

## 11. Acceptance gates

Do not ship based on per-node classifier AUC alone.

| Gate | Requirement |
|---|---|
| Episode quality | Routed agent within CI of always-32B, with a stretch goal above it |
| Wall time | Median and p95 time to a verified result improve |
| GPU cost | At least 20% lower than always-32B |
| Parallel value | Critical path improves after merge and rework costs |
| Cache value | Shared-prefix fanout beats independent native prefills |
| Safety | No stale snapshot use, silent incompatible cache reuse, or unverified merge |
| Calibration | Abstain to 32B under distribution shift and no-verifier tasks |

## Bottom line

Use a dynamic DAG, but make the DAG a graph of **typed contracts over versioned context snapshots**. The source model pays the reading cost once. The cache layer fans that context into independent model branches. The node router selects cheap, mapped, or native-big execution. Verification and escalation preserve quality. Split for independent evidence and disjoint work, not simply because more models are available.
