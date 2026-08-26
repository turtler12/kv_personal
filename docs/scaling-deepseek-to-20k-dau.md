# Scaling DeepSeek inference to 20,000 daily users

> **Implementation status, 2026-08-26:** the repository-side control plane described here is now implemented. It is not yet a live three-cell deployment. Managed PostgreSQL, Redis, S3-compatible storage, private networking, and the two additional 8xH100 nodes still need real credentials, endpoints, migrations, and acceptance testing.

## What is implemented now

The software implementation in the `inference` repository now includes:

- a shared multi-cell runtime with pooled asynchronous HTTP transport, least-outstanding-work routing, circuit breakers, draining support, and strict per-cell leases;
- Redis-backed, crash-expiring admission leases for per-key and per-tenant concurrency, request rate, token rate, aggregate model work, and capacity shared across API replicas and queue workers;
- one shared capacity path for the OpenAI-compatible developer API, Playground, product chat, the Node application proxy, and queued inference, with reserve-and-settle billing on the metered surfaces;
- transactional reserve-and-settle billing with exact-once settlement guards and a transactional outbox;
- PostgreSQL engine, pool, migration, and readiness support;
- dedicated parallel queue workers with ownership leases, heartbeats, expired-work reclaim, PostgreSQL `SKIP LOCKED`, tenant rotation, retry ownership guards, outstanding-job caps, and shared inference admission;
- AES-GCM encrypted large queue results in local development or S3-compatible production storage, authenticated retrieval, retention metadata, and purge tooling;
- liveness and capacity-aware readiness, protected Prometheus-compatible inference metrics, load-test acceptance thresholds, systemd cell and worker units, and a production-shaped three-replica control-plane template behind a streaming HAProxy edge; and
- a node bring-up, drain, rollback, and canary runbook in `ops/deepseek-multi-cell-runbook.md`.

The implementation deliberately does not invent infrastructure credentials or claim live validation. A real Redis server, PostgreSQL server, object bucket, private network, and the two future GPU nodes were unavailable on the implementation machine. The live acceptance workflow remains mandatory.

### What three 8xH100 nodes provide

Using the retained per-node benchmark as an additive planning ceiling, three identical cells provide approximately:

| Capacity view | Three nodes | At 70% target utilization | After losing one node, raw |
|---|---:|---:|---:|
| Prompt-only throughput | 106,290 tokens/s | 74,403 tokens/s | 70,860 tokens/s |
| Output-only throughput | 29,766 tokens/s | 20,836 tokens/s | 19,844 tokens/s |
| Configured concurrent sequences | 384 | 269 equivalent at 70% | 256 |

These prompt and output maxima came from separate saturated tests and are not simultaneously achievable. Mixed traffic must use the additive service-time formula below. Three nodes are a strong initial fleet and remove the single-host failure mode, but they do **not** certify the document's base scenario, which estimates four cells at peak and five with one-cell failure tolerance. Production token distributions and a mixed load test decide whether the third node is sufficient or an overflow/fourth cell is needed.

## Executive recommendation

Do not size this system from daily active users alone. Size it from the peak arrival rates of prompt and output tokens. At 20,000 users per day, the existing 8xH100 deployment may be sufficient for a light workload, while a heavy workload could require more than 20 equivalent fleets.

### Scope and interpretation

This document began as a planning document and now also records the implemented repository-side foundation. Live infrastructure changes still wait for the workload and product decisions below and for operator-approved node access. It interprets “20,000 users per day” as 20,000 daily active end users across every DeepSeek-backed surface in this repository, including application chat, Playground, the public developer API, and queued inference. If the target instead means 20,000 API customers, companies, registered accounts, or total requests per day, the capacity result changes materially.

The request did not specify requests per user, token-length distributions, cache hit rate, streaming share and duration, geographic peak shape, SLOs, jurisdictions, or whether managed overflow may serve the same model identity. The light, base, and heavy cases below are explicit planning assumptions, not predictions. The model-cell anchor is the repository's current DeepSeek V4 Flash 8xH100 deployment and retained benchmark. Production measurements must replace every assumed workload input before GPU purchasing.

The recommended path is:

1. **Keep the current tested vLLM configuration and scale it horizontally.** Treat each 8xH100 deployment as one independent inference cell. Do not attempt another single-host optimization project before production traffic identifies a specific bottleneck.
2. **Replace SQLite and process-local admission before adding API replicas.** Move durable state to managed PostgreSQL and shared rate/concurrency state to Redis. Then run at least three stateless API gateway replicas.
3. **Separate immediate and delayed execution.** Send admitted synchronous streaming requests directly to a healthy model cell. Put only asynchronous and batch work in the durable queue.
4. **Start with two warm model cells for availability, then burst or overflow based on measured token demand.** GPU model startup is too slow for reactive request-by-request autoscaling. Scale predictively and preserve a warm buffer.
5. **Use PostgreSQL as the source of truth for the delayed queue at this scale.** Add `FOR UPDATE SKIP LOCKED`, tenant fairness, parallel workers, and object storage for large results. Kafka and a custom multi-cloud fleet builder are not yet justified.
6. **Fix economics and abuse limits before opening access.** The current published DeepSeek rates are below measured GPU cost. More traffic increases losses. Add per-key and per-tenant token buckets, spend limits, and a sustainable rate card or an explicit subsidy budget.
7. **Use one primary infrastructure environment plus a tested overflow path.** A full multi-cloud scheduler is substantially more complex than the 20,000-user target requires. Add regional or jurisdictional pools only when a contractual requirement exists.

## What the high-level proposal gets right

The proposal correctly identifies the important logical responsibilities:

- admission, authentication, quotas, and validation at an API gateway;
- durable asynchronous operations;
- a scheduler distinct from model execution;
- fleet health and readiness;
- immutable usage records feeding billing;
- explicit retention and purge work; and
- jurisdiction and service priority as scheduling inputs.

The main change is deployment granularity. These should not all become independent network services now. At 20,000 daily users, that would create more failure modes and operational work than useful capacity.

| Proposed component | Deploy now as | Reason |
|---|---|---|
| API FE | Replicated stateless gateway deployment | Scales streaming connections and admission independently |
| Inference scheduler | Separate delayed-job worker deployment | Different lifecycle and scaling from HTTP requests |
| Inference executor | Existing vLLM model cells | vLLM already owns continuous batching, KV-cache scheduling, and execution |
| Fleet manager | Small router/control-plane module | Health, draining, and cell selection belong together initially |
| Fleet builder | Infrastructure-as-code and an operator runbook | Provisioning GPUs is slow control-plane work, not a request-path service |
| Usage-to-billing converter | Transactional settlement plus an outbox consumer | Request settlement must be correct immediately; invoicing can be asynchronous |
| Data purge | Scheduled worker | Isolated, retryable maintenance task |

The executor should not pull the “top job” from a global queue. The scheduler should assign work to a model cell, and vLLM should schedule and batch the admitted sequences within that cell.

## Baseline system assessment before this implementation

The repository had useful production primitives, but could not safely scale out before the implementation summarized above. This section is retained as the baseline and rationale for the changes.

### What is already strong

- The DeepSeek runtime has a repeatable benchmark and a tested 8xH100 configuration: TP2, DP4, expert parallelism, FP8 KV cache, DSpark, and a 16,384 batched-token limit (`ops/deepseek-v4.service`).
- The retained deployment sustained approximately **35,430 prompt tokens/s** or **9,922 output tokens/s** under the benchmark's separate saturated workloads, with no errors or preemptions (`ops/deepseek-optimization-results-20260821.md`).
- API keys are stored as keyed digests, and billing reserves worst-case credit before inference, snapshots prices, settles reported usage, and records ledger entries (`backend/src/chat_backend/api_billing.py`).
- Streaming usage is captured from the upstream SSE response, and non-streaming requests support idempotency replay (`backend/src/chat_backend/routers/openai_api.py`).
- Queued jobs have durable states, atomic conditional claiming, retry backoff, cancellation, and batch grouping (`backend/src/chat_backend/queued_inference.py`).
- The model endpoint is currently private and reached through a restricted tunnel rather than exposed publicly (`ops/README.md`).

### Baseline scaling blockers

1. **SQLite is the production state store.** It serializes writes, prevents safe horizontal application scaling, and requires stopping services for deployment migrations. `ops/deploy-ingomoney` explicitly rejects non-SQLite migration targets.
2. **Admission is process-local, model-only, and not shared by every inference path.** `ApiConcurrencyLimiter` is an in-memory counter used by the public OpenAI-compatible route. Multiple gateway processes would each admit up to the full model limit, while Playground, application chat, queued inference, and the Node chat proxy do not all pass through that limiter. The documented per-key, per-company, and RPM settings are deprecated and not enforced.
3. **The gateway uses blocking HTTP clients.** Every completion calls synchronous `httpx.post`, and every stream creates a new synchronous client. Reusing async connection pools is necessary for hundreds or thousands of concurrent streams.
4. **The queue worker is embedded in the API process.** Every API replica would start recovery and a queue worker. Startup recovery currently requeues every `running` job, including jobs potentially owned by another healthy process.
5. **Only one queued job is processed at a time.** The current global priority queue has no tenant fairness, no admission relationship to interactive capacity, and can be monopolized by high-priority submissions.
6. **The model host, production gateway, and SSH tunnel are single points of failure.** A process restart, tunnel failure, host failure, or deployment interruption can remove all DeepSeek capacity.
7. **Health checks are too shallow.** The application health route checks only the database. It does not distinguish liveness, readiness, model availability, or degraded capacity.
8. **Large results and some replay bodies live in the relational database.** At millions of requests, response payloads will dominate backups and hot indexes. The usage table alone can reach tens of millions of rows per month.
9. **There is no production traffic feedback loop.** The model has benchmark data, but the product needs per-route arrival token rates, TTFT, inter-token latency, queue age, rejection rate, disconnects, and billing reconciliation.
10. **The current DeepSeek price is structurally loss-making.** The repository's measured GPU-only breakeven is about `$0.250/M` input and `$0.894/M` output, while the published Priority rate is `$0.15/M` and `$0.35/M`. This excludes idle time, networking, storage, monitoring, retries, and operations.

### Unify the current inference paths

There are currently several paths to model capacity, and they do not have identical admission, metering, or persistence behavior:

| Path | Current behavior | Required plan |
|---|---|---|
| Public `/v1/chat/completions` | Prepaid reservation, usage settlement, process-local model concurrency limit | Make this shared gateway pipeline the canonical immediate path |
| Authenticated Playground | Prepaid reservation and settlement, but separate handler and no shared model limiter | Reuse the same admission, routing, streaming, and settlement service |
| Backend application chat | Synchronous `ChatProvider` call plus conversation persistence and audit, without the developer API admission pipeline | Preserve conversation behavior but dispatch through the canonical inference service |
| Node `/api/chat/completions` | Authenticates a user, then proxies directly to the model URL | Remove direct model authority from the frontend tier and route through the canonical gateway |
| Queued and batch inference | Durable reservation/job flow and one in-process worker | Dispatch through the same shared capacity manager from separate workers |

This consolidation is a design requirement, not a public API consolidation. The browser, Playground, developer API, and queue can retain different product semantics while sharing one internal `admit -> route -> observe -> settle` pipeline. Otherwise capacity can be oversubscribed and usage can bypass the controls used for planning.

## Capacity model

### Formula

Let:

- `U` be daily active users;
- `R` be requests per user per day;
- `I` and `O` be average prompt and output tokens per request;
- `Q_i = 35,430` prompt tokens/s and `Q_o = 9,922` output tokens/s, from the retained benchmark;
- `P` be the peak-to-daily-average token arrival multiplier;
- `T` be target maximum fleet utilization, initially `0.70`.

A conservative mixed-workload estimate for one 8xH100 fleet is:

```text
requests_per_day = U * R
fleet_service_seconds_per_day = requests_per_day * (I / Q_i + O / Q_o)
average_fleet_load = fleet_service_seconds_per_day / 86,400
peak_fleets = ceil(average_fleet_load * P / T)
```

The prompt and output benchmark rates were measured in separate workloads. Adding their service times is intentionally safer than pretending both maxima are simultaneously available. It is still only a planning estimate. A representative mixed-workload load test is the launch authority.

### Planning scenarios

| Scenario | Requests/user/day | Prompt/output tokens | Requests/day | Prompt/output tokens/day | Peak factor | Average 8xH100 load | Fleets for peak at 70% | With one-cell failure tolerance |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Light | 5 | 1,000 / 300 | 100,000 | 100M / 30M | 3x | 0.07 | 1 | 2 |
| Base | 20 | 2,000 / 600 | 400,000 | 800M / 240M | 4x | 0.54 | 4 | 5 |
| Heavy | 50 | 4,000 / 1,200 | 1,000,000 | 4B / 1.2B | 5x | 2.71 | 20 | 21 |

These are scenarios, not forecasts. The difference between them is why “20,000 users” is not a hardware requirement.

Concurrency must also be measured. For streaming traffic:

```text
concurrent_streams ≈ peak_requests_per_second * p95_request_duration_seconds
```

For the base case, average traffic is 4.6 requests/s and a 4x peak is 18.5 requests/s. If p95 stream duration is 10 seconds, about 185 concurrent client streams must be supported even before retries. That already exceeds the current process-local DeepSeek limit of 128 and motivates multiple gateway and model cells.

### Economics check

At the base assumptions, current published rates produce approximately:

```text
800M input tokens/day  * $0.15/M = $120/day
240M output tokens/day * $0.35/M =  $84/day
Total                                  $204/day, or about $6,120/month
```

One always-on host at the repository's `$31.95/hour` input is approximately `$23,004/month`. The base workload consumes about 13 full-throughput fleet-hours per day before peak headroom, which is about `$12,450/month` even if capacity could be purchased perfectly elastically. The current rate card therefore recovers only about half of utilized GPU cost in this scenario and much less than always-on, redundant capacity cost.

Before launch, choose one explicitly:

- raise prices above fully loaded cost plus margin;
- restrict free/subsidized usage with a fixed acquisition budget;
- route eligible traffic to a less expensive model; or
- obtain materially cheaper committed GPU capacity.

Do not scale a negative-margin rate card without a hard spend ceiling. If 20,000 users also meant 20,000 separately credited companies, the current `$5` signup credit would create up to `$100,000` of promotional balance exposure.

## Target architecture

```mermaid
flowchart LR
    C[Clients and SDKs] --> E[CDN, WAF, load balancer]
    E --> G[Stateless API gateway replicas]
    G --> P[(Managed PostgreSQL)]
    G --> R[(Redis admission and leases)]
    G --> MR[Inference router]

    MR --> A[DeepSeek cell A, 8xH100]
    MR --> B[DeepSeek cell B, 8xH100]
    MR -. overflow .-> O[Warm burst cell or approved provider]

    G -->|async submit| P
    P -->|claim with SKIP LOCKED| W[Scheduler and queue workers]
    W --> R
    W --> MR
    W --> S[(Encrypted object storage)]

    P --> X[Transactional outbox]
    X --> BI[Billing, analytics, and audit consumers]
    BI --> WH[(Warehouse and invoice system)]

    M[Metrics, logs, and traces] --- G
    M --- W
    M --- MR
    M --- A
    M --- B
```

### Request paths

#### Immediate streaming request

1. The edge enforces body-size, connection, and coarse IP abuse limits.
2. A gateway authenticates the API key and validates the model, context, and maximum output.
3. One PostgreSQL transaction creates the usage reservation and immutable price snapshot.
4. A Redis Lua operation atomically acquires tenant, key, and model-cell token/concurrency leases with TTLs.
5. The router chooses a ready cell using least outstanding estimated work, with bounded prefix-affinity as a secondary signal.
6. The gateway streams asynchronously from vLLM to the client.
7. Completion, client cancellation, timeout, and upstream failure all close the lease and settle or release the reservation exactly once.
8. If no immediate capacity exists, return an OpenAI-compatible `429` with `Retry-After` and offer the delayed endpoint. Do not persist a synchronous HTTP request in a database queue while the connection waits indefinitely.

All immediate surfaces, including application chat and Playground, must use this path internally. The frontend server should serve assets and proxy authenticated application APIs, but it should not hold private model URLs or connect directly to vLLM.

#### Delayed or batch request

1. The gateway validates and reserves the maximum charge, then inserts an operation and one or more job rows.
2. A transactional outbox or PostgreSQL notification wakes workers. The job table remains authoritative.
3. Workers claim rows with `FOR UPDATE SKIP LOCKED`, using renewable ownership leases rather than changing all running jobs at process startup.
4. A tenant-fair scheduler admits work only from the flex budget left after the immediate SLO reserve.
5. The result is written to encrypted object storage. PostgreSQL stores status, token counts, cost, checksum, object key, and expiration.
6. The worker settles billing and marks the operation complete in one idempotent transaction.

### Admission and fairness

Enforce all of these in shared storage:

- requests per minute and input-token rate per API key;
- concurrent streams per API key and tenant;
- daily or monthly spend and token caps per tenant;
- model-wide admitted estimated work;
- maximum queued jobs and bytes per tenant; and
- IP/signup abuse limits at the edge.

Concurrency alone is not a sufficient model load signal. A 120K-token prompt and a 100-token prompt cannot consume the same admission unit. Estimate work as:

```text
estimated_work_seconds = estimated_prompt_tokens / Q_i + max_output_tokens / Q_o
```

For asynchronous fairness, begin with deficit round robin across tenants, charging each job its estimated work. Derive internal priority from the purchased service tier and deadline. Do not let users choose an unpriced integer priority from 1 to 10, because every rational user will choose 10.

### Model-cell routing and autoscaling

- Preserve the tested TP2/DP4 vLLM configuration within each cell.
- Scale out by adding identical cells. Avoid distributed inference across hosts unless model fit requires it, because a cell-local failure is easier to isolate and drain.
- Replace the SSH tunnel request path with private networking and authenticated service-to-service traffic before multi-cell launch. Keep the tunnel only as a temporary fallback.
- Keep at least two ready cells in separate failure domains for paid production. A single cell can be the pre-launch or explicitly degraded configuration.
- Autoscale on rolling prompt/output token arrival, admitted work seconds, vLLM waiting requests, KV-cache pressure, preemptions, and TTFT SLO burn. Do not autoscale on GPU utilization alone.
- Because weights and warmup make startup slow, forecast daily peaks and add capacity ahead of time. Maintain a warm spare or approved provider overflow instead of expecting cold GPUs to rescue a live spike.
- Drain cells before deployments. Stop new admissions, wait for bounded streams, cancel or migrate only delayed work, and then restart.
- Allow delayed work to consume spare capacity, but pause new flex admissions when immediate TTFT or waiting-request thresholds cross their budgets.

## Data and reliability design

### PostgreSQL

Use managed multi-AZ PostgreSQL with point-in-time recovery. Keep financial and operation state relational and transactional:

- users, companies, and API key digests;
- balances, reservations, ledger entries, and immutable price snapshots;
- operations and job state machines;
- usage metadata and an outbox; and
- fleet configuration, not high-frequency heartbeat samples.

Partition large usage and audit tables by month or day once row volume warrants it. Index the queue's claim predicate, idempotency keys, API key digests, tenant timestamps, and incomplete operations. Export analytical events to a warehouse. Keep prompts and generated content out of normal logs.

### Redis

Redis is for shared ephemeral coordination, not financial truth:

- token buckets;
- concurrency leases with TTL and heartbeat;
- short-lived API-key authorization cache with revocation versioning;
- cell health/load summaries; and
- optional queue wakeups.

A Redis outage should fail closed for new paid inference or fall back to a deliberately small emergency allowance. It must never lose billing records.

### Object storage and retention

Put large asynchronous outputs and non-streaming idempotency replay payloads in encrypted object storage with lifecycle deletion. Keep small inline results only below a strict threshold. Make retention a server-enforced field tied to an approved policy. The current `data_retention` and `jurisdiction` tags are metadata only and must not imply enforcement.

### Billing correctness

- Preserve reserve-before-dispatch and price snapshots.
- Give every usage record and dispatch attempt stable identifiers.
- Use a unique constraint so settlement and ledger debit occur once.
- Record attempt state separately from billable model usage. A retry after an unknown upstream outcome must not silently double-charge.
- Require stream usage from vLLM. Define and publish a policy for client disconnects and upstream failures after partial generation.
- Reconcile daily: sum usage costs, ledger debits, account balance deltas, upstream/model token counters, and Stripe credits. Any mismatch pages an operator and blocks invoice finalization.
- Publish billing events through a transactional outbox. Do not dual-write PostgreSQL and an event broker in the request path.

## SLOs and observability

Choose SLOs before choosing fleet size. A reasonable first paid-production set is:

| Signal | Initial objective |
|---|---|
| API availability | 99.9% monthly, excluding valid quota and abuse rejections |
| Gateway admission p95 | under 100 ms |
| Short-prompt TTFT p95 | under 2 s when admitted |
| 10K-prompt TTFT p95 | under 20 s when admitted |
| Mid-stream platform failure | under 0.5% |
| Immediate capacity rejection | under 1% in normal operation |
| Billing double debit | zero |
| Billing reconciliation mismatch | zero unresolved at invoice close |
| Flex delivery | 99% within the published window |
| Recovery point objective | under 5 minutes for financial and operation state |
| Recovery time objective | under 30 minutes for one-cell or gateway failure |

Instrument at least:

- accepted and rejected requests by tenant, key, model, and reason;
- prompt, cached prompt, and output token arrival rates over 10 seconds, 1 minute, and 15 minutes;
- active streams, estimated admitted work, queue depth, and oldest job age;
- end-to-end TTFT, inter-token latency, total latency, and disconnect rate;
- vLLM running/waiting requests, preemptions, KV-cache use, prefix-cache hit rate, and tokens/s;
- cell health, warmup state, restarts, and routing distribution;
- reservation age, settlement failures, ledger mismatches, and spend by tenant; and
- PostgreSQL lock time, transaction latency, pool saturation, Redis errors, and gateway event-loop lag.

Use structured logs with request, usage, tenant, and upstream IDs, but no prompt or generated content. Propagate traces through gateway, router, worker, model cell, and settlement.

## Failure handling

| Failure | Expected behavior |
|---|---|
| Gateway process dies during a stream | Load balancer removes it; lease expires; reservation recovery checks attempt state; no automatic paid retry after bytes were delivered |
| Model cell becomes unhealthy | Circuit breaker stops admissions, existing work drains or fails, router uses another cell |
| Entire model host fails | Remaining warm cell serves reduced capacity; flex work pauses; overflow activates; users receive bounded 429s rather than hanging |
| PostgreSQL unavailable | New paid requests fail closed; running streams finish where possible and settlement is retried from durable attempt state |
| Redis unavailable | New admissions fail closed or use a very small configured emergency limit; no billing truth is lost |
| Worker dies after claim | Ownership lease expires and another worker retries the same job idempotently |
| Client disconnects | Gateway cancels upstream generation where supported, releases capacity, and settles reported consumed tokens according to policy |
| Usage is missing from the final stream | Mark for reconciliation and do not guess a customer charge silently |
| Traffic or signup abuse | Layered edge, key, tenant, token, spend, and queue limits contain cost |
| Deployment is bad | Readiness blocks traffic, model cells roll one at a time, database migrations are backward-compatible, rollback does not restore an old database snapshot over new writes |

That final point differs from the current SQLite deployment rollback. Once horizontally deployed, database rollback means forward-compatible corrective migrations, not restoring a copied database file.

## Phased rollout

### Phase 0: measure and protect, before more GPUs

- Add token-arrival, TTFT, stream duration, queue age, rejection, disconnect, and per-tenant spend dashboards.
- Enforce per-key and per-tenant RPM, token-rate, concurrency, queue, and spend limits.
- Establish an explicit subsidy and signup-credit budget.
- Build a production-shaped load corpus from privacy-safe token-length distributions.
- Decide the pricing, SLO, retention, jurisdiction, and partial-stream billing policies.

**Exit gate:** seven days of representative traffic or a signed workload forecast, plus a mixed load test that can translate arrival tokens/s into fleet count.

### Phase 1: make the control plane horizontally safe

- Migrate SQLite to managed PostgreSQL and update migrations/deployment for online, backward-compatible operation.
- Convert upstream calls and streaming to a shared async HTTP client and connection pool.
- Move shared admission to Redis with atomic leases.
- Split queue workers from API startup and add leased `SKIP LOCKED` claims.
- Move large outputs to object storage.
- Run at least three gateway replicas behind a load balancer.
- Add liveness, readiness, and dependency/capacity health endpoints.

**Exit gate:** representative load passes at 2x forecast peak with 30% capacity headroom; killing any gateway causes no duplicate debit or operation loss.

### Phase 2: remove inference single points of failure

- Bring up a second identical DeepSeek cell in a separate failure domain.
- Add load-aware cell routing, draining, health probes, and circuit breakers.
- Replace the production SSH tunnel with private authenticated networking.
- Add a tested warm burst cell or compatible managed overflow path.
- Run cell-failure and network-partition drills.

**Exit gate:** the system meets the paid SLO during one-cell loss at forecast normal load and degrades with bounded 429s at forecast peak.

### Two-node onboarding checklist for the next operator session

When SSH access to the two new 8xH100 nodes is available:

1. Verify the audited access path, private IPs, hostnames, Ubuntu/CUDA/driver versions, all eight H100s, disk capacity, and clock synchronization on both nodes.
2. Install the `inference` service user, model/cache directories, container/runtime prerequisites, `ops/deepseek-cell.service`, and a secret-managed copy of `ops/multi-cell.env.example`.
3. Assign unique cell IDs and private endpoints, provision unique vLLM API credentials, and keep the measured TP2/DP4, expert-parallel, FP8 KV-cache, prefix-cache, and DSpark settings unless a new benchmark explicitly approves a change. vLLM 0.25.0 must not receive the rejected concurrent partial-prefill flags.
4. Start one new cell at a time. Verify all GPUs are visible, systemd stays healthy, the expected model appears at `/v1/models`, a short non-streaming completion works, and a streaming completion reports usage.
5. Run `ops/load_test_inference.py` directly against each private cell with low concurrency, then the retained prompt and output profiles. Compare errors, TTFT, latency, tokens/s, memory, and preemptions with the accepted node.
6. Populate `API_MODEL_CELLS_JSON` with all three private cells, their public and upstream model IDs, credentials, weights, and `max_concurrent` values. Keep `RUNTIME_REPLICA_COUNT=3` and Redis admission enabled before starting multiple API replicas.
7. Configure managed PostgreSQL, Redis, and S3-compatible result storage, run `alembic upgrade head` once, then launch the migration, API, edge, and queue-worker services from `ops/control-plane.compose.yaml` or the production orchestrator equivalent.
8. Exercise authenticated developer streaming and non-streaming requests, Playground, product chat, one queued job, one queued batch, encrypted result retrieval, metrics authentication, billing settlement, idempotent replay, and reconciliation through the real edge.
9. Run a gradual three-cell canary, then drain and stop one cell. Confirm new work moves to the remaining cells, existing streams finish, no capacity lease exceeds a cell limit, no duplicate queue execution or debit occurs, and readiness/alerts change as expected.
10. Do not open 20,000-user traffic until the mixed-load, failure, billing, and rollback gates below pass with observed production-like token distributions.

### Phase 3: launch 20,000-user capacity gradually

Use staged traffic gates such as 1%, 5%, 20%, 50%, and 100%. At each gate, hold long enough to observe a full daily peak. Stop automatically on SLO burn, billing mismatch, sustained rejection, queue deadline risk, or budget overrun.

Scale cell count from measured peak work:

```text
required_cells = ceil(p99_rolling_work_arrival_seconds_per_second / 0.70) + failure_spare
```

Do not pre-commit to the base-case five cells unless traffic measurements support the base assumptions. A hybrid warm-minimum plus burst strategy will usually be cheaper during an uncertain launch.

### Phase 4: add complexity only from evidence

Add a broker such as SQS, Pub/Sub, or Kafka only when PostgreSQL queue contention, fan-out, replay, or independent consumers become measured problems. Add multi-region or jurisdiction-specific pools only for latency or contractual requirements. Add multi-cloud capacity automation only after the primary fleet and overflow path are operationally mature.

## Acceptance test plan

### Current validation status

The repository's real production validation command, `./ops/validate-production`, passed on 2026-08-26 after the scaling implementation. It built the production frontend, passed **25 frontend test files and 138 frontend tests**, passed **287 backend tests**, and passed lint and formatting checks across **106 Python files**. Two regressions found by this workflow were fixed before the final pass: the Vite app proxy test still expected direct model access after inference authority moved to the backend, and developer API fakes still bypassed the new shared runtime. The corrected tests now exercise the implemented boundary.

The following representative acceptance evidence was exercised through the project's public interfaces and integration boundaries with deterministic upstreams:

| Surface or boundary | Observed behavior |
|---|---|
| Node/Vite product proxy `POST /api/chat` | Authenticates against the backend and forwards the full prompt to the backend Playground completion route, not directly to a model cell |
| OpenAI-compatible `POST /v1/chat/completions` | Non-streaming and SSE streaming requests pass shared admission, preserve public model identity, meter reported usage, settle billing, and release leases |
| Per-key RPM and model capacity | The second request above a one-RPM limit receives 429; a saturated shared model lease receives 429 without reaching the upstream and triggers the configured capacity alert |
| Product chat and Playground | Authenticated requests use the shared runtime, canonical model aliases, cell metrics, and fail-closed capacity behavior |
| Queued inference | Lease reclaim, heartbeat, ownership loss, tenant fairness, shared admission, PostgreSQL claim behavior, encrypted object results, and guarded settlement paths pass |
| Readiness and health loop | Active authenticated `/models` probes open and close router circuits; `/api/v1/ready` returns unavailable when no cell is routable |
| Internal metrics | The Prometheus-compatible endpoint is bearer protected and reports admissions, rejections, streams, TTFT, latency, tokens, and per-cell state |
| Database migrations | A fresh scratch database completed `alembic upgrade head`, `downgrade base`, and a second `upgrade head`, reaching the single current head |

The dependency-light load tool was also exercised through a real local HTTP/SSE socket boundary with 12 requests at concurrency 3. It observed 12 successes, zero errors, and passed its configured RPS, p95 latency, and p95 TTFT gates. That test validates the client, streaming parser, and threshold enforcement. Its local upstream is synthetic, so its approximately 617 requests/s and 0.016-second p95 are **not** GPU capacity measurements.

For baseline routing evidence, read-only unauthenticated checks through the deployed boundary on 2026-08-25 returned HTTP 200 for the public site, product app, and application health, OpenAI-compatible HTTP 401 for the developer catalog and completion routes, HTTP 401 for prefixed Playground, queue, and application-chat routes, and HTTP 404 for their intentionally absent unprefixed forms. Those observations predate deployment of this implementation and do not validate its live dependencies.

Queue “batch” submission now expands into independently leased jobs that dedicated workers can process concurrently and fairly. It is not one fused tensor batch. vLLM still performs continuous batching among admitted sequences inside each model cell.

This evidence does **not** prove the system can serve 20,000 daily users. The repository-side architecture is implemented, but the real acceptance path is blocked until managed PostgreSQL, Redis, S3-compatible storage, private networking, representative workload distributions, and the two additional GPU cells are available. Docker Compose semantic validation was also unavailable on the implementation machine because Docker is not installed. The phased real-edge load, cell-loss, billing-reconciliation, and rollback tests below remain mandatory before launch.

The launch load test must use the real public API, real PostgreSQL and Redis, the real router, and production-like model cells. It should include:

1. the observed distribution of prompt and output lengths, not only tiny prompts;
2. at least 70% streaming requests;
3. cached and unique prefixes;
4. a realistic tenant size distribution, including one noisy tenant;
5. immediate and delayed traffic sharing the fleet;
6. a 2x burst and a 30-minute sustained peak;
7. client disconnects, timeouts, retries, and repeated idempotency keys;
8. gateway, worker, Redis, PostgreSQL-primary, tunnel/network, and model-cell failures;
9. rolling gateway and model-cell deployment; and
10. exact post-run reconciliation of requests, attempts, token usage, reservations, ledger debits, balances, and stored results.

A throughput-only benchmark is insufficient. The pass condition is the complete user and billing workflow under load and failure.

## Decisions to make now

1. What are the expected requests per user per day and p50/p95 prompt and output tokens?
2. What fraction is streaming, and what are p50/p95 stream durations?
3. What peak-to-average multiplier and geographic daily curve should be planned for?
4. Is the current DeepSeek rate an intentional subsidy? If so, what is the hard monthly budget?
5. Is exact DeepSeek V4 Flash identity required for overflow, or may requests use a compatible managed/model fallback?
6. What availability and TTFT are customers being promised?
7. Are there real data-residency contracts now, or is jurisdiction only future metadata?
8. What retention and partial-stream charging policy will be published?

Until these are answered with product decisions or production measurements, the correct infrastructure commitment is **two warm cells for availability, shared scalable control-plane foundations, and an elastic overflow path**, not a large permanent multi-cloud fleet.
