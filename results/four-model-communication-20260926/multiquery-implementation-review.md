# Multi-query implementation review

## Verdict

No implementation blocker remains for the bounded multi-query execution probe. This review is bound to:

- `research/router/research/real_kv_transfer/mesh_campaign.py`: `603190a237ee9040e7541bbd1222a3b02b55486579083b1743c36f0426d80c47`
- `research/tests/real_kv_transfer/test_mesh_campaign.py`: `07635bf6ec45fd30bda45f47621b5682763a5ef43c86aa5bda008d23f00f46e0`

The review compared the implementation with the archived single-query source at `mps-qwen-phi-train-scale-v1-memory1/execution-mesh_campaign.py`. It was read-only and did not run a model or GPU workload.

## Findings

1. **The objective is normalized as intended.** Each query contributes `(CE + kl_weight * KL) / query_count`; prefix-cache MSE is added once on query zero without division. With one query, the expression is exactly the archived `CE + kl_weight * KL + mse_weight * MSE` objective. The tests compare accumulated micro-query gradients and a single AdamW update with a joint reference objective.

2. **Prefix MSE is computed once.** The first query is required to supply the target cache, and later queries are required not to. The implementation fails if this invariant is violated. Captured or online native target content is used for query-zero MSE only.

3. **Native target content is released before later mapped graphs.** Immediately after the first backward pass, both `query_target` and `captured_target` aliases are cleared. A weak-reference regression test proves that the tensor can be collected once the caller's external reference is removed. Online target content from later teacher calls is cleared before the mapped graph is constructed.

4. **Mapped cache use is checked on every training query.** The actual trace from the mapped receiver forward must show a present cache of the frozen prefix length, the expected suffix input length, zero forwarded prefix tokens, and both native-prefix flags false. That trace is stored in each query metric. These checks fail closed during training.

5. **There is one clipped optimizer update per prefix visit.** The adapter graph is recomputed and backpropagated separately for each query. Gradient clipping runs once after all query backward passes, followed by one optimizer step. This bounds retained graph memory while preserving the equal-query accumulated gradient.

6. **The default remains one query.** `--queries-per-prefix` defaults to `1`, and `training_query` delegates to the new selector with count one, retaining the prior visit schedule. Invalid nonpositive values are rejected. Exact fact cases receive deterministic windows capped by record count; natural and comparison cases retain their single available training query, with the realized count recorded.

7. **Provenance is explicit.** Checkpoint provenance records the objective schema, requested query count, equal-query reduction, one MSE application, mapped-graph recomputation, and online-teacher repetition. A change from the parent checkpoint's query count is recorded.

## Fresh verification

- `PYTHONPATH=research research/kv-transfer/.venv/bin/pytest -q research/tests/real_kv_transfer/test_mesh_campaign.py` -> `23 passed in 2.62s`
- `research/kv-transfer/.venv/bin/ruff check research/router/research/real_kv_transfer/mesh_campaign.py research/tests/real_kv_transfer/test_mesh_campaign.py` -> clean
- `research/kv-transfer/.venv/bin/pyright research/router/research/real_kv_transfer/mesh_campaign.py research/tests/real_kv_transfer/test_mesh_campaign.py` -> `0 errors, 0 warnings`

The probe verifier also independently recomputes the logged loss identity, expected query schedule and count, finite metrics, and every recorded mapped suffix-only trace. It treats probe quality outcomes as non-promotional.

## Limits

This establishes implementation consistency and focused CPU test coverage. It does not establish MPS memory headroom, convergence, cache-transfer quality, or checkpoint promotion eligibility; those require the bounded execution probe and the separately governed full experiment. The target-release helper depends on its reviewed placement after query-zero MSE backward, which the current call site satisfies. There is no end-to-end CPU test of the full `train_adapter` loop, so the execution probe remains the appropriate integration check.
