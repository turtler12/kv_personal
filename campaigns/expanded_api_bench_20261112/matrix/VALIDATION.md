# Validation record

Date: 2026-11-12

No benchmark generation or paid scoring was launched.

## Passed

- Parsed `matrix.toml` and `providers.toml` with Python `tomllib`.
- `python -m kvt.config.validate` completed successfully.
- `python -m kvt list evals` confirmed all ten requested eval families are registered with the documented modes.
- Pair resolution succeeded for `qwen3.5-4b__qwen3.8-27b` and `glm4.7-flash__glm5.3`.
- `git diff --check` passed for this directory.
- Created artifacts are confined to `campaigns/expanded_api_bench_20261112/matrix/`.
- A read-only `GET http://127.0.0.1:24110/health` on 2026-11-12 returned ready model
  `qwen3.8-27b-prefill`, source `Qwen/Qwen3.5-4B`, receiver `Qwen/Qwen3.8-27B`, mapped prefill enabled,
  map `task_quality`, map digest `3b5ecb09a147fd9b`, 32,768 max context tokens, 1,024 max completion
  tokens, and a 256-token native tail. No completion request was made during this correction.

## Planning checks attempted

The following read-only planning commands were attempted:

```bash
python -m kvt run configs/pipelines/reason4-qwen3.5-4b-q38.toml --plan
python -m kvt run configs/pipelines/reason4-glm.toml --plan
```

Both stopped before producing a plan because:

1. `KVT_HOT` was not set, so token-table restore was skipped.
2. The local macOS Python process aborted with duplicate `libomp.dylib` initialization (`OMP Error #15`, exit 134).

No unsafe `KMP_DUPLICATE_LIB_OK` workaround was used. Re-run planning in the repository's supported environment after sourcing `scripts/env.sh` and fixing the duplicate OpenMP runtime linkage.

## Launch blockers

1. HellaSwag and PIQA require continuation logprobs, unavailable from the documented chat-only mapped services.
2. BAMBOO has 84 configured rows, so N=100 is impossible without changing the benchmark population.
3. Reason benchmarks interpret `screen_n` per bucket, making a total N=100 impossible without consumable frozen-manifest support or runner changes.
4. Generic mapped Qwen caps completion tokens at 1,024 and total context at 32,768. Reason benchmarks remain blocked;
   ContractNLI, BAMBOO, LongHealth, and QMSum need explicitly frozen compatible slices.
5. Generic mapped Qwen is thinking-off and serialized. Existing thinking-on eval specs require campaign-specific request
   overrides and scorer validation rather than being treated as protocol-identical.
6. QMSum requires a paid pinned OpenRouter judge and the frozen `qmsum-keyfacts` data pin.
7. BCB requires its pinned scorer environment and execution state directory.
8. OpenRouter model pins and providers are repository-pinned, but live availability and current pricing must be probed immediately before launch.

## Correction applied

The earlier tau2 service identity was removed from campaign provider defaults. This matrix now pins the generic mapped
Qwen service model `qwen3.8-27b-prefill` at the validated local tunnel and records its health/provenance requirements.
No runner source file was edited. `matrix.toml` contains campaign-level request defaults only.
