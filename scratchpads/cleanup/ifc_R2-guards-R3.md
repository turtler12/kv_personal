# ifc_R2-guards-R3: what the guard tests need from core (R1-owned) files

The gates are in `tests/guards/`. They fail now on code that R2 owners are meant to fix. Some fixes need a config
home that R1-config did not add, so the R2 owner cannot clear the gate without one of these. Each item lists the
violations it unblocks.

## 1. Config homes for hidden constants (DECISIONS #33; hidden_constants.md section 2a)
- **`TraceData.train_cap: int`** (hidden_constants F6). R1-config handed this off.
  - Unblocks `kvt/evals/benches/core.py::TASK_TRAIN_CAP` (R2-evals).
- **A bench table** (`configs/evals/benches.toml`, hashed into the bench version; hidden_constants "BENCH"), or bench
  fields on `EvalSpec`. Unblocks these R2-evals constants:
  - `QMSUM_MAX_TOKENS`, `QMSUM_EVAL` (generation.py);
  - `LONGBENCH2_MAX_TOKENS`, `_LB2_MAX_CHARS`, `LONGHEALTH_SPLIT`, `MAX_ARTICLE_CHARS` (options.py);
  - `MATH500_N` (reasoning.py);
  - the item-sampling namespace `qwen3-kv-transfer-<spec>-v1` (`options._ns`). It is also flagged by the model-name
    gate.
- **The hf doc-source selection namespace.** Either `DocSetConfig.namespace` (hidden_constants A1) or a provenance
  field of the hf source pin.
  - Unblocks `kvt/data/sources.py::HF_NAMESPACE = "qwen3-kv-transfer-v1"` (R2-data). It is flagged by the model-name
    gate.
- **A scorer table** (`configs/scorers.toml`, hashed into the scorer version; hidden_constants S2, S12, S16, S21).
  R1-config handed this off. Unblocks these R2-score constants:
  - `WORKERS` / `RETRY_WORKERS` (deveval.py);
  - `WORKERS` / `CHUNK` (bcb.py);
  - `WORKERS` (math500.py);
  - `OUTER_TIMEOUT_S` (workers/math_verify_worker.py);
  - `MAX_TOKENS` / `ATTEMPTS` (qmsum_judge.py).

## 2. No core change needed for the rest
These violations have a home already and only need the R2 owner to act:
- `engine/padded.py LOOP_*`: use `EvalSpec.loop` / `LoopConfig` (R2-gen).
- `gen/answers.py REASK_*`: use `OpenRouterEndpoint.reask` (R2-gen).
- `pipeline/ledger.py HEARTBEAT_S` / `STALE_S`: use `PipelineConfig.heartbeat_s` / `stale_after_s` (R2-pipeline).
- `pipeline/dag.py TRACE_THINK_MARGIN`: the plan check already lives in `config/validate.py` (`TRACE_MARGIN`)
  (R2-pipeline).
- `evals/benches/generation.py LENGTH_RULE_HEAD = "<|im_start|>user\n"`: take the head from the eval model's
  ChatFormat (R2-evals; chat-token gate).

## 3. For the lead after R2
- Each R2 registry whose name differs from `tests/guards/test_guard_registries.py::EXPECTED` makes that test fail
  and print the location it found, so `EXPECTED` gets corrected. The expected names are `kvt.data.kinds:DATA_KINDS`,
  `kvt.maps.adapters:ADAPTERS`, `kvt.train.loss_terms:LOSS_TERMS`, `kvt.train.stopping:STOPPERS` and
  `kvt.pipeline.steps:STEP_KINDS`. A registry that does not exist yet is an xfail naming its owner.
- When an R2 agent renames or removes an allowlisted constant, `test_allowlist_has_no_stale_entries` fails. Prune
  `tests/guards/constants_allowlist.py` when that happens.
