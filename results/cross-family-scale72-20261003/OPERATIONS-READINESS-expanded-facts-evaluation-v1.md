# Expanded-facts evaluation operations readiness v1

Status: local draft only. These utilities have not been frozen, deployed, or run remotely.

## Scope and contract

The draft operations target `expanded-facts-evaluation-src-v1` and
`expanded-facts-evaluation-v1` on the original host only. They expose source deployment,
CPU preflight, and one development launch. There is no final phase. The evaluator and
supervisor both refuse final evaluation, and deployment and retrieval reject conflicting
final or failed artifacts.

The development supervisor:

- requires the already-held `h100-campaign.lock` through
  `EXPANDED_FACTS_LOCK_FD` and passes the same descriptor to the evaluator;
- admits only GPUs 0-3 with at least 74,000 MiB free per GPU and ignores unrelated work
  on GPUs 4-7;
- verifies the immutable evaluation, expanded-facts training, and V10 production sources;
- reuses the producer's `load_prepared` admission and the evaluator's complete training
  verification;
- binds the single ordered training receipt with stages `registry`, `prepare`, `audit`,
  `smoke`, and `train`, including each exit receipt and terminal product;
- verifies the fixed checkpoints 0, 128, 256, 384, and 512;
- recomputes the 79 development gates from 3,840 paired rows and binds all five selector
  row and summary products; and
- preserves a failed attempt without retry or overwrite.

The deployer transfers only the evaluator, supervisor, and their manifest. It transfers no
checkpoint, private schedule, prepared data, token arrays, paired cases, training text, raw
log, or final artifact. The inspector returns byte counts and hashes for logs while a run is
incomplete. A completed transfer is restricted to the fixed 20-file development allowlist:
the source manifest, provenance, supervisor and exit receipts, development terminal and
verdict metadata, paired result rows and summary, warmup metadata, aggregate selection, and
five selector row/summary pairs. The completed paired and selector rows are authorized
evaluation outputs; the private paired-case input is excluded.

## Unresolved immutable pins

All completion-dependent values remain deliberately unresolved and fail before any remote
call:

- evaluation source manifest;
- final evaluator and evaluation-supervisor source hashes;
- training `config.json` and `train/DONE.json`;
- checkpoint hashes for steps 0, 128, 256, 384, and 512; and
- the registry, preparation, independent preparation audit, smoke, training supervisor,
  and five stage-exit proof hashes.

The current evaluator hash `15265716d09ebd225d52579ebb157ca3d19b5dabac425fca5ff4e6e598ce8a01`
is a draft review hash. It must change when the 17 training completion pins are populated.
Only after the evaluator and supervisor are reviewed with actual terminal values may the
two-file deployment manifest and external deployer/inspector pins be generated.

## Local verification

Current draft hashes:

- supervisor: `c3020d48447f944b9a5b3fd0bf64903ba7c7568f21280d3dc73ab1d974c6015d`
- deployer: `7307508480ebc976120ada1c2129411e52e3caa9f8c9cc42f361a6b8c05f67ed`
- inspector: `7c0e2c44a2539c5cbdee5ff39c26ad954798f6a05ea590db4e0ec377e6f7da60`
- focused tests: `9cdfe8c240ac4baa4323bfa04fd7d7c63dbb2aa1cec1a3f17b0e6c47a45ee1c8`

Local checks on 2026-10-05:

- `pytest -q test_expanded_facts_evaluation_operations_v1.py`: 16 passed;
- `ruff check` on the three utilities and focused tests: passed; and
- Pyright on the three utilities and focused tests: 0 errors, 0 warnings.

The fixtures cover unresolved-pin refusal before remote access, exact source and checkpoint
inventories, development-only phase exposure, inherited-lock enforcement, GPU 0-3 admission
without interference with GPU 4, safe incomplete receipts and log hashes, final/failure
conflicts, exact completed retrieval, real evaluator DONE gate placement, selector-product
hashes, and compilation plus local execution of the generated deployment script.

## Integration stop condition

This draft is ready for integrated review only. Deployment readiness requires the completed
five-stage training receipt, actual terminal hashes, a freshly pinned evaluator, a reviewed
supervisor, the exact two-file evaluation source manifest, external pin population, and a
repeat of the focused and integrated checks. No remote action is authorized by this document.
