# Expanded-facts evaluation operations readiness v1

Status: locally pinned and verified. These utilities have not been deployed or run remotely.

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

## Immutable pins

The completed training evidence is now bound from independently rehashed local retrieval:

- config: `8500fad33f853f4480bc009a8cc34079d3a4e6c0e16cd2e21f9bb7d9abfcf1dd`;
- train DONE: `67788263f74a529f0074b7763c1c5d168695da89095c649603ecdaaf020da524`;
- checkpoints: exact steps 0, 128, 256, 384, and 512 from the train-DONE checkpoint map; and
- registry, preparation, independent preparation audit, smoke, training supervisor, and
  five stage-exit metadata hashes.

The evaluator is reviewed at
`eb7d24f62c372b61dca9267aa5aeaa068c2746225474bb791b0e0b3b94c523a2` and the supervisor at
`b5e52683191d912384219a88bb2fd6163e84c1ce7a4098981fda4747f060caa8`.
Their exact two-file manifest is pinned at
`d9a79e658128c45d30eb6d66d928b7465dd17eb163ea62a422ffa983e26d2128`.

## Local verification

Current draft hashes:

- supervisor: `b5e52683191d912384219a88bb2fd6163e84c1ce7a4098981fda4747f060caa8`
- deployer: `6840ebb3109ba0c6c8b4d33594582cea1ecdbaa7f75f6e1dc9308269ccd581ce`
- inspector: `6d9d0b7523fefa925dfed1033a3d6122c3c1c1e20e8823240753ee063d7ec732`
- focused tests: `d13d0c80b8a65ac86a3cfaff303a9ac74f6ca8d8e234324fe43d63597a039c84`

Local checks on 2026-10-06:

- `pytest -q test_expanded_facts_evaluation_operations_v1.py`: 28 passed;
- `ruff check` on the three utilities and focused tests: passed; and
- Pyright on the three utilities and focused tests: 0 errors, 0 warnings.

The fixtures cover unresolved-pin refusal before remote access, exact source and checkpoint
inventories, development-only phase exposure, inherited-lock enforcement, GPU 0-3 admission
without interference with GPU 4, safe incomplete receipts and log hashes, final/failure
conflicts, exact completed retrieval, real evaluator DONE gate placement, selector-product
hashes, and compilation plus local execution of the generated deployment script.
The deployer uses a three-minute deployment timeout and 15-minute CPU-preflight/development
admission timeouts instead of the predecessor retriever's 90-second limit; remote failure
text is represented only by a SHA-256 digest in local failure evidence. All remote phases run
under the pinned `runtime-v2/bin/python`, which is required by preparation admission and the
CPU tensor-verification dependencies.

## Integration stop condition

The source and external operations pins are ready for root's independent metadata audit and
live admission. Root retains ownership of deployment, CPU preflight, and development launch.
No remote action was performed while preparing this document.
