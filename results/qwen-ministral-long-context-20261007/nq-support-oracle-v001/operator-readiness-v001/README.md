# Support-oracle CPU preparation operator

`operate_oracle_cpu_lily.py` packages and supervises only CPU token preparation.
No model weight loader or GPU stage exists. The immutable target directory is
`/home/ubuntu/qwen-ministral-long-context-20261007/nq-support-oracle-cpu-v001-deployment-v001`.

The payload binds the original support-oracle transformation, exact v002 prompt,
reviewed native deployment and original binding. Source and target tokenizers load
from certified local snapshots after asset verification. Excerpt and query token
streams use original offset encoding and ChatProtocol framing. Component lengths
and document/query/prefix/suffix ID hashes are recorded for both tokenizers.
Only upper bounds apply: source total with 256-token reserve <=40960; target total
with reserve <=original budget. Original budget labels are provenance only.

Every one of the fixed 48 cases has an attempt record. Derived cases and adapter
fixtures are saved before token checks; token receipts and actual lengths survive
resource-check failures. Preparation fails if any case fails. Gold adapter fixtures
never enter tokenized queries. These gold-assisted excerpts are nonpromotable:
no training, benchmark adoption, headroom, FINAL, or transfer-success eligibility.

## CLI

- `package --campaign PATH --output NEW_ARCHIVE`
- `install --archive PATH --archive-sha256 SHA --deployment-sha256 SHA`
- `admit --deployment-sha256 SHA --attempt nq-support-oracle-v001-lily-cpu-preflight-UNIQUE`

`admit` is for the root-owned remote transport only. It writes one persistent
launch intent, refuses duplicates, and starts the pinned existing supervisor with
600-second / 8-GiB process-group limits and CUDA hidden. It does not queue or retry.
Internal `_worker` and `_supervise` commands implement that CPU-only path.

Successful evidence is under `ATTEMPT/result/preparation/`: `preparation.json`,
`cases/`, `fixtures/`, and `tokens/`. Completion also requires both the worker
receipt and supervisor status to report success. The worker receipt binds the
preparation manifest SHA. Original inputs remain unchanged and hash referenced.

## Local validation

28 tests passed, including all 48 exact transformations and 187/243 adapter
round trips with deliberately fake CPU tokenizers, all-case failure retention,
resource/scope/hash guards, persistent intent, CUDA guards, and extracted CLI
bootstrap. Real tokenizer lengths remain unmeasured until the remote CPU run.
Ruff, compilation, and diff checks passed. No remote actions or model work ran.
