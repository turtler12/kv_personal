# One-H200 exact mapped LongBench2 recovery bundle

Created for offline transfer and execution in an isolated scratch checkout. This bundle does not contain credentials, does not contact remote services, and was not used to load a model or execute recovery.

## Fixed contract

- Required code pin: `96cbff08e0032b2264e8892048e6ca55e8e62ab0`, or a descendant checkout.
- Canonical result key: `640dc53e1d51a76b`.
- One visible H200 only, validated by exact UUID, idle memory/utilization thresholds, and no compute PIDs.
- Full-GPU mapped placement is fixed to source `cuda:0` and receiver `cuda:0`.
- Receiver CPU offload is not exposed.
- The explicit JSON ID array must be nonempty, unique, present in the schema-v2 item lock, and in canonical lock order.
- Exactly one declared `/usr/local/bin/python /usr/local/bin/jupyter-lab ...` supervisor is allowed. Its PID and complete argv are read from a strict protected-check JSON file and revalidated before and after child execution. Any ipykernel, any other Jupyter process, a dead PID, or argv drift causes a fail-closed refusal.
- Explicit IDs are filtered against exact pre-existing `ID|first` RowLog RIDs before `--missing-id` arguments are built. The remaining IDs retain canonical item-lock order.
- Remaining IDs are partitioned with `--chunk-max-items` (default 16, hard maximum 32). Repeating `--chunk 0` advances through bounded canonical batches because completed first-pass IDs are removed on every invocation. Probe-load and execute reject a selected chunk that does not exist.
- A nonblocking `flock` protects the recovery item set.
- Output hot/durable roots must be isolated from every declared source root.
- The result must be under isolated `KVT_HOT` and have filename `640dc53e1d51a76b.jsonl`.
- Reports are create-only. Existing reports are never overwritten.
- RowLog state is hashed before and after. Existing RIDs may not disappear, and only the selected chunk's `ID|first` rows may be added. Any row outside that exact delta fails closed.
- `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1` are forced for probe and execution.

## Files

- `runner.py`: guarded preflight, probe-load, and execute launcher.
- `test_runner.py`: CPU-only unit tests. These do not invoke recovery.
- `ordered-ids.example.json`: replace with the authoritative ordered ID list.
- `SHA256SUMS`: integrity manifest. Regenerate only after intentional edits.

## Prepare the isolated roots

Populate the isolated hot/durable roots from point-in-time local copies before using this runner. Do not point either output root at an active root. Declare every source copy with a separate `--source-root` argument. The pipeline and step must resolve the canonical result path inside the supplied isolated hot root.

The result path passed to `--result` must equal the path resolved by the selected `EvalBody`. This is also enforced by the underlying `exact_id_recovery` implementation before model loading.

Create the protected-check file locally from the known supervisor PID. The file must contain exactly `pid` and `argv`; argv must exactly match the NUL-delimited `/proc/<pid>/cmdline` value and begin with the fixed paths below. Do not hand-normalize, split, or reconstruct the command line.

```bash
SUPERVISOR_PID='<known supervisor PID>'
PROTECTED_CHECK=/isolated/recovery/protected-supervisor.json
python - "$SUPERVISOR_PID" "$PROTECTED_CHECK" <<'PY'
import json, pathlib, sys
pid = int(sys.argv[1])
argv = pathlib.Path(f"/proc/{pid}/cmdline").read_bytes().rstrip(b"\0").split(b"\0")
pathlib.Path(sys.argv[2]).write_text(json.dumps({"pid": pid, "argv": [x.decode() for x in argv]}, indent=2) + "\n")
PY
```

## Commands

Set shell variables locally. The commands below are examples only and are intentionally incomplete.

```bash
BUNDLE=/path/to/h200-longbench2-exact-20261124
REPO=/path/to/pinned-or-descendant-checkout
HOT=/isolated/recovery/hot
DURABLE=/isolated/recovery/durable
RESULT="$HOT/results/<eval>/<mapped-arm>/640dc53e1d51a76b.jsonl"
COMMON=(
  --repo "$REPO"
  --pipeline "$REPO/configs/pipelines/<isolated-pipeline>.toml"
  --step-key '<exact EvalBody step key>'
  --eval-id '<exact LongBench2 eval id>'
  --item-lock '/local/read-only/item-lock.json'
  --ids "$BUNDLE/ordered-ids.json"
  --source-root '/local/read-only/source-root'
  --hot-root "$HOT"
  --durable-root "$DURABLE"
  --result "$RESULT"
  --gpu-uuid 'GPU-...'
  --protected-check "$PROTECTED_CHECK"
  --chunk-max-items 16
  --lock-file "$HOT/_locks/longbench2-640dc53e1d51a76b.lock"
)
```

Read-only preflight. It checks the GPU but does not load a model:

```bash
python "$BUNDLE/runner.py" preflight "${COMMON[@]}" \
  --report "$HOT/reports/preflight.json"
```

Probe-load. It loads and releases the selected chunk without opening a RowLog:

```bash
python "$BUNDLE/runner.py" probe-load "${COMMON[@]}" --chunk 0 \
  --report "$HOT/reports/probe-load.json"
```

Execute exactly the explicit ordered ID list:

```bash
python "$BUNDLE/runner.py" execute "${COMMON[@]}" --chunk 0 --shard 0 --n-shards 1 \
  --report "$HOT/reports/execute.json"
```

Use a fresh report path for every attempt. For bounded continuation, repeat `--chunk 0`: each invocation removes already-completed `ID|first` rows before rebuilding `--missing-id`, then selects the next bounded canonical batch. A nonzero existing `--chunk` may still be selected explicitly. Retain the same `--chunk-max-items` value across invocations.

## Verification

From the bundle directory:

```bash
shasum -a 256 -c SHA256SUMS
PYTHONPATH=. pytest -q test_runner.py
python -m py_compile runner.py test_runner.py
```

The tests and compilation are CPU-only. Do not run `probe-load` or `execute` during bundle verification.
