# Lambda GPU0 full MATH-500 promotion

`run_lambda_math500_full_promotion.py` is the fail-closed Lambda wrapper for promoting
exactly one successful 32-row screen arm through `math500_full_promotion.py`. Bundle
preparation does not contact Lambda, use credentials, or launch GPU work.

## Fixed safety contract

- work GPU0: `GPU-34d98cf2-c687-0a14-3022-4043241b60d8`;
- protected GPU1: `GPU-0dfc30c3-f99c-3d25-a57c-53c1e6290303`;
- sole protected GPU1 compute PID: `20268`;
- checksum-pinned quiesce receipt with no mapped recovery parent or children;
- both native and mapped recovery locks absent, with no matching recovery process tree;
- exact GPU identities and protected PID checked before every mode, then rechecked with
  both recovery guards on every bounded post-harness settle poll before a report is written;
- one candidate from `formatting`, `thinking`, `generic-map`, `math-map`, or `native`;
- `1..32` chunks and `1..500` items per chunk, with conservative defaults of one
  chunk and 32 items;
- every report path is new, and an output-root execution lock prevents overlap.

The successful screen evidence path must be absolute, regular, non-symlinked, and
checksum-pinned. The wrapper validates that it is successful evidence for the selected
whole arm, copies it immutably into a content-addressed repository-local control
directory, and generates the exact single-candidate selection manifest there. Reusing
the same candidate and evidence checksum is content-idempotent. Any differing existing
control content is a clobber refusal.

`probe-load` materializes the selected full-500 prompt lock, obtains the exact recovery
plan, and invokes `--probe-load --chunk 0` for that one selected arm. It fingerprints the
result RowLog before and after and succeeds only if no row was appended. `execute`
requires that exact successful probe authorization, including candidate, evidence,
selection, plan, full-runner checksum, output root, placement, chunk bounds, receipt,
GPU0 identity, and protected GPU1 identity. After the harness returns, the wrapper waits
up to 30 seconds by default for the exact recovery process to release GPU0 CUDA memory.
Only the two transient GPU0-busy states are retried. Each poll revalidates both recovery
locks/process trees plus both GPU UUIDs and the protected PID. Override the bound only
with `--settle-timeout-seconds` and `--settle-poll-seconds`.

## Exact operator sequence

These are restart instructions only. They were not executed while preparing this change.
Run from the repository root. First compute the immutable inputs locally:

```bash
RUNNER=campaigns/qwen38_flagship_hillclimb_20261122/run_lambda_math500_full_promotion.py
FULL=campaigns/qwen38_flagship_hillclimb_20261122/math500_full_promotion.py
FULL_SHA=$(shasum -a 256 "$FULL" | awk '{print $1}')
EVIDENCE=/absolute/path/to/successful-screen-stage-evidence.json
EVIDENCE_SHA=$(shasum -a 256 "$EVIDENCE" | awk '{print $1}')

COMMON="--candidate math-map \
  --screen-evidence $EVIDENCE \
  --screen-evidence-sha256 $EVIDENCE_SHA \
  --quiesce-receipt /operator/lambda-quiesce.json \
  --quiesce-receipt-sha256 RECEIPT_SHA256 \
  --native-recovery-lock /operator/native-provider-recovery.lock \
  --mapped-recovery-lock /operator/mapped-provider-recovery.lock \
  --full-runner $FULL --full-runner-sha256 $FULL_SHA \
  --output-root /results/lambda-math500-full \
  --placement native-1x80 --max-chunks 1 --chunk-max-items 32"
```

Validate without loading a model or appending results:

```bash
python "$RUNNER" preflight $COMMON \
  --report /reports/math500-full-preflight-001.json
```

Probe the exact selected full-500 arm:

```bash
python "$RUNNER" probe-load $COMMON \
  --report /reports/math500-full-native-probe-001.json
```

Only if that fresh report has `outcome: success` and `rowlog_unchanged: true`, execute
with the identical common arguments:

```bash
python "$RUNNER" execute $COMMON \
  --probe-report /reports/math500-full-native-probe-001.json \
  --report /reports/math500-full-native-execute-001.json
```

If native probing fails, do not execute it. Use fresh report names and replace
`--placement native-1x80` with `--placement mapped-offload` for both the new probe and
its matching execute invocation.

## Exact restart and resume usage

1. Keep the existing output root, its `kvt` RowLogs, provenance, and generated full lock.
2. Obtain and checksum a fresh quiesce receipt after any campaign restart, GPU process
   change, or recovery handoff.
3. Confirm both recovery lock paths and the prior recovery process tree are absent.
4. Recompute `FULL_SHA` and `EVIDENCE_SHA`. Do not proceed if either differs from the
   intended pinned artifact.
5. Run `preflight` with a new report filename.
6. Run a fresh `probe-load` with the exact candidate, output root, placement,
   `--max-chunks`, and `--chunk-max-items` intended for the next bounded execute.
7. Run `execute` with that exact successful probe report and another new report path.
8. Repeat steps 2 through 7 for each bounded resume. Changing any authorization field
   requires a new probe.

A credential in the environment, source/evidence checksum drift, symlink, report
collision, control-file mismatch, GPU identity/PID drift, active recovery lock/process,
probe RowLog mutation, or authorization mismatch causes a fail-closed refusal.
