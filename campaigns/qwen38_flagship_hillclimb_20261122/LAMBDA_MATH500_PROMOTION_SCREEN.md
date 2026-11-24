# Lambda GPU0 MATH-500 promotion screen

`run_lambda_math500_promotion_screen.py` adapts the fixed 32-item screen and the
`838aa97` guarded H200 workflow to Lambda **without contacting or launching on the
host during bundle preparation**.

## Fixed host contract

- work GPU0: `GPU-34d98cf2-c687-0a14-3022-4043241b60d8`;
- protected GPU1: `GPU-0dfc30c3-f99c-3d25-a57c-53c1e6290303`;
- sole protected GPU1 compute PID: `20268`;
- fixed screen, source commit, model revisions, config hashes, exact 32 IDs, and
  stage order inherited from `H200_MATH500_PROMOTION_SCREEN.md`;
- one stage and at most 32 items per invocation, default 8;
- existing output root reused for RowLog-style resume, while every report path
  must be new.

Every mode requires a regular, checksum-pinned quiesce receipt with format
`qwen38-lambda-campaign-quiesce-receipt-v1`. It must certify `outcome=quiesced`,
the exact GPU UUID/PID tuple, no mapped recovery parent, and no mapped recovery
children. The runner independently rejects recovery lock paths and any live
native/mapped recovery process tree.

## Probe-first placement

Use `native-1x80` first when the immutable stage harness confirms the full GPU0
load is safe. If that probe fails, do not execute it. Create a fresh probe report
using `mapped-offload`, which tells the supplied harness to use the campaign's
existing mapped/offload mechanism. Execution accepts only a successful probe
report bound to the exact placement, receipt checksum, harness checksum, output
root, stage, item bound, source pins, GPU0 identity, and protected GPU1 identity.

The runner checks the exact two-GPU UUID set and exact protected GPU1 UUID/PID
both before and after every operation. GPU0 must have at least 80,000 MiB, meet
idle thresholds, and have no compute process before the probe or bounded stage.

## Operator sequence

The examples are restart instructions only. They were not run while preparing
this change.

```bash
RUNNER=campaigns/qwen38_flagship_hillclimb_20261122/run_lambda_math500_promotion_screen.py
COMMON="--stage formatting \
  --quiesce-receipt /operator/lambda-quiesce.json \
  --quiesce-receipt-sha256 RECEIPT_SHA256 \
  --native-recovery-lock /operator/native-provider-recovery.lock \
  --mapped-recovery-lock /operator/mapped-provider-recovery.lock \
  --harness /bundle/math500-stage-harness.py \
  --harness-sha256 HARNESS_SHA256 \
  --output-root /results/lambda-math500-screen --max-items 8"

python "$RUNNER" preflight $COMMON \
  --report /reports/formatting-preflight-001.json

python "$RUNNER" probe-load $COMMON --placement native-1x80 \
  --report /reports/formatting-native-probe-001.json
```

If and only if that probe report says `outcome: success`:

```bash
python "$RUNNER" execute $COMMON --placement native-1x80 \
  --probe-report /reports/formatting-native-probe-001.json \
  --report /reports/formatting-execute-001.json
```

If native probing is unsafe or fails, use a new report and probe the existing
offload path instead:

```bash
python "$RUNNER" probe-load $COMMON --placement mapped-offload \
  --report /reports/formatting-mapped-probe-001.json
python "$RUNNER" execute $COMMON --placement mapped-offload \
  --probe-report /reports/formatting-mapped-probe-001.json \
  --report /reports/formatting-mapped-execute-001.json
```

## Restart and resume

1. Do not delete or replace the output root or its existing RowLogs.
2. Obtain and independently checksum a new verified quiesce receipt after any
   campaign restart, GPU process change, or recovery handoff.
3. Confirm both recovery lock paths are absent and the old mapped recovery
   parent and children are gone.
4. Run `preflight` to a fresh report path.
5. Run a fresh placement probe. A prior probe is intentionally invalid if the
   receipt, placement, item bound, harness, output root, source pins, or GPU
   identity changed.
6. Execute one bounded stage with that exact probe report and another fresh
   report path. Repeating the same stage resumes through the harness and must not
   replace existing outputs.
7. For `thinking`, append `--completed-stage formatting`. For `math_map`, append
   `--completed-stage formatting --completed-stage thinking` in that order.

A report collision, source/config mutation, symlinked receipt or harness,
protected GPU1 drift, GPU0 activity, recovery process, or lock causes a
fail-closed refusal.
