# OPT-12 raw H200 evidence

These files were copied unchanged from `/opt` on the production H200 used for
the acceptance runs.

| File | Purpose | Key result |
|---|---|---|
| `cpu-threads1-chat-200.json` | Primary 200-pair chat gate | exact outputs, +2.51% p50, improved p95 |
| `cpu-threads1-chat-200-repeat.json` | Independent 200-pair chat repeat | exact outputs, +2.08% p50, improved p95 |
| `cpu-threads1-long.json` | 30-pair long-prefix support gate | exact outputs, -0.10% p50 |
| `cpu-threads1-decode128.json` | 10-pair 128-token decode support gate | exact outputs, +3.37% p50 |
| `simple-prompt-threads-ab.json` | Separate 200-pair simple-prompt A/B | exact outputs, +1.29% p50, p95 essentially neutral |

All five documents are valid JSON and record `all_equal: true`. The four main
paired files use `baseline` and `candidate`; the simple-prompt file uses
`default` and `threads1`.

The promoted production process was PID `29825`. A live read of
`/proc/29825/environ` confirmed:

```text
OMP_NUM_THREADS=1
MKL_NUM_THREADS=1
OPENBLAS_NUM_THREADS=1
NUMEXPR_NUM_THREADS=1
```

The environment check is documented here rather than added as a generated raw
artifact because the requested raw evidence set consists of the five source
JSON files above.
