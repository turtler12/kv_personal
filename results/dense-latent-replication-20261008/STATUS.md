# Replication status

The independent implementation is complete and the full six-direction training
campaign is running. Scientific answer-quality results are **pending**. The
engineering tests establish execution and gradient correctness, not reproduction
of the paper's accuracy or arbitrary multi-hop subprompt routing.

The first scientific 8B→4B run has passed 1,000 reconstruction updates and saved
a checkpoint that was successfully loaded and verified on CPU, including finite
adapter weights, optimizer state and matching provenance. Development cache MSE
fell from 6.7373 to 0.7578. This is a cache-reconstruction result; it does not yet
establish generation accuracy.

Verified on the H100 host:

- 68 tests passed, including actual Transformers integration and CUDA dtype tests.
- All six directed Qwen3 4B/8B/14B pairs completed a separate public-data smoke:
  four reconstruction updates, two generation updates, twelve evaluation rows
  across six tasks, native cache controls, and wrong-cache controls per pair.
- The largest pair, 8B→14B, passed forward/backward at 1,024 source tokens and
  3,200 receiver tokens with resident AdamW-state buffers. Peak allocated memory
  was 63,300,708,352 bytes (about 59 GiB) after activation checkpointing.
- The final training data contains 30,000 unique reconstruction examples,
  256 reconstruction development examples, 10,142 Phase-II training examples,
  and 192 Phase-II development examples. Exact training-question overlap with
  development/evaluation is zero under the recorded normalization.
- All six benchmark files are pinned and hashed. MMLU-Redux retains all 5,700
  rows in data; 80 annotated ambiguous rows are excluded from single-choice
  accuracy, leaving 10,384 scorable examples across the six benchmarks.

The scientific run uses fresh adapters and the paper's 30,000 + 2,000 update
counts for every direction. It runs sequentially on the leased H100 GPU3 at
`ubuntu@209.20.157.40`. Its supervisor PID is `3059411` and its remote output is:

```text
/home/ubuntu/dense-latent-replication-20261008/campaign-full-v001
```

Immutable inputs are `source-v006`, `data-v004`, and `models-scientific.json`
under the same remote root. The 8B checkpoint has an independent persistent copy
whose five weight shards were checked against the original HF blob SHA256s.

The campaign records progress per pair, saves a resumable checkpoint every
1,000 updates, and writes raw evaluation answers, scores and measured latency.
It stops on a failure instead of silently changing the protocol. Each pair has
a 72-hour execution bound. `launch_full.sh` records the actual command and
requires the engineering/data/model gates before launch; passing `--resume`
requires the same immutable inputs and protocol.

Batch size 1, optimizer settings, prompts, sequence caps and the bounded symbolic
answer grader are documented independent choices because the paper omits some
details and its implementation was unavailable. Numerical parity with its
reported results has not been established.

Local evidence is in `VERIFICATION.json`, `evidence-v002`, `evidence-v004`, and
`evidence-campaign`, plus `evidence-scientific`. These are snapshots; the remote per-pair `progress.json` is
the current execution record.
