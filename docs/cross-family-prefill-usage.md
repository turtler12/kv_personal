# Cross-family prefill local usage

This is the runnable local procedure for the TinyLlama-to-Qwen3 pilot described
in [the campaign record](cross-family-prefill-campaign-20260925.md). The source
and receiver stay frozen. Offline capture supplies native receiver KV targets;
the learned adapter consumes only source KV content at mapped inference time.
It removes source RoPE, aligns tokens by raw-text offsets, maps layers and KV
channels, applies receiver RoPE, and gives the receiver only the question suffix.

The final v3 run passes the frozen acceptance gates for this eight-record
synthetic recall pilot. It reached 192/192 native answers, 187/192 mapped
answers, and 191/192 wrong-source counterfactual answers; mapped inference did
not prefill the target with the original prefix. The paired native/mapped TTFT
ratio was 0.923, so this result does not establish acceleration. It also does
not establish arbitrary language transfer or a Qwen3-14B result; the 14B run
has not been executed. See the [v3 acceptance report](../results/cross-family-20260925/mps-heldout-v3/acceptance-report.md)
and its [machine-readable gates](../results/cross-family-20260925/mps-heldout-v3/acceptance.json).

The selected v8 adapter is the [step-512 checkpoint](../results/cross-family-20260925/mps-train-v8-lower-lr/best.pt),
with SHA-256
`9abcc5dec735d82cff0f226833657272daddda35acecb28b24d8164b488455ad`.
The commands below reproduce the v8 procedure in new directories. Every failed
final run must be preserved.

Run from the repository root. The output timestamp makes every directory new;
the CLI also refuses to reuse an existing output directory.

```bash
export PYTHONPATH=research
PYTHON=research/kv-transfer/.venv/bin/python
MODULE=router.research.real_kv_transfer.cross_family_prefill
SOURCE=/private/tmp/cross-family-kv-models/models--TinyLlama--TinyLlama-1.1B-Chat-v1.0/snapshots/fe8a4ea1ffedaf415f4da2f062534de366a451e6
TARGET=/Users/medha/.cache/huggingface/hub/models--Qwen--Qwen3-4B-Instruct-2507/snapshots/cdbee75f17c01a7cc42f958dc650907174af0554
RUN_TAG=$(date -u +%Y%m%dT%H%M%SZ)
CAPTURE_RUN=results/cross-family-20260925/repro-capture-${RUN_TAG}
TRAIN_RUN=results/cross-family-20260925/repro-train-v8-${RUN_TAG}
AVAILABLE_BEST=results/cross-family-20260925/mps-train-v8-lower-lr/best.pt
```

The source snapshot is currently in a temporary cache. If the operating system
clears it, restore the exact pinned path before replaying a checkpoint:

```bash
"$PYTHON" -c 'from huggingface_hub import snapshot_download; snapshot_download("TinyLlama/TinyLlama-1.1B-Chat-v1.0", revision="fe8a4ea1ffedaf415f4da2f062534de366a451e6", cache_dir="/private/tmp/cross-family-kv-models")'
```

The helper modules are intentionally separate: `cross_family_alignment.py`
aligns different tokenizations, `cross_family_training.py` packs all factual
questions for behavioral training, and `cross_family_transport.py` validates
serialized target caches. The main module records copies and hashes of these
sources in each run directory. Learned `*.pt` checkpoints and captures below
`results/cross-family-20260925/` are ignored by Git through that directory's
`.gitignore`; keep the run directory as the local evidence record.

## Reproduce capture

Capture the 1,024 training documents with the source and native receiver frozen.
This stage is intentionally BF16/SDPA and writes a large `captures.pt` artifact.

```bash
"$PYTHON" -m "$MODULE" \
  --source "$SOURCE" \
  --target "$TARGET" \
  --output "$CAPTURE_RUN" \
  --device mps \
  --attention sdpa \
  --source-attention sdpa \
  --target-dtype bfloat16 \
  --seed 20260930 \
  --records 8 \
  --train-count 1024 \
  --dev-count 128 \
  --mode capture \
  --alignment overlap
```

## Reproduce v8 training

This is the v8 configuration: FP16/eager for the frozen Qwen3 receiver,
SDPA/BF16 source execution matching capture, and all eight factual questions
batched for every document. It resumes the development-selected v7 adapter,
keeps the same 1,024 training documents, expands development to 128 cases, and
uses the newly reproduced capture bundle.

```bash
"$PYTHON" -m "$MODULE" \
  --source "$SOURCE" \
  --target "$TARGET" \
  --output "$TRAIN_RUN" \
  --device mps \
  --attention eager \
  --source-attention sdpa \
  --target-dtype float16 \
  --seed 20260930 \
  --records 8 \
  --train-count 1024 \
  --dev-count 128 \
  --test-count 48 \
  --warmup-count 4 \
  --steps 1024 \
  --eval-every 256 \
  --rank 64 \
  --ridge 0.01 \
  --lr 0.00001 \
  --mse-weight 0.05 \
  --max-new-tokens 8 \
  --mode train \
  --checkpoint results/cross-family-20260925/mps-train-v7-fp16-all-queries/best.pt \
  --capture-path "$CAPTURE_RUN/captures.pt" \
  --all-queries \
  --alignment overlap
```

Training writes periodic checkpoints, `best.pt`, development rows, and a
coverage manifest. Checkpoint selection first maximizes development accuracy,
then minimizes mean gold first-token negative log likelihood; an exact tie keeps
the earlier checkpoint. It does not make a held-out claim. Retraining is not
required to inspect or rerun evaluation with the available selected adapter:
use `$AVAILABLE_BEST` in place of `$TRAIN_RUN/best.pt` in the commands below.

## Reproduce a development checkpoint check

Use the same receiver precision and attention kernels when checking a frozen
checkpoint. Give this command another new directory.

```bash
DEV_RUN=results/cross-family-20260925/repro-dev-${RUN_TAG}
"$PYTHON" -m "$MODULE" \
  --source "$SOURCE" \
  --target "$TARGET" \
  --output "$DEV_RUN" \
  --device mps \
  --attention eager \
  --source-attention sdpa \
  --target-dtype float16 \
  --seed 20260930 \
  --records 8 \
  --dev-count 128 \
  --mode dev \
  --checkpoint "$TRAIN_RUN/best.pt" \
  --alignment overlap
```

## Reproduce the final evaluation protocol

Freeze the checkpoint and settings before this command. The final set contains
192 cases, and six prior development/final manifests are excluded at the
document level. Do not overwrite, delete, or reuse a failed final directory.
Any later experiment iteration needs another fresh seed and output path.

```bash
FINAL_RUN=results/cross-family-20260925/repro-heldout-192-${RUN_TAG}
"$PYTHON" -m "$MODULE" \
  --source "$SOURCE" \
  --target "$TARGET" \
  --output "$FINAL_RUN" \
  --device mps \
  --attention eager \
  --source-attention sdpa \
  --target-dtype float16 \
  --seed 20261021 \
  --records 8 \
  --dev-count 128 \
  --test-count 192 \
  --warmup-count 4 \
  --max-new-tokens 8 \
  --mode eval \
  --checkpoint "$TRAIN_RUN/best.pt" \
  --alignment overlap \
  --verify-transport \
  --exclude-cases results/cross-family-20260925/mps-train-v5-query-augmentation/train-cases.json \
  --exclude-cases results/cross-family-20260925/mps-train-v5-query-augmentation/dev-cases.json \
  --exclude-cases "$TRAIN_RUN/train-cases.json" \
  --exclude-cases "$TRAIN_RUN/dev-cases.json" \
  --exclude-cases results/cross-family-20260925/mps-heldout-v1/test-cases.json \
  --exclude-cases results/cross-family-20260925/mps-heldout-v2/test-cases.json
```

After the evaluation completes, produce the fail-closed acceptance artifacts:

```bash
"$PYTHON" -m router.research.real_kv_transfer.cross_family_acceptance \
  --run-dir "$FINAL_RUN"
```

The acceptance report is explicitly limited to eight-record synthetic recall.
It reports complete end-to-end timing separately and does not infer acceleration
from transfer quality. The recorded v3 result passed these gates; its report and
machine-readable output are linked above. The 0.923 paired TTFT ratio is reported
as a measurement, not an acceleration claim.

## Reuse a resident source prefix

The original mapped path repeats TinyLlama prefill for every question. When the
same document prefix serves several suffixes, prepare its source content once and
reuse it:

```python
from router.research.real_kv_transfer.cross_family_fast_pipeline import (
    mapped_prefill_from_state,
    prepare_source_prefix,
)

state = prepare_source_prefix(experiment, implementation, preprocessor, prefix,
                              overlap=True)
result = mapped_prefill_from_state(experiment, implementation, state, suffix)
```

`SourcePrefixState` contains the prepared tokenizer alignment and source content
features, not source logits or a model-specific cache wrapper. The caller owns
its lifetime. Do not mutate the content tensor while it is shared by requests.

On October 1, 2026, a balanced M2 Max MPS check used the pinned TinyLlama and
Qwen3-4B snapshots, the accepted step-512 adapter, four previously sealed v3
held-out cases, six repetitions per arm and three rotated arm orders. Aggregate
median first-forward latency was 244.42 ms for native Qwen, 256.99 ms for cold
mapped inference with warm metadata, and 94.50 ms with a resident source prefix.
The resident path was 2.59x faster than native and 2.72x faster than cold mapped
in this bounded check. All four first tokens matched gold, and resident and cold
mapped logits were bit-identical in every case.

Reproduce that comparison with:

```bash
PYTHONPATH=research "$PYTHON" research/kv-transfer/benchmark_cross_family_resident_prefix.py \
  --source "$SOURCE" \
  --target "$TARGET" \
  --checkpoint results/cross-family-20260925/mps-train-v8-lower-lr/best.pt \
  --cases results/cross-family-20260925/mps-heldout-v3/test-cases.json \
  --case-count 4 \
  --repetitions 6 \
  --output /tmp/cross-family-resident-prefix.json
```

This result demonstrates an amortized repeated-query operating point. It is not
a cold-request speedup, broad quality certification, production concurrency
result, or long-context recovery. The separate long-context evaluation still
failed its quality gates at 256, 512 and 1,024 tokens. Sparse alignment also
remains opt-in because its full MPS compatibility benchmark failed combined
numerical and latency gates. Those two negative results rule out presenting
either change as a production default.

## Fresh target-only receiver

The independent receiver verification also passed. A new Qwen-only process
loaded the 92-token cache and processed a 15-token question, then one decoding
token. It answered `blue` correctly and produced bit-identical first-token
logits (maximum difference zero). This verifies file transport between separate
processes on the same machine. See the
[comparison artifact](../results/cross-family-20260925/mps-receiver-v1/fresh-process-comparison.json)
and [independent final audit](../results/cross-family-20260925/independent-final-audit.md).

`--verify-transport` uses an excluded warmup case after final evaluation. The
producer writes `translated-cache.pt`, raw `suffix.txt`, and
`reference-first-token-logits.pt` into `FINAL_RUN`. Consume those artifacts in
a separate process that loads only the pinned receiver and tokenizer:

```bash
RECEIVER_RUN=results/cross-family-20260925/repro-receiver-${RUN_TAG}
"$PYTHON" -m router.research.real_kv_transfer.cross_family_receiver \
  --target "$TARGET" \
  --cache "$FINAL_RUN/translated-cache.pt" \
  --suffix-file "$FINAL_RUN/suffix.txt" \
  --output "$RECEIVER_RUN" \
  --device mps \
  --attention eager \
  --target-dtype float16 \
  --max-new-tokens 8
```

Require exact equality with the producer reference:

```bash
"$PYTHON" - "$FINAL_RUN/reference-first-token-logits.pt" "$RECEIVER_RUN/first-token-logits.pt" <<'PY'
import sys
import torch

producer = torch.load(sys.argv[1], map_location="cpu", weights_only=True)
receiver = torch.load(sys.argv[2], map_location="cpu", weights_only=True)
if not torch.equal(producer, receiver):
    raise SystemExit("fresh receiver logits differ from producer reference")
print("fresh receiver logits are exactly equal")
PY
```

The file embeds the exact target identity string. Because this run identifies
the receiver by its pinned local snapshot path, an independent consumer must
import it with that same `$TARGET` path, dtype, and declared layer/head geometry;
a Hub alias or a different snapshot is rejected rather than silently accepted.

## Historical replay

The current experiment script and helpers evolve as correctness checks are
added. Exact replay of an older run must use that run directory's archived
`execution-source.py`, `execution-alignment.py`, `execution-training.py`, and
`execution-transport.py`, together with its recorded config and hashes. Running
an old command through the current checkout is a new execution, not an exact
historical replay. The pinned public-source restore command above remains the
way to restore the historical TinyLlama snapshot if its temporary cache was
cleared.
