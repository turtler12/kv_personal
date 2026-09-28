# Four-model cache communication

This research harness translates native KV caches between four decoder architectures:

- `qwen3`: Qwen3-4B-Instruct-2507
- `phi3`: Phi-3.5-mini-instruct
- `olmo2`: OLMo-2-1124-7B-Instruct
- `granite`: Granite-3.3-8B-Instruct

All cache and latent channels are **uncertified** until every frozen exact-answer,
natural-text NLL, causal-control, and fresh-process transport gate passes. A completed
training run, development score, or working sender/receiver exchange does not certify
quality. The first Qwen-to-Phi development run scored 4/32 exact answers after
64 training steps, against 30/32 for native Phi, with natural-text NLL 1.448 above
native. This is a failed quality screen, not a qualifying result.

The selected V2 checkpoint scored 5/32, with NLL 1.566 above native. The subsequent
512-step V3 run failed its predeclared combined promotion screen. A real independent
receiver process reproduced the transferred cache, first logits, output tokens, and
EOS exactly, proving transport fidelity only. No route is quality-qualified.

## Adapter iterations

V1 aligns source content to target token positions before its pointwise latent map.
That loses a distinction when a source token splits into multiple target tokens.
V2 encodes raw source positions, applies sparse alignment with eight positional
geometry features, then decodes target content. It adds 147,456 FiLM parameters to
the 97,189,888-parameter Qwen-to-Phi adapter. The original models remain frozen.

`--adapter-kind position` creates v2. To warm-start from a selected v1 checkpoint,
explicitly add `--checkpoint PATH --adapter-kind position --upgrade-v1`. The initial
geometry parameters are zero, preserving the previous mapping within floating-point
tolerance. V2 checkpoints bind the geometry schema, source hashes, and parent
checkpoint. Different tokenizer counts and native RoPE conventions are retained.
No text or gold answers travel in cache messages.

V3 adds two causal latent mixer blocks with a 21-token receptive field. Use
`--checkpoint V2_PATH --adapter-kind causal --upgrade-v2 --mixer-only-steps 256`
to train only the new mixer before full-adapter refinement. It is an experimental
candidate; adding this architecture does not enable any route.

The next frozen development dataset has 512 exact-answer documents and 1,024 natural
articles for training, with 128 exact documents and 256 disjoint natural articles for
development. All 10,240 native renderings, including exact counterfactual variants,
fit the existing context limits. Final test documents have not been selected.

## Quality and source-cache causality

Protocol v2 retains the exact-answer and natural-NLL retention requirements and adds
a source-cache ablation. `zero_source` zeros origin K/V tensors before the first
translator, while preserving the original alignment geometry and decoder suffix.
The existing `zero` arm still zeros the final target cache. Both controls are
required because a mapper can derive information from structural metadata.

Every exact route/category must keep the upper confidence bound on source-zero
accuracy at or below 20%, alongside the previous controls. Natural evaluation also
requires a negative upper confidence bound for paired mapped-minus-source-zero NLL.
The familywise error budget is split across the added tests; the original quality
limits are not relaxed. Protocol v1 evidence cannot qualify a v2 route.

## Runtime and manifest

Run commands from the repository root with the research environment:

```bash
export PYTHONPATH=research
PY=research/kv-transfer/.venv/bin/python
MANIFEST=configs/kv-transfer/four-model-mesh-local.json
```

The current manifests require cryptographic model integrity. Every LM, tokenizer, and
lightweight RoPE codec load verifies its frozen `artifact_manifest` first.

## Capture and train one directed adapter

Capture the identical training and development case files for both endpoints:

```bash
$PY -m router.research.real_kv_transfer.mesh_campaign \
  --manifest "$MANIFEST" --mode capture --model qwen3 \
  --cases results/four-model-communication-20260926/data-v1/train.json \
  --output results/four-model-communication-20260926/capture-train-qwen3 \
  --device mps --dtype float16

$PY -m router.research.real_kv_transfer.mesh_campaign \
  --manifest "$MANIFEST" --mode capture --model phi3 \
  --cases results/four-model-communication-20260926/data-v1/train.json \
  --output results/four-model-communication-20260926/capture-train-phi3 \
  --device mps --dtype float16
```

Repeat those two commands with the frozen development cases and distinct output
directories, then train the directed Qwen-to-Phi adapter:

```bash
$PY -m router.research.real_kv_transfer.mesh_campaign \
  --manifest "$MANIFEST" --mode train --source qwen3 --target phi3 \
  --cases results/four-model-communication-20260926/data-v1/train.json \
  --source-capture results/four-model-communication-20260926/capture-train-qwen3 \
  --target-capture results/four-model-communication-20260926/capture-train-phi3 \
  --dev-source-capture results/four-model-communication-20260926/capture-dev-qwen3 \
  --dev-target-capture results/four-model-communication-20260926/capture-dev-phi3 \
  --output results/four-model-communication-20260926/train-qwen3-phi3 \
  --device mps --dtype float16
```

Each of the twelve directed edges needs its own selected checkpoint. Two-hop routes
use the two directed checkpoints in path order.

For larger datasets, `--target-supervision online` requires only the source train
and development captures. It reuses one frozen target teacher forward to produce
both teacher logits and the native target prefix cache during training. The mapped
receiver still forwards only the suffix during inference. This avoids storing the
target captures; it does not remove the target teacher computation during training.

```bash
$PY -m router.research.real_kv_transfer.mesh_campaign \
  --manifest "$MANIFEST" --mode train --source qwen3 --target phi3 \
  --cases results/four-model-communication-20260926/data-scale-v1/train.json \
  --source-capture results/four-model-communication-20260926/mps-capture-qwen3-train-scale-v1 \
  --dev-source-capture results/four-model-communication-20260926/mps-capture-qwen3-dev-scale-v1 \
  --target-supervision online --switch-target-supervision \
  --checkpoint results/four-model-communication-20260926/mps-qwen-phi-train-v2/best.pt \
  --adapter-kind position --steps 6144 --eval-every 1536 \
  --output results/four-model-communication-20260926/train-qwen3-phi3-online \
  --mps-memory-fraction 0.75 --mps-empty-cache-every 1 \
  --device mps --dtype float16
```

The explicit switch flag allows a capture-supervised checkpoint to warm-start an
online-supervised run and records that change in its lineage. Online mode rejects
target capture arguments. Two real Phi3 fp16 checks, one factual and one natural,
produced exactly the archived target content and teacher logits with one teacher
forward each. Source capture integrity and train/development separation remain
mandatory.

`--queries-per-prefix 8` supervises up to eight stored facts within one optimizer
update. Lookup, prose and relation cases use deterministic consecutive windows;
four visits cover all records in the 8-, 16- and 32-record datasets. Natural and
comparison cases keep one query. The default is one query per prefix visit.
Each query's answer-token CE and KL are averaged over queries, while prefix MSE
is applied once. Sequential backward passes recompute the mapped cache graph,
then gradients are clipped once and the optimizer takes one step. Online native
teacher work is repeated per query. Logs record the selected keys, losses and
actual suffix-only mapped forward traces. This experimental objective changes
supervision coverage and compute; its implementation checks do not establish
retained model quality.

On the 32 GiB local Mac, the larger run uses a 0.75 MPS allocation ceiling and
releases unused Metal buffers after every training step. The normalized cache MSE
is evaluated one layer at a time with a custom first-order backward to avoid full
normalized/squared cache intermediates. Its values and prediction gradients match
the original objective within floating-point tolerance; the changed reduction order
does not promise a bit-identical optimization trajectory. Per-step logs record elapsed
time and allocated/driver memory before and after cleanup.

## Evaluate a route

The example below uses development cases; it cannot qualify a route. Run exact-answer or natural-text evaluation with one `--checkpoint` per edge:

```bash
$PY -m router.research.real_kv_transfer.mesh_evaluation \
  --manifest "$MANIFEST" --path qwen3 phi3 \
  --checkpoint results/four-model-communication-20260926/train-qwen3-phi3/best.pt \
  --cases results/four-model-communication-20260926/data-v1/dev-exact.json \
  --kind exact \
  --output results/four-model-communication-20260926/eval-qwen3-phi3-exact \
  --device mps --dtype float16
```

Use `--kind natural` with the frozen WikiText case file for NLL evaluation. Add
`--transport-proof-case PATH` with an exact case excluded from all quality rows to
run the independent receiver-process proof. Two-hop example syntax is:

```bash
--path qwen3 olmo2 granite --checkpoint qwen3-olmo2.pt --checkpoint olmo2-granite.pt
```

The evaluator streams rows per case and writes `DONE.json` only after the requested
run completes. `FAILED.json` marks interrupted or invalid runs.

## Source-only sender and independent receiver

The sender case is a JSON object containing only `instruction`, `document`, and
`question`. The sender loads the source LM only. It renders all four tokenizers,
uses lightweight codecs for non-source architectures, translates the cache, and
writes a native cache message with text-free structural metadata plus separate
target suffix IDs. Alignment metadata retains token spans and positions, so the
source-cache causal controls keep that metadata fixed when ablating source tensors:

```bash
$PY -m router.research.real_kv_transfer.mesh_sender \
  --manifest "$MANIFEST" --path qwen3 phi3 \
  --checkpoint results/four-model-communication-20260926/train-qwen3-phi3/best.pt \
  --case results/four-model-communication-20260926/request-v1.json \
  --output results/four-model-communication-20260926/send-qwen3-phi3 \
  --device mps --dtype float16 --research
```

After the sender process exits, run the receiver. It loads only the final target LM
and decodes directly from the transported native `DynamicCache`:

```bash
$PY -m router.research.real_kv_transfer.mesh_receiver \
  --manifest "$MANIFEST" \
  --message results/four-model-communication-20260926/send-qwen3-phi3/cache-message.pt \
  --request results/four-model-communication-20260926/send-qwen3-phi3/receiver-request.json \
  --output results/four-model-communication-20260926/receive-qwen3-phi3 \
  --device mps --dtype float16 --research
```

The receiver verifies model identity, artifact integrity, context limits, cache hash,
cache-aware forward traces, and the absence of target prefix forwarding. These checks
prove transport fidelity and execution provenance; they do not prove retained model
quality.

A real standalone Qwen3-to-Phi3 CLI check used three separate processes: one sender
and two fresh receivers. Both receivers loaded identical cache bytes and produced
identical first logits, tokens, and EOS behavior. Their first forward contained
40 suffix tokens against a 205-token cache, with zero prefix tokens forwarded.
The answer was incorrect (`olive` versus `peach`), so this is transport evidence
only. See `results/four-model-communication-20260926/sender-receiver-cli-v1-result.json`.
