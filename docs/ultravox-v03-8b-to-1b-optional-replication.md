# Optional Ultravox v0.3 8B to 1B replication

This is a **development-only, optional Pair B** replication of the existing Pair A
Ultravox v0.5 Llama 3.1 8B to Llama 3.2 1B capture, normalized-depth ridge, and
zero-initialized residual pipeline. It must not delay or replace Pair A. Nothing in
this guide authorizes reading a prospective/final split.

## Audit and frozen identities

Repository audit found these v0.5 assumptions in the prior implementation:

- `capture_ultravox_{8b,1b}.py` fixed patched paths, wrapper/backbone revisions,
  result roots, logical `cuda:0`, and 32-layer/16-layer cache handling.
- `fit_evaluate_ultravox_8b_to_1b_ridge.py` fixed the same paths and pins, layer
  counts 32 and 16, normalized-depth denominators 31 and 15, and the 1B decoder.
- `train_ultravox_8b_to_1b_residual.py` fixed mapper pins, 32-source/16-target
  geometry, `patched-1b`, v0.5 checkpoint metadata, and development indices
  0-319/320-383. Its actual-greedy validation, zero-init identity, objective,
  promotion bounds, and final-index prohibition were already appropriate.
- All three paths assumed compatible tokenizer IDs from matching prefix lengths
  and the boundary token. They did not preserve every prefix token ID or bind a
  local patched directory to immutable wrapper/backbone snapshots.

The new registry keeps `v05` and all historical paths/hyperparameter defaults as
its default. `v03` is the only optional selection.

| Role | Wrapper pin | Runtime backbone pin | Tokenizer pin | Llama KV geometry |
| --- | --- | --- | --- | --- |
| v0.3 source | `fixie-ai/ultravox-v0_3@7c5f93965ed2174c853e253c415ddecedef87cc6` | integrated weights descended from `meta-llama/Meta-Llama-3.1-8B-Instruct@0e9e39f249a16976918f6564b8830bc894c89659` | wrapper revision | 32 layers, 32 query heads, 8 KV heads, hidden 4096, head dim 128 |
| v0.3 target | `fixie-ai/ultravox-v0_3-llama-3_2-1b@48a127493886df1e54c17d612650ae383a6357f6` | `meta-llama/Llama-3.2-1B-Instruct@9213176726f574b556790deb65791e0c5aa438b6` | wrapper revision | 16 layers, 32 query heads, 8 KV heads, hidden 2048, head dim 64 |

Both use base vocabulary size 128,256 and `<|audio|>` ID 128,256. The 8B v0.3
wrapper stores the complete language model and declares `text_model_id: null`.
The 1B wrapper stores about 29M adapter/audio parameters and declares the external
Meta backbone. Consequently the target must be materialized with an exact local
backbone. A moving `main`, an unpinned nested model ID, a mismatched tokenizer,
wrong runtime geometry, wrong cache geometry, cross-pair mapper, or unequal source
and target prefix token IDs now aborts before fitting/evaluation.

Pin evidence was audited from the Hugging Face model API and `config.json` at the
commits above on 2026-08-31. The Meta repositories are gated. Their API commits
were visible, but this CPU-only preparation did not download or load any model.

## Mandatory Pair B gates

Do not proceed unless Pair A is complete and frozen, both H100s are available, and
at least three hours remain. Set all gates in the same shell. Every Pair B entry
point checks them before touching model or data paths.

```bash
export ULTRAVOX_PAIR=v03
export ULTRAVOX_ENABLE_OPTIONAL_PAIR_B=1
export ULTRAVOX_PAIR_A_COMPLETE=1       # only after inspecting Pair A completion evidence
export ULTRAVOX_PAIR_B_REMAINING_MINUTES=180  # replace with honest remaining whole minutes
```

If any value is missing, false, nonnumeric, or below 180, Pair B fails closed.

## Exact two-H100 deployment

Run these commands only on the designated two-H100 host. They intentionally do
not modify a live campaign driver.

```bash
cd ~/kv_cache/research/kv-transfer
export PYTHONPATH=..
export HF_HUB_DISABLE_TELEMETRY=1
export TOKENIZERS_PARALLELISM=false
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
# Require exactly the designated GPUs 0 and 1, each reported as NVIDIA H100 80GB.
nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name --format=csv,noheader
# Stop here unless campaign policy says both GPUs are available.
```

Use the already validated campaign environment (`transformers==4.48.2`,
`peft==0.11.1`) and record a package inventory before execution. The source and
target configs were originally serialized by Transformers 4.43.2 and 4.44.0,
respectively, so the first load remains an explicit runtime-compatibility preflight.
Do not silently change packages after that preflight.

After accepting the Meta Llama 3.2 license and exporting an authorized `HF_TOKEN`,
fetch only the immutable revisions:

```bash
python - <<'PY'
from huggingface_hub import snapshot_download
pins = (
    ("fixie-ai/ultravox-v0_3", "7c5f93965ed2174c853e253c415ddecedef87cc6"),
    ("fixie-ai/ultravox-v0_3-llama-3_2-1b", "48a127493886df1e54c17d612650ae383a6357f6"),
    ("meta-llama/Llama-3.2-1B-Instruct", "9213176726f574b556790deb65791e0c5aa438b6"),
)
for model_id, revision in pins:
    path = snapshot_download(model_id, revision=revision, token=True)
    assert path.endswith(revision), (model_id, path)
    print(model_id, path)
PY
```

Bind the resulting immutable paths and build the 1B local wrapper without editing
the cached snapshot:

```bash
export V03_ROOT=~/ultravox_campaign/v03
export V03_8B=~/.cache/huggingface/hub/models--fixie-ai--ultravox-v0_3/snapshots/7c5f93965ed2174c853e253c415ddecedef87cc6
export V03_1B_WRAPPER=~/.cache/huggingface/hub/models--fixie-ai--ultravox-v0_3-llama-3_2-1b/snapshots/48a127493886df1e54c17d612650ae383a6357f6
export V03_1B_BACKBONE=~/.cache/huggingface/hub/models--meta-llama--Llama-3.2-1B-Instruct/snapshots/9213176726f574b556790deb65791e0c5aa438b6
mkdir -p "$V03_ROOT"
python - <<'PY'
import os
from pathlib import Path
from router.research.real_kv_transfer.ultravox_pairs import PAIR_V03, write_local_pin_manifest
from router.research.real_kv_transfer.ultravox_transfer import materialize_patched_wrapper_config
wrapper = Path(os.environ["V03_1B_WRAPPER"])
backbone = Path(os.environ["V03_1B_BACKBONE"])
out = Path(os.environ["V03_ROOT"]) / "patched-1b"
materialize_patched_wrapper_config(wrapper, backbone, output_dir=out)
write_local_pin_manifest(out, PAIR_V03.target, wrapper_snapshot=wrapper, backbone_snapshot=backbone)
print(out)
PY
export ULTRAVOX_SOURCE_MODEL_PATH="$V03_8B"
export ULTRAVOX_TARGET_MODEL_PATH="$V03_ROOT/patched-1b"
```

`write_local_pin_manifest` verifies snapshot suffixes, the patched
`text_model_id`, and byte identity of `tokenizer.json`. All runtime loads are
`local_files_only=True`.

## Development-only run order

The frozen split remains 0-319 for ridge/residual training and 320-383 for reusable
selection. Capture only 0-383. Run the two captures concurrently, with each process
seeing one physical H100 as logical `cuda:0`:

```bash
export START=0 COUNT=384
CUDA_VISIBLE_DEVICES=0 python ultravox_audio/capture_ultravox_8b.py \
  >"$V03_ROOT/capture-8b.log" 2>&1 & p0=$!
CUDA_VISIBLE_DEVICES=1 python ultravox_audio/capture_ultravox_1b.py \
  >"$V03_ROOT/capture-1b.log" 2>&1 & p1=$!
wait "$p0"; s0=$?; wait "$p1"; s1=$?; test "$s0" = 0 -a "$s1" = 0
```

Before ridge fitting, require 384 files in each capture directory, successful
capture summaries, matching tokenizer fingerprints, and exact prefix token IDs.
The ridge program repeats all of those checks. Replicate the Pair A nine-arm grid
without changing defaults inside the program:

```bash
export TRAIN_START=0 TRAIN_COUNT=320 EVAL_START=320 EVAL_COUNT=64
for K in 1 2 4; do
  for RIDGE_LAMBDA in 1 10 100; do
    export K RIDGE_LAMBDA
    CUDA_VISIBLE_DEVICES=$(( (K + RIDGE_LAMBDA) % 2 )) \
      python ultravox_audio/fit_evaluate_ultravox_8b_to_1b_ridge.py \
      >"$V03_ROOT/ridge-k${K}-l${RIDGE_LAMBDA}.log" 2>&1
  done
done
```

Select one mapper using development accuracy first, then mapping latency, then
smaller K. Record its exact SHA-256. Do not inspect or run any prospective data.
Launch rank 8 and rank 32 residual development trials on separate H100s. Replace
`SELECTED.safetensors` with the frozen selected mapper path, whose filename must
retain `train0-319-eval320-383`.

```bash
export MAPPER="$V03_ROOT/8b-to-1b-ridge-arms/SELECTED-train0-319-eval320-383.safetensors"
CUDA_VISIBLE_DEVICES=0 python ultravox_audio/train_ultravox_8b_to_1b_residual.py \
  --pair v03 --mapper "$MAPPER" --rank 8 --output-dir "$V03_ROOT/residual-r8" \
  >"$V03_ROOT/residual-r8.log" 2>&1 & p0=$!
CUDA_VISIBLE_DEVICES=1 python ultravox_audio/train_ultravox_8b_to_1b_residual.py \
  --pair v03 --mapper "$MAPPER" --rank 32 --output-dir "$V03_ROOT/residual-r32" \
  >"$V03_ROOT/residual-r32.log" 2>&1 & p1=$!
wait "$p0"; s0=$?; wait "$p1"; s1=$?; test "$s0" = 0 -a "$s1" = 0
```

Each epoch evaluates unconstrained actual greedy outputs on 320-383, records
invalid-output rate and choice CE, and selects accuracy first with CE as tie-break.
The residual starts as a bitwise ridge identity. Never promote a checkpoint that
violates its configured invalid-rate or minimum-gain bounds.

## Stop conditions and blockers

Stop Pair B immediately on any pin, local manifest, tokenizer fingerprint, exact
prefix-token, cache shape, mapper geometry, or runtime geometry error. Do not work
around a failure by loosening a check.

Known unclosed items, because this preparation was intentionally CPU-only and did
not download models:

1. The gated 1B backbone must be accessible to the deployment account.
2. v0.3 remote-code compatibility with the locked v0.5 campaign environment has
   not been exercised. A load-time failure requires a separately recorded runtime
   decision, not an opportunistic package upgrade.
3. Exact source/target prompt token equality is intentionally unknown until fresh
   development captures exist. A difference is a hard blocker, not data to coerce.
4. No H100 memory, latency, quality, or end-to-end result is claimed here.
