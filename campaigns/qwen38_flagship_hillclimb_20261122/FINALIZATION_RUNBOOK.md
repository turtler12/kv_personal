# Finalization runbook

This runbook is intentionally non-destructive. Run it on the main RunPod worker only after all four provenance roots have completed and scored their assigned cells. It does not change pipeline configs, resume jobs, provider roots, pods, or remote objects. Every generated path must be new.

## Required operator inputs

Set these values explicitly. Do not guess map run keys, pod IDs, commits, timestamps, or the public URL.

```bash
set -euo pipefail

export REPO=/root/kvc                              # main RunPod checkout containing fbd0fa5
export RUNPOD_KVT=/workspace/kvt                   # main RunPod durable root, pod ir9vyw84cpfqia
export RUNPOD_AUX_HOST='root@RUNPOD_AUX_HOST'      # pod b45xken903ve7j; no password/token embedded
export RUNPOD_AUX_KVT='/workspace/kvt'             # auxiliary RunPod durable root on that pod
export LAMBDA_HOST='ubuntu@68.209.74.213'           # SSH target, no credentials embedded
export LAMBDA_NATIVE_KVT='/home/ubuntu/kvt-q38-frozen-native-durable'
export LAMBDA_MAPPED_KVT='/home/ubuntu/kvt-q38-frozen-mapped-offload-durable'
export WORK=/workspace/finalize-qwen38-20261123    # MUST NOT EXIST
export R2_DEST='r2:BUCKET/PUBLIC_PREFIX'            # new immutable prefix, no trailing slash
export PUBLIC_BASE='https://PUBLIC_HOST/PUBLIC_PREFIX' # same prefix, public and credential-free

# Real campaign metadata, obtained from provider/job records rather than placeholders.
export CAMPAIGN_COMMIT='FULL_40_HEX_COMMIT'
export BASE_COMMIT='FULL_40_HEX_COMMIT'
export ULTRA_COMMIT='FULL_40_HEX_COMMIT'
export STARTED_UTC='2026-11-22T00:00:00Z'
export COMPLETED_UTC='2026-11-23T00:00:00Z'
export RUNPOD_POD_ID='ir9vyw84cpfqia'
export RUNPOD_AUX_POD_ID='b45xken903ve7j'
export RUNPOD_GPU_COUNT='2'
export RUNPOD_GPU_MODEL='NVIDIA H200 SXM'
export RUNPOD_GPU_MEMORY_GIB='140'
export RUNPOD_AUX_GPU_COUNT='1'
export RUNPOD_AUX_GPU_MODEL='NVIDIA H200'
export RUNPOD_AUX_GPU_MEMORY_GIB='140'

# Exact KVT-relative map directories. Read each map_id from its record.json and
# confirm the map and record belong together. Never infer a run key from an arm alias.
export GENERIC_MAP_DIR='maps/PAIR/GENERIC_RUN_KEY'
export DEVEVAL_MAP_DIR='maps/PAIR/DEVEVAL_RUN_KEY'
export BCB_MAP_DIR='maps/PAIR/BCB_RUN_KEY'

# Exact KVT-relative task-pin manifests. The known required SHA-256 values are checked below.
export DEVEVAL_PIN='data/DEVEVAL_PIN/MANIFEST.json'
export BCB_PIN='data/BCB_PIN/MANIFEST.json'
```

The final metadata requires real values for `campaign`, `status`, timezone-aware start/completion times, a credential-free HTTPS `public_base`, commits `campaign`/`base`/`ultra`, hardware `provider`/`pod_id`/`gpus`/`gpu_model`/`gpu_memory_gib`, both exact RunPod pod IDs, one repository pipeline artifact, exactly all three map arms with `map_id`, map artifact, and map record, and a non-empty task-pin object. Pending, unknown, TBD, or fabricated values are rejected. The fixed pod IDs above identify the actual main and auxiliary RunPod executions; stop if provider records disagree.

## 1. Preflight and transfer the three remote provenance roots to main RunPod

```bash
cd "$REPO"
test "$(git rev-parse HEAD)" = "$CAMPAIGN_COMMIT"
test "${#CAMPAIGN_COMMIT}" = 40
test ! -e "$WORK"
mkdir -p "$WORK/lambda-native-transfer" "$WORK/lambda-mapped-transfer" "$WORK/runpod-aux-transfer"

# Copy only durable files. No --delete, sync, move, remote mutation, or hot state.
rsync -a --partial --append-verify --protect-args --exclude '/_hot/' \
  "$LAMBDA_HOST:$LAMBDA_NATIVE_KVT/" "$WORK/lambda-native-transfer/"

# Produce inventories independently on Lambda and RunPod, then compare them.
# The remote command only reads regular files and emits sorted SHA-256 lines.
ssh "$LAMBDA_HOST" \
  "cd '$LAMBDA_NATIVE_KVT' && find . -type f -not -path './_hot/*' -print0 | sort -z | xargs -0 sha256sum" \
  > "$WORK/lambda-native.remote.sha256"
(
  cd "$WORK/lambda-native-transfer"
  find . -type f -not -path './_hot/*' -print0 | sort -z | xargs -0 sha256sum
) > "$WORK/lambda-native.local.sha256"
cmp "$WORK/lambda-native.remote.sha256" "$WORK/lambda-native.local.sha256"

# Transfer the mapped offload root independently even though it is on the same host.
rsync -a --partial --append-verify --protect-args --exclude '/_hot/' \
  "$LAMBDA_HOST:$LAMBDA_MAPPED_KVT/" "$WORK/lambda-mapped-transfer/"
ssh "$LAMBDA_HOST" \
  "cd '$LAMBDA_MAPPED_KVT' && find . -type f -not -path './_hot/*' -print0 | sort -z | xargs -0 sha256sum" \
  > "$WORK/lambda-mapped.remote.sha256"
(
  cd "$WORK/lambda-mapped-transfer"
  find . -type f -not -path './_hot/*' -print0 | sort -z | xargs -0 sha256sum
) > "$WORK/lambda-mapped.local.sha256"
cmp "$WORK/lambda-mapped.remote.sha256" "$WORK/lambda-mapped.local.sha256"

# Repeat the same read-only transfer and independent inventory for runpod_aux.
rsync -a --partial --append-verify --protect-args --exclude '/_hot/' \
  "$RUNPOD_AUX_HOST:$RUNPOD_AUX_KVT/" "$WORK/runpod-aux-transfer/"
ssh "$RUNPOD_AUX_HOST" \
  "cd '$RUNPOD_AUX_KVT' && find . -type f -not -path './_hot/*' -print0 | sort -z | xargs -0 sha256sum" \
  > "$WORK/runpod-aux.remote.sha256"
(
  cd "$WORK/runpod-aux-transfer"
  find . -type f -not -path './_hot/*' -print0 | sort -z | xargs -0 sha256sum
) > "$WORK/runpod-aux.local.sha256"
cmp "$WORK/runpod-aux.remote.sha256" "$WORK/runpod-aux.local.sha256"
```

If either source changes during transfer, stop and repeat into a new `WORK` directory after that provider root is quiescent. Do not continue from a mismatched inventory. Never source provider environment files or copy SSH keys, cloud credentials, `_hot`, shell history, or other secret-bearing files into `WORK`.

## 2. Curate the exact provider-owned result cells

The curator selects by validated RowLog headers, not filenames. It requires exactly 52 cells: 11 `lambda_native` receiver-native cells; 12 `lambda_mapped` generic/frozen-DevEval cells on MBPP, BCB, ARC, LongHealth, RULER, and QuALITY; 10 `runpod_aux` generic/frozen-DevEval cells on HumanEval, MATH, ContractNLI, Bamboo, and LoCoMo; and 19 main `runpod` cells. The mapped split is by complete evaluation, deterministic, and disjoint. Cached overlap in non-owning roots remains permitted and ignored. Duplicate cells within an owning root, missing cells, torn RowLogs, symlinks, shard errors, and score/result-key mismatches fail closed.

```bash
uv run python campaigns/qwen38_flagship_hillclimb_20261122/curate_provider_results.py \
  --lambda-native-root "$WORK/lambda-native-transfer" \
  --lambda-mapped-root "$WORK/lambda-mapped-transfer" \
  --runpod-aux-root "$WORK/runpod-aux-transfer" \
  --runpod-root "$RUNPOD_KVT" \
  --destination "$WORK/curated-kvt"

test -f "$WORK/curated-kvt/curation-manifest.json"
uv run python - "$WORK/curated-kvt/curation-manifest.json" <<'PY'
import collections, json, sys
manifest = json.load(open(sys.argv[1]))
cells = manifest.get("cells")
if not isinstance(cells, list) or len(cells) != 52:
    raise SystemExit(f"expected exactly 52 curated cells, got {len(cells) if isinstance(cells, list) else 'invalid'}")
counts = collections.Counter(cell.get("provider") for cell in cells)
expected = {"lambda_native": 11, "lambda_mapped": 12, "runpod_aux": 10, "runpod": 19}
if dict(counts) != expected:
    raise SystemExit(f"wrong provider split: {dict(counts)} != {expected}")
PY
```

Do not merge entire provider roots. `curated-kvt` is the only result source used below. The exact provenance counts must be `lambda_native=11`, `lambda_mapped=12`, `runpod_aux=10`, and `runpod=19`; any other count is a blocker.

## 3. Add exactly three maps and the frozen task pins

Copy only the declared durable artifacts into the new curated root. Inputs remain unchanged.

```bash
for rel in \
  "$GENERIC_MAP_DIR/map.safetensors" "$GENERIC_MAP_DIR/record.json" \
  "$DEVEVAL_MAP_DIR/map.safetensors" "$DEVEVAL_MAP_DIR/record.json" \
  "$BCB_MAP_DIR/map.safetensors" "$BCB_MAP_DIR/record.json" \
  "$DEVEVAL_PIN" "$BCB_PIN"
do
  test -f "$RUNPOD_KVT/$rel"
  mkdir -p "$WORK/curated-kvt/$(dirname "$rel")"
  cp -p "$RUNPOD_KVT/$rel" "$WORK/curated-kvt/$rel"
  cmp "$RUNPOD_KVT/$rel" "$WORK/curated-kvt/$rel"
done

# Frozen task-pin digests from LIVE_RESULTS.md.
printf '%s  %s\n' \
  f0c98c8b0f538a85c51f4f0dff470f663867a93136d28f17f43d76363795ce9b \
  "$WORK/curated-kvt/$DEVEVAL_PIN" \
  f85ac299394a782c33f62b41f7d30acd2ca5580b2ec4d01d19a76314a7f632eb \
  "$WORK/curated-kvt/$BCB_PIN" | sha256sum --check --strict

for dir in "$GENERIC_MAP_DIR" "$DEVEVAL_MAP_DIR" "$BCB_MAP_DIR"; do
  test -s "$WORK/curated-kvt/$dir/map.safetensors"
  test -s "$WORK/curated-kvt/$dir/record.json"
  uv run python -m json.tool "$WORK/curated-kvt/$dir/record.json" >/dev/null
done
```

Record the real `map_id` from each `record.json`. The BigCodeBench task map is expected to identify the checksum-verified durable map `c255549056e57918`; treat a mismatch as a blocker. Confirm the other two IDs from their records rather than from aliases.

## 4. Create and validate real KVT metadata

```bash
export GENERIC_MAP_ID="$(uv run python -c 'import json,os; p=os.environ["WORK"]+"/curated-kvt/"+os.environ["GENERIC_MAP_DIR"]+"/record.json"; r=json.load(open(p)); print(r.get("map_id") or r.get("run_key") or "")')"
export DEVEVAL_MAP_ID="$(uv run python -c 'import json,os; p=os.environ["WORK"]+"/curated-kvt/"+os.environ["DEVEVAL_MAP_DIR"]+"/record.json"; r=json.load(open(p)); print(r.get("map_id") or r.get("run_key") or "")')"
export BCB_MAP_ID="$(uv run python -c 'import json,os; p=os.environ["WORK"]+"/curated-kvt/"+os.environ["BCB_MAP_DIR"]+"/record.json"; r=json.load(open(p)); print(r.get("map_id") or r.get("run_key") or "")')"
test -n "$GENERIC_MAP_ID" && test -n "$DEVEVAL_MAP_ID" && test -n "$BCB_MAP_ID"
test "$BCB_MAP_ID" = c255549056e57918

uv run python - <<'PY'
import json, os
from pathlib import Path
required = [
    "CAMPAIGN_COMMIT", "BASE_COMMIT", "ULTRA_COMMIT", "STARTED_UTC", "COMPLETED_UTC",
    "PUBLIC_BASE", "RUNPOD_POD_ID", "RUNPOD_AUX_POD_ID", "RUNPOD_GPU_COUNT", "RUNPOD_GPU_MODEL",
    "RUNPOD_GPU_MEMORY_GIB", "RUNPOD_AUX_GPU_COUNT", "RUNPOD_AUX_GPU_MODEL",
    "RUNPOD_AUX_GPU_MEMORY_GIB", "GENERIC_MAP_ID", "DEVEVAL_MAP_ID", "BCB_MAP_ID",
]
missing = [name for name in required if not os.environ.get(name)]
if missing:
    raise SystemExit("missing real metadata: " + ", ".join(missing))
work = Path(os.environ["WORK"])
metadata = {
    "campaign": "qwen38-flagship-hillclimb-20261122",
    "status": "completed",
    "started_utc": os.environ["STARTED_UTC"],
    "completed_utc": os.environ["COMPLETED_UTC"],
    "public_base": os.environ["PUBLIC_BASE"],
    "commits": {
        "campaign": os.environ["CAMPAIGN_COMMIT"],
        "base": os.environ["BASE_COMMIT"],
        "ultra": os.environ["ULTRA_COMMIT"],
    },
    "hardware": {
        "provider": "lambda_native+lambda_mapped+runpod_aux+runpod",
        "pod_id": os.environ["RUNPOD_POD_ID"] + "," + os.environ["RUNPOD_AUX_POD_ID"],
        "gpus": int(os.environ["RUNPOD_GPU_COUNT"]),
        "gpu_model": os.environ["RUNPOD_GPU_MODEL"],
        "gpu_memory_gib": int(os.environ["RUNPOD_GPU_MEMORY_GIB"]),
        "providers": {
            "lambda_native": {"root": os.environ["LAMBDA_NATIVE_KVT"], "cells": 11},
            "lambda_mapped": {
                "root": os.environ["LAMBDA_MAPPED_KVT"],
                "cells": 12,
                "pipeline": "configs/pipelines/qwen3.5-4b-q38-taskmaps-frozen-parity-mapped-lambda-offload-gpu0-20261123.toml",
            },
            "runpod_aux": {
                "pod_id": os.environ["RUNPOD_AUX_POD_ID"],
                "root": os.environ["RUNPOD_AUX_KVT"],
                "cells": 10,
                "gpus": int(os.environ["RUNPOD_AUX_GPU_COUNT"]),
                "gpu_model": os.environ["RUNPOD_AUX_GPU_MODEL"],
                "gpu_memory_gib": int(os.environ["RUNPOD_AUX_GPU_MEMORY_GIB"]),
            },
            "runpod": {
                "pod_id": os.environ["RUNPOD_POD_ID"],
                "root": os.environ["RUNPOD_KVT"],
                "cells": 19,
                "gpus": int(os.environ["RUNPOD_GPU_COUNT"]),
                "gpu_model": os.environ["RUNPOD_GPU_MODEL"],
                "gpu_memory_gib": int(os.environ["RUNPOD_GPU_MEMORY_GIB"]),
            },
        },
    },
    "pipeline": {
        "name": "qwen3.5-4b-q38-taskmaps-frozen-parity-mapped-20261123",
        "path": "configs/pipelines/qwen3.5-4b-q38-taskmaps-frozen-parity-mapped-20261123.toml",
    },
    "maps": {
        "map:sup1k_s2_tok": {
            "map_id": os.environ["GENERIC_MAP_ID"],
            "artifact": os.environ["GENERIC_MAP_DIR"] + "/map.safetensors",
            "record": os.environ["GENERIC_MAP_DIR"] + "/record.json",
        },
        "map:task_deveval_qwen38_frozen": {
            "map_id": os.environ["DEVEVAL_MAP_ID"],
            "artifact": os.environ["DEVEVAL_MAP_DIR"] + "/map.safetensors",
            "record": os.environ["DEVEVAL_MAP_DIR"] + "/record.json",
        },
        "map:task_bcb_t1024_qwen38_frozen": {
            "map_id": os.environ["BCB_MAP_ID"],
            "artifact": os.environ["BCB_MAP_DIR"] + "/map.safetensors",
            "record": os.environ["BCB_MAP_DIR"] + "/record.json",
        },
    },
    "task_pins": {
        "deveval_qwen38": os.environ["DEVEVAL_PIN"],
        "bcb_qwen38": os.environ["BCB_PIN"],
    },
}
(work / "metadata-template.json").write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
PY
```

The provider fields record all four provenance roots and both RunPod pod IDs while retaining the schema's required aggregate hardware keys. Do not collapse `lambda_native` and `lambda_mapped`, collapse `runpod_aux` into main `runpod`, or mislabel Lambda work as RunPod-only.

## 5. Assemble, extract evidence, and build the benchmark spec

```bash
uv run python campaigns/qwen38_flagship_hillclimb_20261122/assemble_results.py \
  --root "$WORK/curated-kvt" \
  --output-root "$WORK/final-kvt" \
  --metadata-template "$WORK/metadata-template.json" \
  --metadata-output "$WORK/campaign-metadata.json" \
  --repo-root "$REPO"

CUDA_VISIBLE_DEVICES='' uv run python campaigns/frozen_scoring_parity_20261122/extract_evidence.py \
  --root "$WORK/final-kvt" \
  --item-lock "$REPO/campaigns/frozen_scoring_parity_20261122/item-lock.json" \
  --output-dir "$WORK/evidence" \
  --bootstrap-replicates 10000

uv run python campaigns/qwen38_flagship_hillclimb_20261122/build_benchmark_spec.py \
  --evidence-dir "$WORK/evidence" \
  --metadata "$WORK/campaign-metadata.json" \
  --manifest "$REPO/campaigns/frozen_scoring_parity_20261122/manifest.json" \
  --item-lock "$REPO/campaigns/frozen_scoring_parity_20261122/item-lock.json" \
  --repo-root "$REPO" \
  --kvt-root "$WORK/final-kvt" \
  --output "$WORK/benchmark_spec.yaml"

sha256sum --check "$WORK/benchmark_spec.yaml.sha256"
```

The extractor must run without repeated `--eval`, so all frozen populations, all three maps, receiver-native, every score, and every retry state are required.

## 6. Build the publication tree and prove determinism

The publication root keeps KVT-relative paths at its top level because the benchmark spec records those paths. It also includes evidence, frozen pins, metadata, assembly/curation manifests, and the deterministic spec checksum.

```bash
mkdir "$WORK/publication"
cp -a "$WORK/final-kvt/." "$WORK/publication/"
mkdir -p "$WORK/publication/evidence" "$WORK/publication/frozen" "$WORK/publication/campaign"
cp -p "$WORK/evidence/evidence.json" "$WORK/evidence/items.jsonl" "$WORK/publication/evidence/"
cp -p "$REPO/campaigns/frozen_scoring_parity_20261122/item-lock.json" \
      "$REPO/campaigns/frozen_scoring_parity_20261122/manifest.json" \
      "$WORK/publication/frozen/"
cp -p "$WORK/campaign-metadata.json" "$WORK/benchmark_spec.yaml" \
      "$WORK/benchmark_spec.yaml.sha256" "$WORK/publication/campaign/"

# Generate the manifest twice and demand byte-identical output.
uv run python - <<'PY' > "$WORK/publication-manifest.1.json"
import json, os
from pathlib import Path
from campaigns.qwen38_flagship_hillclimb_20261122.publication.tool import build_manifest
print(json.dumps(build_manifest(Path(os.environ["WORK"]) / "publication"), indent=2, sort_keys=True))
PY
uv run python - <<'PY' > "$WORK/publication-manifest.2.json"
import json, os
from pathlib import Path
from campaigns.qwen38_flagship_hillclimb_20261122.publication.tool import build_manifest
print(json.dumps(build_manifest(Path(os.environ["WORK"]) / "publication"), indent=2, sort_keys=True))
PY
cmp "$WORK/publication-manifest.1.json" "$WORK/publication-manifest.2.json"
sha256sum "$WORK/publication-manifest.1.json" > "$WORK/publication-manifest.sha256"
```

Do not put `publication-manifest.json` inside the source tree. The publication tool reserves that name and uploads its deterministic manifest last as the commit marker.

## 7. Publish immutably and verify without credentials

```bash
uv run python campaigns/qwen38_flagship_hillclimb_20261122/publication/tool.py publish \
  "$WORK/publication" "$R2_DEST"

# Run in a clean environment so cloud credentials cannot affect verification.
env -i PATH="$PATH" HOME="${HOME:-/tmp}" \
  uv run python campaigns/qwen38_flagship_hillclimb_20261122/publication/tool.py verify \
  "$PUBLIC_BASE"
```

The destination must be a new prefix. Publication uses only immutable `copyto` operations, uploads payloads first, and uploads the manifest last. Verification performs unauthenticated HTTP GETs of the public manifest and every object and checks exact byte counts and SHA-256 digests.

For an independent check, run the same credential-free `verify` command from a machine or network that has no R2 credentials. Any authentication prompt, 401/403, redirect to a signed URL, size mismatch, or digest mismatch is a blocker.

## 8. Stop compute only after verification

Do **not** stop or terminate either RunPod pod or Lambda from this runbook. First retain:

- matching Lambda native, Lambda mapped, and auxiliary RunPod remote/local transfer inventories;
- `curation-manifest.json` with exactly 52 requested provider cells split 11/12/10/19;
- `assembly-manifest.json` and materialized metadata;
- complete evidence and item rows;
- `benchmark_spec.yaml` plus its passing checksum;
- deterministic local publication manifest checksum;
- successful unauthenticated verification of every public object from an independent environment.

Only after all checks pass should an operator use each provider's normal stop command or console. Prefer stop/pause over terminate/delete until the public artifact has been independently downloaded and verified. Record the verification timestamp, public manifest SHA-256, operator, and both RunPod pod IDs (`ir9vyw84cpfqia`, `b45xken903ve7j`) in the campaign log before stopping compute.

## Blockers that must not be papered over

- Any of the four provenance roots is still writing results, scores, shards, maps, or pins.
- `curation-manifest.json` does not contain exactly 52 cells split `lambda_native=11`, `lambda_mapped=12`, `runpod_aux=10`, `runpod=19`.
- A RowLog is torn, a shard is unreadable, or score/result keys differ.
- Any of the three exact map artifacts or records is absent, ambiguous, or has an unverified ID.
- Either frozen task-pin digest differs from the values above.
- Metadata contains placeholders, unresolved values, false provider provenance, non-timezone timestamps, or a non-public/non-HTTPS URL.
- Evidence is partial, retries remain pending, or any locked item lacks a finite score in any arm.
- Local manifests are non-deterministic.
- Public verification is authenticated, incomplete, redirected to credentials, or checksum-inexact.
