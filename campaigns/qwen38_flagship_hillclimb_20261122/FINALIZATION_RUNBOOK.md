# Finalization runbook

This runbook is intentionally non-destructive. Run it on the main RunPod worker only after the three logical provider roots have completed and scored their assigned cells. The `runpod_aux` logical root is the independently verified H200 auxiliary result root. The main `runpod` logical root is assembled fail-closed from the three preserved recovery roots A, B, and C before the 52-cell audit or curation runs. It matches campaign compute commit `9ca27a70b15a5349c7be55c3c5801588727074a4` and requires finalization integration commit `f5ef4e1481a3656ba80fc4ddaf7c1f88c0197d6e` or a descendant. It does not change pipeline configs, resume jobs, provider roots, pods, or remote objects. Every generated path must be new.

## Required operator inputs

Set these values explicitly. Do not guess map run keys, pod IDs, commits, timestamps, or the public URL.

```bash
set -euo pipefail

export REPO=/root/kvc-finalize-CURRENT_FULL_COMMIT-git-v8 # isolated finalization checkout at TOOLING_COMMIT
export RUNPOD_KVT=/workspace/kvt                   # main RunPod durable root for maps/task pins, pod ir9vyw84cpfqia
export RUNPOD_RECOVERY_A=/workspace/qwen38-recovery/main/kvt-recovery-a
export RUNPOD_RECOVERY_B=/workspace/qwen38-recovery/auxb/kvt-recovery-b
export RUNPOD_RECOVERY_C=/workspace/qwen38-recovery/main/kvt-recovery-c
export RUNPOD_AUX_KVT='/workspace/qwen38-finalization-20261123/runpod-aux-root-v2' # verified auxiliary result root
export LAMBDA_HOST='ubuntu@68.209.74.213'           # SSH target, no credentials embedded
export LAMBDA_KVT='/home/ubuntu/kvt-q38-frozen-native-durable'
export WORK=/workspace/finalize-qwen38-20261123    # MUST NOT EXIST
export FINAL_MANIFEST="$WORK/frozen/manifest.json" # materializer output; sole downstream manifest
export FINAL_ITEM_LOCK="$WORK/frozen/item-lock.json" # materializer output; sole downstream executable lock
export PRELIMINARY_EXACT_OVERLAY_SPEC='/workspace/qwen38-preliminary-exact-overlays.json' # reviewed fixed 10-cell exact spec
export HIGH_CONTEXT_SHARD_OVERLAY_SPEC="$WORK/highctx-scoring-prepared/overlay-spec.json" # generated fixed six-cell shard spec
export PROVIDER_OVERLAY_SPEC="$WORK/qwen38-provider-overlays.json" # merger output; exact intended 16 cells
export R2_DEST='r2:BUCKET/PUBLIC_PREFIX'            # new immutable prefix, no trailing slash
export PUBLIC_BASE='https://PUBLIC_HOST/PUBLIC_PREFIX' # same prefix, public and credential-free

# Real campaign metadata, obtained from provider/job records rather than placeholders.
export CAMPAIGN_COMMIT='9ca27a70b15a5349c7be55c3c5801588727074a4'
export REQUIRED_TOOLING_COMMIT='f5ef4e1481a3656ba80fc4ddaf7c1f88c0197d6e'
export TOOLING_COMMIT='FULL_40_HEX_COMMIT' # exact deployed checkout, REQUIRED_TOOLING_COMMIT or a reviewed descendant
export BASE_COMMIT='FULL_40_HEX_COMMIT'
export ULTRA_COMMIT='FULL_40_HEX_COMMIT'
export STARTED_UTC='2026-11-22T00:00:00Z'
export COMPLETED_UTC='2026-11-23T00:00:00Z'
export RUNPOD_POD_ID='ir9vyw84cpfqia'
export RUNPOD_AUX_POD_IDS='b45xken903ve7j,y5f6opsz2f3i6s,tlslbkvyj6ehls'
export RUNPOD_GPU_COUNT='2'
export RUNPOD_GPU_MODEL='NVIDIA H200 SXM'
export RUNPOD_GPU_MEMORY_GIB='140'
export RUNPOD_AUX_GPU_COUNT='3'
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

## 1. Preflight and transfer the two remote provider roots to main RunPod

```bash
cd "$REPO"
test "$(git rev-parse HEAD)" = "$TOOLING_COMMIT"
test "$(git rev-parse "$TOOLING_COMMIT")" = "$TOOLING_COMMIT"
git merge-base --is-ancestor "$REQUIRED_TOOLING_COMMIT" "$TOOLING_COMMIT"
git merge-base --is-ancestor "$CAMPAIGN_COMMIT" "$TOOLING_COMMIT"
test "$CAMPAIGN_COMMIT" = 9ca27a70b15a5349c7be55c3c5801588727074a4
test ! -e "$WORK"
mkdir -p "$WORK/lambda-transfer" "$WORK/runpod-aux-transfer"

# Copy only durable files. No --delete, sync, move, remote mutation, or hot state.
rsync -a --partial --append-verify --protect-args --exclude '/_hot/' \
  "$LAMBDA_HOST:$LAMBDA_KVT/" "$WORK/lambda-transfer/"

# Produce inventories independently on Lambda and RunPod, then compare them.
# The remote command only reads regular files and emits sorted SHA-256 lines.
ssh "$LAMBDA_HOST" \
  "cd '$LAMBDA_KVT' && find . -type f -not -path './_hot/*' -print0 | sort -z | xargs -0 sha256sum" \
  > "$WORK/lambda.remote.sha256"
(
  cd "$WORK/lambda-transfer"
  find . -type f -not -path './_hot/*' -print0 | sort -z | xargs -0 sha256sum
) > "$WORK/lambda.local.sha256"
cmp "$WORK/lambda.remote.sha256" "$WORK/lambda.local.sha256"

# Copy the already quiescent, checksum-verified merge of the three auxiliary shards.
test -d "$RUNPOD_AUX_KVT/results"
cp -a "$RUNPOD_AUX_KVT/." "$WORK/runpod-aux-transfer/"
(
  cd "$RUNPOD_AUX_KVT"
  find . -type f -not -path './_hot/*' -print0 | sort -z | xargs -0 sha256sum
) > "$WORK/runpod-aux.remote.sha256"
(
  cd "$WORK/runpod-aux-transfer"
  find . -type f -not -path './_hot/*' -print0 | sort -z | xargs -0 sha256sum
) > "$WORK/runpod-aux.local.sha256"
cmp "$WORK/runpod-aux.remote.sha256" "$WORK/runpod-aux.local.sha256"
```

If either source changes during transfer, stop and repeat into a new `WORK` directory after that provider root is quiescent. Do not continue from a mismatched inventory. Never source provider environment files or copy SSH keys, cloud credentials, `_hot`, shell history, or other secret-bearing files into `WORK`.

## 2. Materialize the exact final frozen contract

The original frozen manifest and item lock intentionally remain unchanged and contain both `parity_math200@off` and `parity_math500@off`. Final compute and provider ownership cover the curator's canonical 13 evaluations only. Derive new frozen files after verifying that every ordered Math-200 item has the same item ID and prompt digest as the corresponding prefix item in Math-500. The derived files record the source digests and exclusion provenance, retain full Math-500, and exclude only the redundant Math-200 prefix.

```bash
mkdir "$WORK/frozen"
uv run python campaigns/qwen38_flagship_hillclimb_20261122/materialize_final_contract.py \
  --manifest "$REPO/campaigns/frozen_scoring_parity_20261122/manifest.json" \
  --item-lock "$REPO/campaigns/frozen_scoring_parity_20261122/item-lock.json" \
  --output-manifest "$FINAL_MANIFEST" \
  --output-item-lock "$FINAL_ITEM_LOCK"

uv run python - "$FINAL_MANIFEST" "$FINAL_ITEM_LOCK" <<'PY'
import json, sys
from campaigns.qwen38_flagship_hillclimb_20261122.curate_provider_results import ALL_EVALS
manifest, lock = (json.load(open(path)) for path in sys.argv[1:])
if list(manifest.get("datasets", {})) != [eval_id.removesuffix("@off") for eval_id in ALL_EVALS]:
    raise SystemExit("derived manifest is not in canonical 13-eval order")
if lock.get("schema_version") != 2:
    raise SystemExit("derived item lock is not schema-v2 executable")
selection = lock.get("selection")
if not isinstance(selection, dict) or selection.get("kind") != "pair_items_of":
    raise SystemExit("derived item lock lacks executable pair_items_of provenance")
if list(lock.get("evals", {})) != list(ALL_EVALS):
    raise SystemExit("derived item lock is not in canonical 13-eval order")
exclusions = lock.get("derivation", {}).get("exclusions")
if not isinstance(exclusions, list) or len(exclusions) != 1 or exclusions[0].get("eval_id") != "parity_math200@off":
    raise SystemExit("derived item lock lacks exact Math-200 exclusion provenance")
PY
```

The materializer refuses legacy schema-v1 locks, malformed or unbound source files, unexpected eval membership, invalid executable selection counts or item digests, a non-prefix Math-200 population, symlink inputs, or existing output paths. `FINAL_MANIFEST` and `FINAL_ITEM_LOCK` are the only contract paths accepted by evidence extraction, spec construction, and publication below. Never substitute the original 14-eval files later in this runbook.

## 3. Assemble, overlay, and audit the exact provider-owned result cells

The three preserved recovery roots are separate KVT roots, not subdirectories of the main snapshot and not the `runpod_aux` provider. Assemble only their explicitly owned 19 main-RunPod cells into a new root. The assembler selects by validated RowLog headers, preserves KVT-relative paths, and fails on missing, duplicate, conflicting, torn, or symlinked artifacts.

After assembly, materialize one new root per logical provider from the preserved root plus an explicit overlay allowlist. This is the only supported integration point for newly completed exact BCB cells and retry/high-context recovery roots. The JSON allowlist has format `qwen38-provider-overlay-spec-v1` and one entry per replaced cell:

```json
{
  "format": "qwen38-provider-overlay-spec-v1",
  "cells": [
    {"provider": "runpod", "mode": "exact", "eval_id": "parity_bcb100@off", "arm": "map:task_bcb_t1024_qwen38_frozen", "root": "/immutable/exact-bcb-root", "result_key": "CANONICAL_KEY"},
    {"provider": "runpod_aux", "mode": "shard", "eval_id": "parity_ruler200@off", "arm": "map:sup1k_s2_tok", "root": "/immutable/retry-root", "result_key": "CANONICAL_KEY"}
  ]
}
```

Use `exact` only for a complete cell replacement. Use `shard` for retry or high-context recovery: its base RowLog must be byte-identical to the preserved base, existing shards must be identical, new shards must use unused shard indices, and the canonical score RowLog may only be identical or an append-only extension. Every entry must retain provider ownership, canonical result key, and KVT-relative base path. Duplicate entries, changed keys or paths, mixed providers, ambiguous candidates, conflicting shards/scores, torn files, and symlinks fail closed. Use a separate provider-only spec file for each invocation below, even when a provider has zero overlays. Never point this command at a live root.

```bash
for root in "$RUNPOD_RECOVERY_A" "$RUNPOD_RECOVERY_B" "$RUNPOD_RECOVERY_C"; do
  test -d "$root/results"
done
test "$RUNPOD_RECOVERY_A" != "$RUNPOD_RECOVERY_B"
test "$RUNPOD_RECOVERY_A" != "$RUNPOD_RECOVERY_C"
test "$RUNPOD_RECOVERY_B" != "$RUNPOD_RECOVERY_C"

uv run python campaigns/qwen38_flagship_hillclimb_20261122/assemble_runpod_recovery.py \
  --root-a "$RUNPOD_RECOVERY_A" \
  --root-b "$RUNPOD_RECOVERY_B" \
  --root-c "$RUNPOD_RECOVERY_C" \
  --destination "$WORK/runpod-recovered-kvt"

test -f "$WORK/runpod-recovered-kvt/recovery-assembly-manifest.json"
uv run python - "$WORK/runpod-recovered-kvt/recovery-assembly-manifest.json" <<'PY'
import collections, json, sys
manifest = json.load(open(sys.argv[1]))
cells = manifest.get("cells")
if manifest.get("format") != "qwen38-runpod-recovery-assembly-v1" or not isinstance(cells, list) or len(cells) != 19:
    raise SystemExit("recovery assembly is not the exact 19-cell main RunPod root")
counts = collections.Counter(cell.get("root") for cell in cells)
if dict(counts) != {"A": 6, "B": 7, "C": 6}:
    raise SystemExit(f"wrong recovery ownership split: {dict(counts)}")
PY

uv run python campaigns/qwen38_flagship_hillclimb_20261122/merge_overlay_specs.py \
  --preliminary-exact-spec "$PRELIMINARY_EXACT_OVERLAY_SPEC" \
  --high-context-shard-spec "$HIGH_CONTEXT_SHARD_OVERLAY_SPEC" \
  --output "$PROVIDER_OVERLAY_SPEC"

# Split the validated merged allowlist into provider-only specs. This refuses unknown providers.
mkdir "$WORK/provider-overlay-specs"
uv run python - "$PROVIDER_OVERLAY_SPEC" "$WORK/provider-overlay-specs" <<'PY'
import json, pathlib, sys
source, output = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
payload = json.loads(source.read_text())
if payload.get("format") != "qwen38-provider-overlay-spec-v1" or not isinstance(payload.get("cells"), list):
    raise SystemExit("invalid provider overlay spec")
providers = ("lambda", "runpod_aux", "runpod")
if any(cell.get("provider") not in providers for cell in payload["cells"] if isinstance(cell, dict)):
    raise SystemExit("overlay spec contains an unknown provider")
for provider in providers:
    selected = [cell for cell in payload["cells"] if isinstance(cell, dict) and cell.get("provider") == provider]
    (output / f"{provider}.json").write_text(json.dumps({"format": payload["format"], "cells": selected}, indent=2, sort_keys=True) + "\n")
PY

for provider in lambda runpod_aux runpod; do
  case "$provider" in
    lambda) base="$WORK/lambda-transfer" ;;
    runpod_aux) base="$WORK/runpod-aux-transfer" ;;
    runpod) base="$WORK/runpod-recovered-kvt" ;;
  esac
  uv run python campaigns/qwen38_flagship_hillclimb_20261122/overlay_provider_results.py \
    --provider "$provider" \
    --base-root "$base" \
    --overlay-spec "$WORK/provider-overlay-specs/$provider.json" \
    --destination "$WORK/$provider-final-kvt"
done

uv run python campaigns/qwen38_flagship_hillclimb_20261122/audit_provider_results.py \
  --lambda-root "$WORK/lambda-final-kvt" \
  --runpod-aux-root "$WORK/runpod_aux-final-kvt" \
  --runpod-root "$WORK/runpod-final-kvt" \
  --item-lock "$FINAL_ITEM_LOCK" \
  --output "$WORK/provider-cell-audit.json"

uv run python - "$WORK/provider-cell-audit.json" <<'PY'
import json, sys
report = json.load(open(sys.argv[1]))
if report.get("format") != "qwen38-provider-cell-audit-v1" or report.get("status") != "ok":
    raise SystemExit("provider audit did not report success")
if report.get("cell_count") != 52:
    raise SystemExit(f"expected exactly 52 audited cells, got {report.get('cell_count')}")
expected = {"lambda": 11, "runpod_aux": 22, "runpod": 19}
if report.get("provider_counts") != expected:
    raise SystemExit(f"wrong audited provider split: {report.get('provider_counts')} != {expected}")
PY
```

The audit is read-only and validates exact canonical IDs, retry completion, and one finite configured score per item. The three `*-final-kvt` roots and their `provider-overlay-manifest.json` files are the sole provider inputs after this point. Do not curate, assemble final outputs, or publish if it fails.

## 4. Curate the exact provider-owned result cells

The curator selects by validated RowLog headers, not filenames. At commit `9ca27a7` it requires exactly 52 cells: 11 Lambda receiver-native cells, 22 `runpod_aux` generic/frozen-DevEval mapped cells across those same short evaluations, and 19 main `runpod` cells consisting of BCB mapped on all 13 evaluations, generic/frozen-DevEval mapped on MRCR and LongBench v2, and receiver-native on those two long evaluations. Duplicate or missing requested cells, torn RowLogs, symlinks, shard errors, and score/result-key mismatches fail closed.

```bash
uv run python campaigns/qwen38_flagship_hillclimb_20261122/curate_provider_results.py \
  --lambda-root "$WORK/lambda-final-kvt" \
  --runpod-aux-root "$WORK/runpod_aux-final-kvt" \
  --runpod-root "$WORK/runpod-final-kvt" \
  --destination "$WORK/curated-kvt"

test -f "$WORK/curated-kvt/curation-manifest.json"
uv run python - "$WORK/curated-kvt/curation-manifest.json" <<'PY'
import collections, json, sys
manifest = json.load(open(sys.argv[1]))
cells = manifest.get("cells")
if not isinstance(cells, list) or len(cells) != 52:
    raise SystemExit(f"expected exactly 52 curated cells, got {len(cells) if isinstance(cells, list) else 'invalid'}")
counts = collections.Counter(cell.get("provider") for cell in cells)
expected = {"lambda": 11, "runpod_aux": 22, "runpod": 19}
if dict(counts) != expected:
    raise SystemExit(f"wrong provider split: {dict(counts)} != {expected}")
PY
```

Do not merge entire provider roots. `curated-kvt` is the only result source used below. The exact per-provider manifest counts must be `lambda=11`, `runpod_aux=22`, and `runpod=19`; any other count is a blocker.

## 5. Add exactly three maps and the frozen task pins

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

## 6. Create and validate real KVT metadata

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
    "PUBLIC_BASE", "RUNPOD_POD_ID", "RUNPOD_AUX_POD_IDS", "RUNPOD_GPU_COUNT", "RUNPOD_GPU_MODEL",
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
        "provider": "lambda+runpod_aux+runpod",
        "pod_id": os.environ["RUNPOD_POD_ID"] + "," + os.environ["RUNPOD_AUX_POD_IDS"],
        "gpus": int(os.environ["RUNPOD_GPU_COUNT"]),
        "gpu_model": os.environ["RUNPOD_GPU_MODEL"],
        "gpu_memory_gib": int(os.environ["RUNPOD_GPU_MEMORY_GIB"]),
        "providers": {
            "lambda": {"root": os.environ["LAMBDA_KVT"], "cells": 11},
            "runpod_aux": {
                "pod_id": os.environ["RUNPOD_AUX_POD_IDS"],
                "root": os.environ["RUNPOD_AUX_KVT"],
                "cells": 22,
                "gpus": int(os.environ["RUNPOD_AUX_GPU_COUNT"]),
                "gpu_model": os.environ["RUNPOD_AUX_GPU_MODEL"],
                "gpu_memory_gib": int(os.environ["RUNPOD_AUX_GPU_MEMORY_GIB"]),
            },
            "runpod": {
                "pod_id": os.environ["RUNPOD_POD_ID"],
                "root": str(work / "runpod-recovered-kvt"),
                "source_roots": {
                    "A": os.environ["RUNPOD_RECOVERY_A"],
                    "B": os.environ["RUNPOD_RECOVERY_B"],
                    "C": os.environ["RUNPOD_RECOVERY_C"],
                },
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

The provider fields record all three result owners and all four RunPod pod IDs while retaining the schema's required aggregate hardware keys. Do not collapse `runpod_aux` into the main `runpod` provenance or mislabel Lambda work as RunPod-only.

## 7. Assemble, extract evidence, and build the benchmark spec

```bash
uv run python campaigns/qwen38_flagship_hillclimb_20261122/assemble_results.py \
  --root "$WORK/curated-kvt" \
  --output-root "$WORK/final-kvt" \
  --metadata-template "$WORK/metadata-template.json" \
  --metadata-output "$WORK/campaign-metadata.json" \
  --repo-root "$REPO"

CUDA_VISIBLE_DEVICES='' uv run python campaigns/frozen_scoring_parity_20261122/extract_evidence.py \
  --root "$WORK/final-kvt" \
  --item-lock "$FINAL_ITEM_LOCK" \
  --output-dir "$WORK/evidence" \
  --bootstrap-replicates 10000

uv run python campaigns/qwen38_flagship_hillclimb_20261122/build_benchmark_spec.py \
  --evidence-dir "$WORK/evidence" \
  --metadata "$WORK/campaign-metadata.json" \
  --manifest "$FINAL_MANIFEST" \
  --item-lock "$FINAL_ITEM_LOCK" \
  --repo-root "$REPO" \
  --kvt-root "$WORK/final-kvt" \
  --output "$WORK/benchmark_spec.yaml"

sha256sum --check "$WORK/benchmark_spec.yaml.sha256"
```

The extractor must run without repeated `--eval`, so exactly the 13 derived frozen populations, all three maps, receiver-native, every score, and every retry state are required.

## 8. Build the publication tree and prove determinism

The publication root keeps KVT-relative paths at its top level because the benchmark spec records those paths. It also includes evidence, frozen pins, metadata, assembly/curation manifests, and the deterministic spec checksum.

```bash
mkdir "$WORK/publication"
cp -a "$WORK/final-kvt/." "$WORK/publication/"
mkdir -p "$WORK/publication/evidence" "$WORK/publication/frozen" "$WORK/publication/campaign"
cp -p "$WORK/evidence/evidence.json" "$WORK/evidence/items.jsonl" "$WORK/publication/evidence/"
cp -p "$FINAL_ITEM_LOCK" "$WORK/publication/frozen/item-lock.json"
cp -p "$FINAL_MANIFEST" "$WORK/publication/frozen/manifest.json"
cp -p "$WORK/campaign-metadata.json" "$WORK/benchmark_spec.yaml" \
      "$WORK/benchmark_spec.yaml.sha256" "$WORK/provider-cell-audit.json" \
      "$WORK/runpod-recovered-kvt/recovery-assembly-manifest.json" \
      "$WORK/publication/campaign/"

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

## 9. Publish immutably and verify without credentials

```bash
uv run python campaigns/qwen38_flagship_hillclimb_20261122/publication/tool.py publish \
  "$WORK/publication" "$R2_DEST"

# Run in a clean environment so cloud credentials cannot affect verification.
# This verifier requires HTTPS, refuses redirects, pins the public manifest to
# the exact locally generated bytes, then checks every payload size and SHA-256.
export EXPECTED_MANIFEST_SHA256="$(sha256sum "$WORK/publication-manifest.1.json" | awk '{print $1}')"
export EXPECTED_MANIFEST_SIZE="$(wc -c < "$WORK/publication-manifest.1.json" | tr -d ' ')"
env -i PATH="$PATH" HOME="${HOME:-/tmp}" REPO="$REPO" PUBLIC_BASE="$PUBLIC_BASE" \
  EXPECTED_MANIFEST_SHA256="$EXPECTED_MANIFEST_SHA256" EXPECTED_MANIFEST_SIZE="$EXPECTED_MANIFEST_SIZE" \
  uv run --project "$REPO" python - <<'PY'
import hashlib, os, urllib.request
from urllib.parse import urlsplit
from campaigns.qwen38_flagship_hillclimb_20261122.publication.tool import (
    MANIFEST_NAME, _download, _public_url, _validated_manifest, _verify_object,
)

class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None

base = os.environ["PUBLIC_BASE"]
if urlsplit(base).scheme != "https":
    raise SystemExit("PUBLIC_BASE must use HTTPS")
opener = urllib.request.build_opener(NoRedirect()).open
raw = _download(_public_url(base, MANIFEST_NAME), opener=opener)
expected_size = int(os.environ["EXPECTED_MANIFEST_SIZE"])
expected_sha = os.environ["EXPECTED_MANIFEST_SHA256"]
if len(raw) != expected_size:
    raise SystemExit(f"public manifest size mismatch: expected {expected_size}, got {len(raw)}")
actual_sha = hashlib.sha256(raw).hexdigest()
if actual_sha != expected_sha:
    raise SystemExit(f"public manifest SHA-256 mismatch: expected {expected_sha}, got {actual_sha}")
manifest = _validated_manifest(raw)
for item in manifest["files"]:
    _verify_object(_public_url(base, item["path"]), item, opener=opener)
print(f"verify complete: {len(manifest['files'])} files, {sum(x['size'] for x in manifest['files'])} bytes, manifest {actual_sha}")
PY
```

The destination must be a new prefix. Publication uses only immutable `copyto` operations, uploads payloads first, and uploads the manifest last. Verification performs unauthenticated HTTPS GETs without redirects, pins the public manifest to the exact local byte count and SHA-256, then checks every object's exact byte count and SHA-256 digest.

For an independent check, run the same credential-free verification block from a machine or network that has no R2 credentials. Any authentication prompt, 401/403, redirect, non-HTTPS URL, public-manifest mismatch, object-size mismatch, or object-digest mismatch is a blocker.

## 9. Stop compute only after verification

Do **not** stop or terminate either RunPod pod or Lambda from this runbook. First retain:

- matching Lambda and auxiliary RunPod remote/local transfer inventories;
- derived frozen manifest/item-lock containing exactly the canonical 13 evaluations and recording the verified Math-200 exclusion;
- `curation-manifest.json` with exactly 52 requested provider cells split 11/22/19;
- `assembly-manifest.json` and materialized metadata;
- complete evidence and item rows;
- `benchmark_spec.yaml` plus its passing checksum;
- deterministic local publication manifest checksum;
- successful unauthenticated verification of every public object from an independent environment.

Only after all checks pass should an operator use each provider's normal stop command or console. Prefer stop/pause over terminate/delete until the public artifact has been independently downloaded and verified. Record the verification timestamp, public manifest SHA-256, operator, and all RunPod pod IDs (`ir9vyw84cpfqia`, `b45xken903ve7j`, `y5f6opsz2f3i6s`, and `tlslbkvyj6ehls`) in the campaign log before stopping compute.

## Blockers that must not be papered over

- Any of the three provider roots is still writing results, scores, shards, maps, or pins.
- The derived frozen manifest or item lock is not exactly the curator's canonical 13-eval order, lacks exclusion provenance, or includes `parity_math200@off`.
- The original Math-200 population is not an exact ordered item-ID/prompt-digest prefix of Math-500.
- `curation-manifest.json` does not contain exactly 52 cells split `lambda=11`, `runpod_aux=22`, `runpod=19`.
- A RowLog is torn, a shard is unreadable, or score/result keys differ.
- Any of the three exact map artifacts or records is absent, ambiguous, or has an unverified ID.
- Either frozen task-pin digest differs from the values above.
- Metadata contains placeholders, unresolved values, false provider provenance, non-timezone timestamps, or a non-public/non-HTTPS URL.
- Evidence is partial, retries remain pending, or any locked item lacks a finite score in any arm.
- Local manifests are non-deterministic.
- Public verification is authenticated, incomplete, redirected to credentials, or checksum-inexact.
