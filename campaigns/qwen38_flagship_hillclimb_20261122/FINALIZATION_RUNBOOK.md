# Finalization runbook

This runbook is intentionally non-destructive. Run it only after the TP2 host executor has returned successfully. The required corrected tooling ancestry is `3156c86a95e33363c232c3ff494a9ddb40940eb6` (`Fix post-TP2 TP1 shard wiring`), which contains campaign compute commit `9ca27a70b15a5349c7be55c3c5801588727074a4` in its ancestry. The deployed `TOOLING_COMMIT` must be the repository's current full `HEAD` and must descend from both required commits. Do not substitute the pre-fix conductor. The sequence below preserves the actual completed TP2 execution root, splits it into immutable base-only and shard-only roots containing exactly six canonical files each, prepares the complete post-TP2 workflow, executes only the generated and reviewed local scoring/audit script, and then continues to deterministic publication. It does not resume jobs, start remote work, alter provider roots, stop pods, or mutate remote objects. Every generated path must be new.

## Required operator inputs

Set these values explicitly. Do not guess map run keys, pod IDs, commits, timestamps, or the public URL.

```bash
set -euo pipefail

export REPO=/Users/medha/.jcode/scratch/qwen38-flagship-hillclimb
export RUNPOD_KVT=/workspace/kvt                   # durable root for maps/task pins, pod ir9vyw84cpfqia
export RUNPOD_RECOVERY_A=/workspace/qwen38-recovery/main/kvt-recovery-a
export RUNPOD_RECOVERY_B=/workspace/qwen38-recovery/auxb/kvt-recovery-b
export RUNPOD_RECOVERY_C=/workspace/qwen38-recovery/main/kvt-recovery-c
export RUNPOD_AUX_KVT='/workspace/qwen38-finalization-20261123/runpod-aux-root-v2' # verified auxiliary result root
export LAMBDA_KVT='/workspace/qwen38-finalization-20261123/lambda-root-v1' # verified local immutable Lambda root
export TP2_EXECUTOR_OUTPUT='/workspace/qwen38-tp2-executor-output-20261123' # actual successful executor --output-dir
export TP2_EXECUTION_ROOT='/workspace/qwen38-tp2-execution-root-20261123' # actual completed executor --kvt-root; do not rebuild
export TP2_PRESERVED_ROOT='/workspace/qwen38-tp2-execution-preserved-20261123-v1'
export TP2_BASE_ROOT='/workspace/qwen38-tp2-base-only-20261123-v1'
export TP2_SHARD_ROOT='/workspace/qwen38-tp2-shard-only-20261123-v1'
export TP2_PRESERVATION_RECORD='/workspace/qwen38-tp2-preservation-record-20261123-v1'
export TP1_ROOT='/Users/medha/.jcode/scratch/qwen38-highctx-tp1-preserved-20261123-v1'
export TP2_PLAN="$REPO/campaigns/qwen38_flagship_hillclimb_20261122/tp2-blocked-plan-20261123.json"
export WORK=/workspace/finalize-qwen38-20261123    # MUST NOT EXIST
export FINAL_MANIFEST='/Users/medha/.jcode/scratch/qwen38-final-contract-v2-20261123/manifest-v2.json'
export FINAL_ITEM_LOCK='/Users/medha/.jcode/scratch/qwen38-final-contract-v2-20261123/item-lock-v2.json'
export PRELIMINARY_EXACT_OVERLAY_SPEC='/workspace/qwen38-preliminary-exact-overlays.json' # reviewed fixed ten-cell exact spec
export POST_TP2_WORKSPACE="$WORK/post-tp2-prepared"
export RUNPOD_FINAL_KVT="$WORK/runpod-final-kvt"
export R2_DEST='r2:BUCKET/PUBLIC_PREFIX'            # new immutable prefix, no trailing slash
export PUBLIC_BASE='https://PUBLIC_HOST/PUBLIC_PREFIX' # same prefix, public and credential-free
export EXTERNAL_MAP_INVENTORY="$WORK/external-map-objects.json" # exact three-map publication inventory

# Real campaign metadata, obtained from provider/job records rather than placeholders.
export CAMPAIGN_COMMIT='9ca27a70b15a5349c7be55c3c5801588727074a4'
export REQUIRED_TOOLING_COMMIT='3156c86a95e33363c232c3ff494a9ddb40940eb6'
export TOOLING_COMMIT="$(git -C "$REPO" rev-parse HEAD)"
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

## 1. Pin ancestry and verify the completed TP2 executor state

```bash
cd "$REPO"
test "$(git rev-parse HEAD)" = "$TOOLING_COMMIT"
test "$(git rev-parse "$TOOLING_COMMIT")" = "$TOOLING_COMMIT"
git merge-base --is-ancestor "$REQUIRED_TOOLING_COMMIT" "$TOOLING_COMMIT"
git merge-base --is-ancestor "$CAMPAIGN_COMMIT" "$TOOLING_COMMIT"
test "$CAMPAIGN_COMMIT" = 9ca27a70b15a5349c7be55c3c5801588727074a4
test "$REQUIRED_TOOLING_COMMIT" = 3156c86a95e33363c232c3ff494a9ddb40940eb6
test ! -e "$WORK"
test -f "$TP2_EXECUTOR_OUTPUT/summary.json"
test -f "$TP2_EXECUTOR_OUTPUT/sha256-inventory.json"
test -d "$TP2_EXECUTION_ROOT/results"
test -f "$TP2_PLAN"
test -f "$FINAL_ITEM_LOCK"
test -f "$FINAL_MANIFEST"
test -d "$TP1_ROOT/results"
test -d "$LAMBDA_KVT/results"
test -d "$RUNPOD_AUX_KVT/results"
for root in "$RUNPOD_RECOVERY_A" "$RUNPOD_RECOVERY_B" "$RUNPOD_RECOVERY_C"; do
  test -d "$root/results"
done
test -f "$PRELIMINARY_EXACT_OVERLAY_SPEC"

uv run python - "$TP2_EXECUTOR_OUTPUT/summary.json" <<'PY'
import json, sys
summary = json.load(open(sys.argv[1]))
if summary.get("format") != "qwen38-tp2-host-execution-summary-v1":
    raise SystemExit("wrong TP2 executor summary format")
if summary.get("planned_logical") != 391 or summary.get("completed_logical") != 391:
    raise SystemExit(f"TP2 logical coverage is not exactly 391/391: {summary}")
if summary.get("logical_coverage_exact") is not True:
    raise SystemExit("TP2 executor did not report exact logical coverage")
if not isinstance(summary.get("emergent_retry_rows"), int) or summary["emergent_retry_rows"] < 0:
    raise SystemExit("TP2 executor emergent retry count is malformed")
PY

uv run python - "$FINAL_MANIFEST" "$FINAL_ITEM_LOCK" <<'PY'
import json, sys
from campaigns.qwen38_flagship_hillclimb_20261122.curate_provider_results import ALL_EVALS
manifest, lock = (json.load(open(path)) for path in sys.argv[1:])
if list(manifest.get("datasets", {})) != [eval_id.removesuffix("@off") for eval_id in ALL_EVALS]:
    raise SystemExit("exact manifest is not in canonical 13-eval order")
if lock.get("schema_version") != 2 or list(lock.get("evals", {})) != list(ALL_EVALS):
    raise SystemExit("exact item lock is not the canonical executable schema-v2 lock")
selection = lock.get("selection")
if not isinstance(selection, dict) or selection.get("kind") != "pair_items_of":
    raise SystemExit("exact item lock lacks executable pair_items_of provenance")
exclusions = lock.get("derivation", {}).get("exclusions")
if not isinstance(exclusions, list) or len(exclusions) != 1 or exclusions[0].get("eval_id") != "parity_math200@off":
    raise SystemExit("exact item lock lacks the sole Math-200 exclusion")
PY

# A successful non-preflight executor writes summary.json only after its final
# still_pending check is empty. Re-run the current executor in preflight-only
# mode against the completed root if there is any doubt about provenance. Do
# not infer completion from file counts alone and do not continue from a failed
# or interrupted executor invocation.
```

The `391/391` summary gate and successful executor exit jointly prove that no planned logical unit and no emergent retry remains pending. `emergent_retry_rows` is a count of retry rows that were completed, not a pending count.

## 2. Preserve the actual TP2 execution root and split exact base/shard inputs

```bash
test ! -e "$TP2_PRESERVED_ROOT"
test ! -e "$TP2_BASE_ROOT"
test ! -e "$TP2_SHARD_ROOT"
test ! -e "$TP2_PRESERVATION_RECORD"
mkdir "$TP2_PRESERVATION_RECORD"

# Preserve the actual completed root byte-for-byte. Never rebuild it from the
# frozen plan and never point later steps back at a live executor root.
cp -a "$TP2_EXECUTION_ROOT" "$TP2_PRESERVED_ROOT"
(
  cd "$TP2_EXECUTION_ROOT"
  find . -type f -print0 | LC_ALL=C sort -z | xargs -0 shasum -a 256
) > "$TP2_PRESERVATION_RECORD/execution-root.source.sha256"
(
  cd "$TP2_PRESERVED_ROOT"
  find . -type f -print0 | LC_ALL=C sort -z | xargs -0 shasum -a 256
) > "$TP2_PRESERVATION_RECORD/execution-root.preserved.sha256"
cmp "$TP2_PRESERVATION_RECORD/execution-root.source.sha256" \
    "$TP2_PRESERVATION_RECORD/execution-root.preserved.sha256"

uv run python campaigns/qwen38_flagship_hillclimb_20261122/materialize_tp2_preserved_roots.py \
  --execution-root "$TP2_PRESERVED_ROOT" \
  --plan "$TP2_PLAN" \
  --base-destination "$TP2_BASE_ROOT" \
  --shard-destination "$TP2_SHARD_ROOT"

test "$(find "$TP2_BASE_ROOT" -type f | wc -l | tr -d ' ')" = 6
test "$(find "$TP2_SHARD_ROOT" -type f | wc -l | tr -d ' ')" = 6
test "$(find "$TP2_BASE_ROOT" -type f -name '*.shard*.jsonl' | wc -l | tr -d ' ')" = 0
test "$(find "$TP2_SHARD_ROOT" -type f ! -name '*.shard0.jsonl' | wc -l | tr -d ' ')" = 0
```

The materializer independently validates exact `391` logical completion, canonical headers, duplicate IDs, unexpected shards, symlinks, and the one permitted header-only DevEval LongBench2 base synthesis. It refuses existing destinations. The two output roots must contain exactly six regular files each.

## 3. Prepare, review, execute, and audit the exact post-TP2 workflow

```bash
test "$RUNPOD_RECOVERY_A" != "$RUNPOD_RECOVERY_B"
test "$RUNPOD_RECOVERY_A" != "$RUNPOD_RECOVERY_C"
test "$RUNPOD_RECOVERY_B" != "$RUNPOD_RECOVERY_C"
test ! -e "$POST_TP2_WORKSPACE"
test ! -e "$RUNPOD_FINAL_KVT"

mkdir "$WORK"
uv run python campaigns/qwen38_flagship_hillclimb_20261122/post_tp2_conductor.py \
  --item-lock "$FINAL_ITEM_LOCK" \
  --lambda-root "$LAMBDA_KVT" \
  --runpod-aux-root "$RUNPOD_AUX_KVT" \
  --recovery-a "$RUNPOD_RECOVERY_A" \
  --recovery-b "$RUNPOD_RECOVERY_B" \
  --recovery-c "$RUNPOD_RECOVERY_C" \
  --tp2-base-root "$TP2_BASE_ROOT" \
  --tp1-root /Users/medha/.jcode/scratch/qwen38-highctx-tp1-preserved-20261123-v1 \
  --tp2-shard-root "$TP2_SHARD_ROOT" \
  --preliminary-exact-spec "$PRELIMINARY_EXACT_OVERLAY_SPEC" \
  --workspace "$POST_TP2_WORKSPACE" \
  --destination "$RUNPOD_FINAL_KVT"

test -f "$POST_TP2_WORKSPACE/conductor.json"
test -f "$POST_TP2_WORKSPACE/preservation.json"
test -f "$POST_TP2_WORKSPACE/prepared.sha256"
test -x "$POST_TP2_WORKSPACE/run-reviewed-post-tp2.sh"
test ! -e "$POST_TP2_WORKSPACE/exact-audit.json"
test ! -e "$RUNPOD_FINAL_KVT"

uv run python - "$POST_TP2_WORKSPACE/conductor.json" "$POST_TP2_WORKSPACE/merged-overlay-spec.json" <<'PY'
import json, sys
conductor, overlays = (json.load(open(path)) for path in sys.argv[1:])
expected = {
    "status": "prepared", "remote_actions": 0, "published": False,
    "runpod_owned_cells": 19, "replaced_high_context_cells": 6,
    "high_context_cells": 6, "merged_overlay_cells": 16,
}
for key, value in expected.items():
    if conductor.get(key) != value:
        raise SystemExit(f"wrong conductor {key}: {conductor.get(key)!r} != {value!r}")
cells = overlays.get("cells")
if overlays.get("format") != "qwen38-provider-overlay-spec-v1" or not isinstance(cells, list) or len(cells) != 16:
    raise SystemExit("merged overlay is not the exact 16-cell allowlist")
if [cell.get("mode") for cell in cells] != ["exact"] * 10 + ["shard"] * 6:
    raise SystemExit("merged overlay is not exact ten exact plus six shard cells")
if any(cell.get("provider") != "runpod" for cell in cells):
    raise SystemExit("merged overlay contains non-runpod ownership")
PY

# Stop here for operator review. The generated script is local-only and contains
# the exact overlay, six exact scoring calls, deterministic scored inventory,
# and the final provider audit. Inspect it in full before execution.
cat "$POST_TP2_WORKSPACE/run-reviewed-post-tp2.sh"
sh -n "$POST_TP2_WORKSPACE/run-reviewed-post-tp2.sh"

# Execute exactly the reviewed generated script. Do not copy commands out,
# insert --execute elsewhere, or point it at different roots.
bash "$POST_TP2_WORKSPACE/run-reviewed-post-tp2.sh"

test -d "$RUNPOD_FINAL_KVT/results"
test -f "$POST_TP2_WORKSPACE/scored.sha256"
test -f "$POST_TP2_WORKSPACE/scored.sha256.sha256"
test -f "$POST_TP2_WORKSPACE/exact-audit.json"
test -f "$POST_TP2_WORKSPACE/exact-audit.sha256"
shasum -a 256 -c "$POST_TP2_WORKSPACE/exact-audit.sha256"

uv run python - "$POST_TP2_WORKSPACE/exact-audit.json" <<'PY'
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

The conductor inventories every immutable input, assembles the corrected TP1+TP2 high-context lanes, strips and rebuilds the exact 19-cell main RunPod root, and emits the fixed 16-cell overlay. The audit validates exact canonical IDs, retry completion, one finite configured score per item, and the exact provider split `lambda=11`, `runpod_aux=22`, `runpod=19`. Do not curate, assemble final outputs, or publish if any gate fails.

## 4. Curate the exact provider-owned result cells

The curator selects by validated RowLog headers, not filenames. At commit `9ca27a7` it requires exactly 52 cells: 11 Lambda receiver-native cells, 22 `runpod_aux` generic/frozen-DevEval mapped cells across those same short evaluations, and 19 main `runpod` cells consisting of BCB mapped on all 13 evaluations, generic/frozen-DevEval mapped on MRCR and LongBench v2, and receiver-native on those two long evaluations. Duplicate or missing requested cells, torn RowLogs, symlinks, shard errors, and score/result-key mismatches fail closed.

```bash
test ! -e "$WORK/curated-kvt"
uv run python campaigns/qwen38_flagship_hillclimb_20261122/curate_provider_results.py \
  --lambda-root "$LAMBDA_KVT" \
  --runpod-aux-root "$RUNPOD_AUX_KVT" \
  --runpod-root "$RUNPOD_FINAL_KVT" \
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
test ! -e "$WORK/metadata-template.json"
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
                "root": os.environ["RUNPOD_FINAL_KVT"],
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

When the three `map.safetensors` objects cannot be staged safely, create `EXTERNAL_MAP_INVENTORY` in the exact
`kvt-campaign-external-objects-v1` format documented in `publication/README.md`. It must contain exactly those three map
paths and no other files. Convert each metadata `artifact` to the following strict declaration using the matching inventory
entry and the SHA-256 of the inventory file itself:

```json
{
  "path": "maps/PAIR/RUN_KEY/map.safetensors",
  "bytes": 123456789,
  "sha256": "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
  "external": "preverified",
  "external_inventory_sha256": "lowercase_sha256_of_the_exact_inventory_file"
}
```

The external mode is map-only and all-or-nothing. Records, task pins, results, scores, and pipeline metadata remain local
and are byte-verified. Assembly rejects extra inventory entries, mixed local/external maps, duplicate map IDs, mismatched
paths/sizes/digests, or a changed inventory checksum. It deliberately omits map bytes even if an input root contains them.

## 7. Assemble, extract evidence, and build the benchmark spec

```bash
test ! -e "$WORK/final-kvt"
test ! -e "$WORK/campaign-metadata.json"
test ! -e "$WORK/evidence"
test ! -e "$WORK/benchmark_spec.yaml"
test ! -e "$WORK/benchmark_spec.yaml.sha256"
uv run python campaigns/qwen38_flagship_hillclimb_20261122/assemble_results.py \
  --root "$WORK/curated-kvt" \
  --output-root "$WORK/final-kvt" \
  --metadata-template "$WORK/metadata-template.json" \
  --metadata-output "$WORK/campaign-metadata.json" \
  --repo-root "$REPO" \
  --external-inventory "$EXTERNAL_MAP_INVENTORY"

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
  --external-inventory "$EXTERNAL_MAP_INVENTORY" \
  --output "$WORK/benchmark_spec.yaml"

sha256sum --check "$WORK/benchmark_spec.yaml.sha256"
```

The extractor must run without repeated `--eval`, so exactly the 13 derived frozen populations, all three maps, receiver-native, every score, and every retry state are required.

## 8. Build the publication tree and prove determinism

The publication root keeps KVT-relative paths at its top level because the benchmark spec records those paths. It also includes evidence, frozen pins, metadata, assembly/curation manifests, and the deterministic spec checksum.

```bash
test ! -e "$WORK/publication"
test ! -e "$WORK/publication-manifest.1.json"
test ! -e "$WORK/publication-manifest.2.json"
test ! -e "$WORK/publication-manifest.sha256"
mkdir "$WORK/publication"
cp -a "$WORK/final-kvt/." "$WORK/publication/"
mkdir -p "$WORK/publication/evidence" "$WORK/publication/frozen" "$WORK/publication/campaign"
cp -p "$WORK/evidence/evidence.json" "$WORK/evidence/items.jsonl" "$WORK/publication/evidence/"
cp -p "$FINAL_ITEM_LOCK" "$WORK/publication/frozen/item-lock.json"
cp -p "$FINAL_MANIFEST" "$WORK/publication/frozen/manifest.json"
cp -p "$WORK/campaign-metadata.json" "$WORK/benchmark_spec.yaml" \
      "$WORK/benchmark_spec.yaml.sha256" "$POST_TP2_WORKSPACE/exact-audit.json" \
      "$POST_TP2_WORKSPACE/conductor.json" "$POST_TP2_WORKSPACE/preservation.json" \
      "$WORK/publication/campaign/"

# Generate the manifest twice and demand byte-identical output.
uv run python - <<'PY' > "$WORK/publication-manifest.1.json"
import json, os
from pathlib import Path
from campaigns.qwen38_flagship_hillclimb_20261122.publication.tool import build_manifest, _load_external_inventory
_, external = _load_external_inventory(Path(os.environ["EXTERNAL_MAP_INVENTORY"]))
print(json.dumps(build_manifest(Path(os.environ["WORK"]) / "publication", external), indent=2, sort_keys=True))
PY
uv run python - <<'PY' > "$WORK/publication-manifest.2.json"
import json, os
from pathlib import Path
from campaigns.qwen38_flagship_hillclimb_20261122.publication.tool import build_manifest, _load_external_inventory
_, external = _load_external_inventory(Path(os.environ["EXTERNAL_MAP_INVENTORY"]))
print(json.dumps(build_manifest(Path(os.environ["WORK"]) / "publication", external), indent=2, sort_keys=True))
PY
cmp "$WORK/publication-manifest.1.json" "$WORK/publication-manifest.2.json"
sha256sum "$WORK/publication-manifest.1.json" > "$WORK/publication-manifest.sha256"
```

Do not put `publication-manifest.json` inside the source tree. The publication tool reserves that name and uploads its deterministic manifest last as the commit marker.

## 9. Publish immutably and verify without credentials

```bash
uv run python campaigns/qwen38_flagship_hillclimb_20261122/publication/tool.py publish \
  "$WORK/publication" "$R2_DEST" \
  --external-inventory "$EXTERNAL_MAP_INVENTORY"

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

The destination must be a new prefix. External-object publication fails if it is nonempty, overlaps the source prefix, uses a different rclone remote, contains unsafe/duplicate/local-overlap paths, or disagrees with a source object's exact size. Large external objects are copied within R2 with immutable server-side `copyto`; local small payloads are uploaded normally. Publication uploads all payloads first and the combined deterministic manifest last. Verification performs unauthenticated HTTPS GETs without redirects, pins the public manifest to the exact local byte count and SHA-256, then checks every object's exact byte count and SHA-256 digest.

For an independent check, run the same credential-free verification block from a machine or network that has no R2 credentials. Any authentication prompt, 401/403, redirect, non-HTTPS URL, public-manifest mismatch, object-size mismatch, or object-digest mismatch is a blocker.

## 10. Stop compute only after verification

Do **not** stop or terminate either RunPod pod or Lambda from this runbook. First retain:

- the executor `391/391` summary, preserved-root matching inventories, and exact six-file base/shard roots;
- `preservation.json`, `conductor.json`, the reviewed generated script, and its scored inventory;
- exact frozen manifest/item-lock containing the canonical 13 evaluations and the verified Math-200 exclusion;
- the merged overlay spec with exactly 16 cells and `exact-audit.json` with provider cells split 11/22/19;
- `curation-manifest.json` with exactly 52 requested provider cells split 11/22/19;
- `assembly-manifest.json` and materialized metadata;
- complete evidence and item rows;
- `benchmark_spec.yaml` plus its passing checksum;
- deterministic local publication manifest checksum;
- successful unauthenticated verification of every public object from an independent environment.

Only after all checks pass should an operator use each provider's normal stop command or console. Prefer stop/pause over terminate/delete until the public artifact has been independently downloaded and verified. Record the verification timestamp, public manifest SHA-256, operator, and all RunPod pod IDs (`ir9vyw84cpfqia`, `b45xken903ve7j`, `y5f6opsz2f3i6s`, and `tlslbkvyj6ehls`) in the campaign log before stopping compute.

## Blockers that must not be papered over

- Any of the three provider roots is still writing results, scores, shards, maps, or pins.
- The executor summary is not exactly `391/391`, its invocation did not exit successfully, or an emergent retry remains pending.
- The actual completed TP2 execution root was not preserved byte-for-byte, or either materialized root does not contain exactly six canonical files.
- The corrected `3156c86a95e33363c232c3ff494a9ddb40940eb6` tooling or campaign ancestry is not pinned.
- The exact frozen manifest or item lock is not exactly the curator's canonical 13-eval order, lacks exclusion provenance, or includes `parity_math200@off`.
- The original Math-200 population is not an exact ordered item-ID/prompt-digest prefix of Math-500.
- The conductor does not emit exactly 16 overlays ordered as ten exact plus six shard cells, or the generated local script was not reviewed intact before execution.
- `curation-manifest.json` does not contain exactly 52 cells split `lambda=11`, `runpod_aux=22`, `runpod=19`.
- A RowLog is torn, a shard is unreadable, or score/result keys differ.
- Any of the three exact map artifacts or records is absent, ambiguous, or has an unverified ID.
- Either frozen task-pin digest differs from the values above.
- Metadata contains placeholders, unresolved values, false provider provenance, non-timezone timestamps, or a non-public/non-HTTPS URL.
- Evidence is partial, retries remain pending, or any locked item lacks a finite score in any arm.
- Local manifests are non-deterministic.
- Public verification is authenticated, incomplete, redirected to credentials, or checksum-inexact.
