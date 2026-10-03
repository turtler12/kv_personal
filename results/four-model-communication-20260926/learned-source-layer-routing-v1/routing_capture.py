"""Capture the new routing cohort through the bound source-only capture helper."""
from __future__ import annotations

from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import re
from typing import Any, Callable, Mapping


PREPARED_SCHEMA = "learned-source-layer-routing-prepared/v1"
MANIFEST_SCHEMA = "learned-source-layer-routing-capture-manifest/v1"
SPLITS = ("optimization", "one_use_internal_validation")
VARIANTS = ("original", "counterfactual")
CATEGORIES = ("comparison", "lookup", "prose", "relation")


class CaptureError(ValueError):
    """The exact new cohort or its source evidence changed."""


def canonical_sha256(value: Any) -> str:
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_inventory(prepared: Mapping[str, Any]) -> list[dict[str, Any]]:
    body = {key: value for key, value in prepared.items() if key != "prepared_sha256"}
    if (prepared.get("schema") != PREPARED_SCHEMA
            or prepared.get("prepared_sha256") != canonical_sha256(body)):
        raise CaptureError("prepared schema or internal hash changed")
    pairs = prepared.get("pairs")
    if not isinstance(pairs, list) or len(pairs) != 64:
        raise CaptureError("exactly64 prepared pairs required")
    identities = [p.get("case_id") for p in pairs]
    if (any(not isinstance(i, str) or re.fullmatch(r"[A-Za-z0-9_-]+", i) is None
            for i in identities) or len(set(identities)) != 64):
        raise CaptureError("unsafe or duplicate case identity")
    cells = Counter((p.get("split"), p.get("category")) for p in pairs)
    if cells != Counter({(s, c): 8 for s in SPLITS for c in CATEGORIES}):
        raise CaptureError("split/category inventory changed")
    selection = prepared.get("selection", {})
    if selection.get("all_case_ids") != identities:
        raise CaptureError("capture order differs from frozen selection")
    for split in SPLITS:
        key = "optimization_case_ids" if split == "optimization" else "internal_validation_case_ids"
        if selection.get(key) != [p["case_id"] for p in pairs if p["split"] == split]:
            raise CaptureError("split selection differs from pair inventory")
    for pair in pairs:
        case = pair.get("case")
        if (not isinstance(case, dict) or case.get("id") != pair["case_id"]
                or case.get("question") != pair.get("question")
                or canonical_sha256(case) != pair.get("case_sha256")
                or set(pair.get("variants", {})) != set(VARIANTS)):
            raise CaptureError("case, question or variant binding changed")
        for variant in VARIANTS:
            v = pair["variants"][variant]
            if v.get("counterfactual") is not (variant == "counterfactual"):
                raise CaptureError("counterfactual flag changed")
            for kind, layers, width in (("source", 36, 2048), ("target", 32, 6144)):
                geometry = v[f"{kind}_geometry"]
                n = geometry["prefix_ids"]["count"]
                if (not isinstance(n, int) or isinstance(n, bool) or n <= 0
                        or geometry.get("content_shape") != [layers, n, width]
                        or geometry.get("content_dtype") != "float32"
                        or geometry.get("geometry_sha256") != canonical_sha256(
                            {k: x for k, x in geometry.items() if k != "geometry_sha256"})):
                    raise CaptureError("source/target geometry changed")
    return pairs


def raw_content_bytes(prepared: Mapping[str, Any]) -> int:
    return sum(math.prod(p["variants"][v]["source_geometry"]["content_shape"]) * 4
               for p in validate_inventory(prepared) for v in VARIANTS)


def capture_pairs(
    *, prepared: Mapping[str, Any], output: Path, runtime: Any,
    target_tokenizer: Any, campaign: Any, renderer: Any,
    capture_one: Callable[..., dict[str, Any]], execution: Mapping[str, Any],
    coverage_capture: Any,
) -> dict[str, Any]:
    """Capture128 source variants; caller owns admission, process and cleanup."""
    pairs = validate_inventory(prepared)
    if output.exists() or output.is_symlink():
        raise CaptureError("capture output already exists")
    evidence = coverage_capture._required_execution(execution, runtime)
    output.mkdir(parents=True, exist_ok=False)
    tensor_root = output / "captures"
    tensor_root.mkdir()
    captures: list[dict[str, Any]] = []
    committed = 0
    for pair in pairs:
        case_root = tensor_root / pair["case_id"]
        case_root.mkdir()
        # The bound helper's4GiB spool allowance is per case, including sidecars.
        # The driver separately admits the entire persistent corpus on disk.
        pair_committed = 0
        for variant in VARIANTS:
            v = pair["variants"][variant]
            flag = variant == "counterfactual"
            source = renderer.render_case(runtime.tokenizer, pair["case"], counterfactual=flag)
            target = renderer.render_case(target_tokenizer, pair["case"], counterfactual=flag)
            sg, tg = v["source_geometry"], v["target_geometry"]
            coverage_capture._validate_rendered(source, sg, f"{pair['case_id']}/{variant}/source")
            coverage_capture._validate_rendered(target, tg, f"{pair['case_id']}/{variant}/target")
            metadata = {
                "case_id": pair["case_id"], "category": pair["category"],
                "split": pair["split"], "variant": variant, "domain": "source",
                "model_identity": coverage_capture.SOURCE_IDENTITY,
                "geometry_sha256": sg["geometry_sha256"],
                "prepared_sha256": prepared["prepared_sha256"],
                "case_sha256": pair["case_sha256"],
                "question_sha256": canonical_sha256(pair["question"]),
                "source_geometry": sg, "target_geometry": tg,
                "semantic_geometry": {"source": source["geometry"], "target": target["geometry"]},
                "execution": evidence,
                "derivation": {
                    "kind": "source_prefill", "method": "source-prefill-content",
                    "prefix_ids_sha256": sg["prefix_ids"]["sha256"],
                    "model_artifacts_sha256": evidence["model_artifacts_sha256"],
                },
                "quality_certified": False,
            }
            destination = case_root / f"{variant}.pt"
            artifact = capture_one(runtime, source,
                {"content_shape": sg["content_shape"], "prefix_token_count": sg["prefix_ids"]["count"]},
                destination, metadata, campaign, committed_bytes=pair_committed)
            artifact = coverage_capture._artifact_record(artifact, sg, metadata)
            expected_bytes = math.prod(sg["content_shape"]) * 4
            if (artifact["bytes"] != expected_bytes or destination.is_symlink()
                    or not destination.is_file()
                    or Path(artifact["path"]).resolve() != destination.resolve()
                    or artifact["serialized_bytes"] != destination.stat().st_size
                    or artifact["file_sha256"] != _file_sha256(destination)):
                raise CaptureError("source artifact bytes, path or hash changed")
            committed += artifact["serialized_bytes"]
            pair_committed = artifact["committed_bytes"]
            captures.append({
                "case_id": pair["case_id"], "category": pair["category"],
                "split": pair["split"], "variant": variant, "artifact": artifact,
                "source_geometry": sg, "target_geometry": tg,
                "answer": v["answer"], "answer_boundary": v["answer_boundary"],
            })
    body = {
        "schema": MANIFEST_SCHEMA, "prepared_sha256": prepared["prepared_sha256"],
        "all_case_ids_sha256": canonical_sha256([p["case_id"] for p in pairs]),
        "execution": evidence, "case_count": 64, "capture_count": 128,
        "artifact_schema": coverage_capture.ARTIFACT_SCHEMA,
        "artifact_layout": "float32 [source_layer, source_token, key_then_value_width]",
        "native_source_execution_dtype": "float16",
        "raw_content_bytes": sum(c["artifact"]["bytes"] for c in captures),
        "serialized_tensor_bytes": committed, "captures": captures,
        "quality_certified": False, "promotion_allowed": False,
    }
    if body["raw_content_bytes"] != raw_content_bytes(prepared):
        raise CaptureError("capture storage geometry mismatch")
    manifest = {**body, "manifest_sha256": canonical_sha256(body)}
    with (output / "capture-manifest.json").open("x") as stream:
        json.dump(manifest, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    return manifest


def validate_capture_manifest(
    path: Path, *, prepared: Mapping[str, Any],
    verify_artifact: Callable[[str, dict[str, Any]], Any] | None = None,
) -> dict[str, Any]:
    pairs = validate_inventory(prepared)
    value = json.loads(path.read_text())
    body = {k: v for k, v in value.items() if k != "manifest_sha256"}
    if (value.get("schema") != MANIFEST_SCHEMA
            or value.get("manifest_sha256") != canonical_sha256(body)
            or value.get("prepared_sha256") != prepared["prepared_sha256"]
            or value.get("case_count") != 64 or value.get("capture_count") != 128
            or value.get("raw_content_bytes") != raw_content_bytes(prepared)
            or value.get("quality_certified") is not False
            or value.get("promotion_allowed") is not False):
        raise CaptureError("capture manifest identity or inventory changed")
    rows = value.get("captures", [])
    if (len(rows) != 128 or [(c.get("case_id"), c.get("variant")) for c in rows]
            != [(p["case_id"], v) for p in pairs for v in VARIANTS]):
        raise CaptureError("capture order or uniqueness changed")
    for pair_index, pair in enumerate(pairs):
        for variant in VARIANTS:
            index = 2 * pair_index + VARIANTS.index(variant)
            row, expected = rows[index], pair["variants"][variant]
            for key in ("source_geometry", "target_geometry", "answer", "answer_boundary"):
                if row.get(key) != expected[key]:
                    raise CaptureError("capture semantic evidence changed")
            if row.get("split") != pair["split"] or row.get("category") != pair["category"]:
                raise CaptureError("capture split/category changed")
            artifact = row.get("artifact")
            if not isinstance(artifact, dict):
                raise CaptureError("capture artifact missing")
            if verify_artifact is not None:
                verify_artifact(str(artifact.get("path")), artifact)
    return value
