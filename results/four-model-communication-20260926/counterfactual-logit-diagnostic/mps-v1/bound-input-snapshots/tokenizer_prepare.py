"""Prepare frozen CPU-only tokenization for the counterfactual logit diagnostic."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence


SCHEMA = "counterfactual-logit-tokenization/v1"
PRIMARY_EOS_ID = 32007
EXPECTED_PAD_ID = 32000
SOURCE_MODEL = "qwen3"
TARGET_MODEL = "phi3"
ROOT = Path(__file__).resolve().parents[3]
RESULTS = ROOT / "results/four-model-communication-20260926"
DIAGNOSTIC = RESULTS / "counterfactual-logit-diagnostic"
SELECTION = DIAGNOSTIC / "selection.json"
MEMORY4_CONFIG = RESULTS / "mps-qwen-phi-train-multiquery-v1-memory4/config.json"
RENDERER = ROOT / "research/router/research/real_kv_transfer/mesh_rendering.py"
DEFAULT_OUTPUT = DIAGNOSTIC / "tokenization-v1.json"


def canonical_bytes(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")


def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def binding(path: Path, *, expected: str | None = None) -> dict[str, Any]:
    actual = file_sha256(path)
    if expected is not None and actual != expected:
        raise ValueError(f"binding hash mismatch for {path}: {actual} != {expected}")
    return {"path": str(path.resolve()), "sha256": actual, "bytes": path.stat().st_size}


def ids_record(ids: Sequence[int]) -> dict[str, Any]:
    values = [int(value) for value in ids]
    if not values:
        raise ValueError("token ID arrays must be non-empty")
    return {"ids": values, "count": len(values), "sha256": canonical_sha256(values)}


def _answer_tail(tokenizer: Any, rendered: Mapping[str, Any], answer: str) -> list[int]:
    prompt_ids = [*rendered["prefix_ids"], *rendered["suffix_ids"]]
    completed = list(
        tokenizer.encode(
            str(rendered["prefix"]) + str(rendered["suffix"]) + answer,
            add_special_tokens=False,
        )
    )
    if completed[: len(prompt_ids)] != prompt_ids or len(completed) <= len(prompt_ids):
        raise ValueError("answer boundary changes native context prompt tokens")
    return [int(value) for value in completed[len(prompt_ids) :]]


def _empty_answer_tail(tokenizer: Any, rendered: Mapping[str, Any], answer: str) -> list[int]:
    empty_ids = [int(value) for value in rendered["empty_ids"]]
    completed = list(
        tokenizer.encode(str(rendered["empty"]) + answer, add_special_tokens=False)
    )
    if completed[: len(empty_ids)] != empty_ids or len(completed) <= len(empty_ids):
        raise ValueError("answer boundary changes native no-context prompt tokens")
    return [int(value) for value in completed[len(empty_ids) :]]


def checked_answer_content_ids(
    tokenizer: Any,
    context_renderings: Sequence[Mapping[str, Any]],
    empty_rendering: Mapping[str, Any],
    answer: str,
) -> list[int]:
    candidates = [_answer_tail(tokenizer, rendered, answer) for rendered in context_renderings]
    candidates.append(_empty_answer_tail(tokenizer, empty_rendering, answer))
    if any(candidate != candidates[0] for candidate in candidates[1:]):
        raise ValueError("teacher content IDs differ across context boundaries")
    return candidates[0]


def _geometry_side(
    rendered: Mapping[str, Any],
    *,
    layers: int,
    kv_heads: int,
    head_dim: int,
    content_width: int,
    dtype: str,
) -> dict[str, Any]:
    prefix_ids = [int(value) for value in rendered["prefix_ids"]]
    suffix_ids = [int(value) for value in rendered["suffix_ids"]]
    empty_ids = [int(value) for value in rendered["empty_ids"]]
    positions = list(range(len(prefix_ids)))
    value: dict[str, Any] = {
        "cache_shape": [2, layers, 1, kv_heads, len(prefix_ids), head_dim],
        "content_shape": [layers, len(prefix_ids), content_width],
        "prefix_token_count": len(prefix_ids),
        "dtype": dtype,
        "content_dtype": "float32",
        "token_positions": positions,
        "token_positions_sha256": canonical_sha256(positions),
        "semantic_coordinates_sha256": canonical_sha256(rendered["geometry"]),
        "prefix_ids": prefix_ids,
        "prefix_ids_sha256": canonical_sha256(prefix_ids),
        "question_suffix_ids": suffix_ids,
        "question_suffix_sha256": canonical_sha256(suffix_ids),
        "empty_ids": empty_ids,
        "empty_ids_sha256": canonical_sha256(empty_ids),
    }
    value["geometry_sha256"] = canonical_sha256(value)
    return value


def _validate_geometry_pair(original: Mapping[str, Any], counterfactual: Mapping[str, Any]) -> None:
    for key in (
        "cache_shape",
        "content_shape",
        "prefix_token_count",
        "dtype",
        "content_dtype",
        "token_positions",
    ):
        if original[key] != counterfactual[key]:
            raise ValueError(f"counterfactual rendering changed predeclared geometry field {key}")


def _load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object in {path}")
    return value


def _required_int(value: Any, label: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError(f"{label} must be an integer")
    return value


def _model_facts(model: Mapping[str, Any]) -> tuple[Path, dict[str, Any], dict[str, Any]]:
    path = Path(str(model["path"])).resolve()
    config = _load_json(path / "config.json")
    generation = _load_json(path / "generation_config.json")
    return path, config, generation


def _artifact_hashes(model: Mapping[str, Any]) -> dict[str, str]:
    return {
        str(item["path"]): str(item["sha256"])
        for item in model["artifact_manifest"]["files"]
    }


def _bind_model_files(
    bindings: dict[str, Any], label: str, model: Mapping[str, Any], path: Path
) -> None:
    hashes = _artifact_hashes(model)
    for filename in (
        "config.json",
        "generation_config.json",
        "tokenizer.json",
        "tokenizer.model",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "added_tokens.json",
    ):
        artifact = path / filename
        if filename in hashes:
            bindings[f"{label}_{filename.replace('.', '_')}"] = binding(
                artifact, expected=hashes[filename]
            )


def prepare_manifest() -> dict[str, Any]:
    selection = _load_json(SELECTION)
    if selection.get("schema") != "counterfactual-logit-diagnostic/v1/selection":
        raise ValueError("unexpected selection schema")
    cases = selection.get("cases")
    if not isinstance(cases, list) or len(cases) != 32:
        raise ValueError("frozen selection must contain exactly 32 cases")

    memory = _load_json(MEMORY4_CONFIG)
    source_model = memory["models"][SOURCE_MODEL]
    target_model = memory["models"][TARGET_MODEL]
    source_path, source_config, source_generation = _model_facts(source_model)
    target_path, target_config, target_generation = _model_facts(target_model)

    expected_source = (36, 8, 128)
    observed_source = (
        source_config.get("num_hidden_layers"),
        source_config.get("num_key_value_heads"),
        source_config.get("head_dim"),
    )
    expected_target = (32, 32, 96)
    observed_target = (
        target_config.get("num_hidden_layers"),
        target_config.get("num_key_value_heads"),
        _required_int(target_config.get("hidden_size"), "target hidden_size")
        // _required_int(target_config.get("num_attention_heads"), "target attention heads"),
    )
    if observed_source != expected_source or observed_target != expected_target:
        raise ValueError(
            f"model geometry changed: source={observed_source}, target={observed_target}"
        )
    if target_config.get("vocab_size") != 32064 or target_config.get("pad_token_id") != 32000:
        raise ValueError("Phi vocabulary or pad token changed")
    raw_stop_value = target_generation.get("eos_token_id")
    raw_values = raw_stop_value if isinstance(raw_stop_value, list) else [raw_stop_value]
    raw_stops = [_required_int(value, "generation stop ID") for value in raw_values]
    accepted_stops = [value for value in raw_stops if value != EXPECTED_PAD_ID]
    if not accepted_stops or accepted_stops[0] != PRIMARY_EOS_ID:
        raise ValueError("Phi primary EOS is not the first accepted generation stop")

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    sys.path.insert(0, str(RENDERER.parent))
    auto_tokenizer = importlib.import_module("transformers").AutoTokenizer
    render_case = importlib.import_module("mesh_rendering").render_case

    source_tokenizer = auto_tokenizer.from_pretrained(
        source_path, local_files_only=True, trust_remote_code=False
    )
    target_tokenizer = auto_tokenizer.from_pretrained(
        target_path, local_files_only=True, trust_remote_code=False
    )

    prepared_cases: list[dict[str, Any]] = []
    for case in cases:
        source_rendered = {
            variant: render_case(source_tokenizer, case, counterfactual=(variant == "counterfactual"))
            for variant in ("original", "counterfactual")
        }
        target_rendered = {
            variant: render_case(target_tokenizer, case, counterfactual=(variant == "counterfactual"))
            for variant in ("original", "counterfactual")
        }
        for label, rendered in (("source", source_rendered), ("target", target_rendered)):
            if rendered["original"]["suffix_ids"] != rendered["counterfactual"]["suffix_ids"]:
                raise ValueError(f"{case['id']}: {label} question suffix differs by variant")
            if rendered["original"]["empty_ids"] != rendered["counterfactual"]["empty_ids"]:
                raise ValueError(f"{case['id']}: {label} no-context suffix differs by variant")

        original_content = checked_answer_content_ids(
            target_tokenizer,
            [target_rendered["original"], target_rendered["counterfactual"]],
            target_rendered["original"],
            str(case["answer"]),
        )
        counterfactual_content = checked_answer_content_ids(
            target_tokenizer,
            [target_rendered["original"], target_rendered["counterfactual"]],
            target_rendered["original"],
            str(case["counterfactual_answer"]),
        )
        geometry: dict[str, Any] = {}
        for variant in ("original", "counterfactual"):
            geometry[variant] = {
                "source": _geometry_side(
                    source_rendered[variant],
                    layers=36,
                    kv_heads=8,
                    head_dim=128,
                    content_width=2048,
                    dtype="float16",
                ),
                "target": _geometry_side(
                    target_rendered[variant],
                    layers=32,
                    kv_heads=32,
                    head_dim=96,
                    content_width=6144,
                    dtype="float16",
                ),
            }
        for side in ("source", "target"):
            _validate_geometry_pair(geometry["original"][side], geometry["counterfactual"][side])

        prepared_cases.append(
            {
                "case_id": str(case["id"]),
                "category": str(case["category"]),
                "gold": {
                    "original": {
                        "content_ids": original_content,
                        "content_count": len(original_content),
                        "content_sha256": canonical_sha256(original_content),
                    },
                    "counterfactual": {
                        "content_ids": counterfactual_content,
                        "content_count": len(counterfactual_content),
                        "content_sha256": canonical_sha256(counterfactual_content),
                    },
                },
                "suffix": ids_record(target_rendered["original"]["suffix_ids"]),
                "no_context_suffix": ids_record(target_rendered["original"]["empty_ids"]),
                "source_suffix": ids_record(source_rendered["original"]["suffix_ids"]),
                "source_no_context_suffix": ids_record(source_rendered["original"]["empty_ids"]),
                "geometry": geometry,
            }
        )

    bindings: dict[str, Any] = {
        "selection": binding(SELECTION),
        "memory4_config": binding(MEMORY4_CONFIG),
        "render_case": binding(RENDERER),
        "tokenizer_prepare": binding(Path(__file__).resolve()),
    }
    for name, item in selection["bindings"].items():
        bindings[f"selection_{name}"] = binding(
            Path(item["path"]), expected=str(item["sha256"])
        )
    _bind_model_files(bindings, "source", source_model, source_path)
    _bind_model_files(bindings, "target", target_model, target_path)

    manifest: dict[str, Any] = {
        "schema": SCHEMA,
        "bindings": bindings,
        "runtime": {
            "source_identity": source_model["identity"],
            "target_identity": target_model["identity"],
            "vocab_size": 32064,
            "primary_eos_id": PRIMARY_EOS_ID,
            "pad_token_id": EXPECTED_PAD_ID,
            "accepted_stop_ids": accepted_stops,
            "generation_stop_ids": raw_stops,
            "pad_stop_counts_as_eos": False,
            "dtype": "float16",
        },
        "cases": prepared_cases,
    }
    manifest["tokenization_sha256"] = canonical_sha256(manifest)
    validate_manifest(manifest, verify_bindings=True)
    return manifest


def validate_manifest(manifest: Mapping[str, Any], *, verify_bindings: bool) -> None:
    if manifest.get("schema") != SCHEMA:
        raise ValueError("unexpected tokenization schema")
    body = dict(manifest)
    recorded = body.pop("tokenization_sha256", None)
    if recorded != canonical_sha256(body):
        raise ValueError("tokenization_sha256 mismatch")
    runtime = manifest.get("runtime")
    if not isinstance(runtime, Mapping) or runtime.get("vocab_size") != 32064:
        raise ValueError("invalid target vocabulary size")
    if runtime.get("primary_eos_id") != PRIMARY_EOS_ID or runtime.get("pad_token_id") != EXPECTED_PAD_ID:
        raise ValueError("invalid target EOS/pad configuration")
    stops = runtime.get("accepted_stop_ids")
    if not isinstance(stops, list) or not stops or stops[0] != PRIMARY_EOS_ID or EXPECTED_PAD_ID in stops:
        raise ValueError("invalid accepted stop IDs")
    if runtime.get("generation_stop_ids") != [32007, 32001, 32000]:
        raise ValueError("invalid native generation stop IDs")
    cases = manifest.get("cases")
    if not isinstance(cases, list) or len(cases) != 32:
        raise ValueError("tokenization manifest must contain exactly 32 cases")
    for case in cases:
        for field in ("suffix", "no_context_suffix", "source_suffix", "source_no_context_suffix"):
            record = case[field]
            if record["count"] != len(record["ids"]) or record["sha256"] != canonical_sha256(record["ids"]):
                raise ValueError(f"{case['case_id']}: invalid {field}")
        for gold in case["gold"].values():
            if gold["content_count"] != len(gold["content_ids"]) or gold["content_sha256"] != canonical_sha256(gold["content_ids"]):
                raise ValueError(f"{case['case_id']}: invalid gold content")
        for variant in ("original", "counterfactual"):
            for side in ("source", "target"):
                geometry = case["geometry"][variant][side]
                unsigned = dict(geometry)
                geometry_sha = unsigned.pop("geometry_sha256", None)
                if geometry_sha != canonical_sha256(unsigned):
                    raise ValueError(f"{case['case_id']}: invalid {variant} {side} geometry digest")
                if geometry["prefix_token_count"] != len(geometry["prefix_ids"]):
                    raise ValueError(f"{case['case_id']}: invalid prefix count")
                if geometry["token_positions"] != list(range(geometry["prefix_token_count"])):
                    raise ValueError(f"{case['case_id']}: invalid token positions")
        for side in ("source", "target"):
            _validate_geometry_pair(case["geometry"]["original"][side], case["geometry"]["counterfactual"][side])
    if verify_bindings:
        for name, item in manifest["bindings"].items():
            path = Path(item["path"])
            if not path.is_file() or file_sha256(path) != item["sha256"] or path.stat().st_size != item["bytes"]:
                raise ValueError(f"binding mismatch: {name}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "verify"))
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if args.mode == "prepare":
        if args.output.exists():
            raise FileExistsError(f"refusing to overwrite immutable manifest: {args.output}")
        manifest = prepare_manifest()
        args.output.write_bytes(canonical_bytes(manifest) + b"\n")
    else:
        validate_manifest(_load_json(args.output), verify_bindings=True)
    print(json.dumps({"output": str(args.output), "sha256": file_sha256(args.output)}))


if __name__ == "__main__":
    main()
