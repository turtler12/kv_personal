#!/usr/bin/env python3
"""Offline tokenizer/render preflight for the native four-model roster."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import sys
from typing import Any, Callable, Mapping, Sequence

SCHEMA = "four-model-native-roster-tokenizer-preflight/v2"
MAX_PREFIX = 1536
MAX_TOTAL = 2048
GENERATION_BUFFER = 32
MAX_GOLD_WITH_EOS = 8
VARIANTS = ("original", "counterfactual")
WEIGHT_SUFFIXES = (".safetensors", ".bin", ".pt", ".pth")
WEIGHT_INDEXES = {"model.safetensors.index.json", "pytorch_model.bin.index.json"}


class PreflightError(ValueError):
    """A bound input or tokenizer/rendering invariant failed."""


def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def binding(path: Path, expected_sha256: str) -> dict[str, Any]:
    resolved = path.resolve()
    if not resolved.is_file() or resolved.is_symlink():
        raise PreflightError(f"bound regular file missing: {resolved}")
    observed = file_sha256(resolved)
    if observed != expected_sha256:
        raise PreflightError(f"bound file hash changed: {resolved}")
    return {"path": str(resolved), "bytes": resolved.stat().st_size, "sha256": observed}


def _load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise PreflightError(f"cannot import renderer: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _production_dependencies(rendering_path: Path) -> tuple[Callable[[Path], Any], Any]:
    # These must precede imports of Transformers, Torch, TensorFlow, or Flax.
    os.environ["USE_TF"] = "0"
    os.environ["USE_FLAX"] = "0"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    from transformers import AutoTokenizer

    rendering = _load_module("native_roster_bound_rendering", rendering_path)

    def load(path: Path) -> Any:
        return AutoTokenizer.from_pretrained(
            str(path), use_fast=True, trust_remote_code=False, local_files_only=True
        )

    return load, rendering


def _artifact_files(model: Mapping[str, Any]) -> tuple[Path, list[Mapping[str, Any]], str]:
    root = Path(str(model.get("path")))
    artifact = model.get("artifact_manifest")
    if not isinstance(artifact, Mapping):
        raise PreflightError("model artifact manifest is missing")
    declared = artifact.get("manifest_sha256")
    body = dict(artifact)
    body.pop("manifest_sha256", None)
    if not isinstance(declared, str) or declared != canonical_sha256(body):
        raise PreflightError("model artifact manifest canonical hash changed")
    files = artifact.get("files")
    if not isinstance(files, list) or not files or any(not isinstance(item, Mapping) for item in files):
        raise PreflightError("model artifact file inventory changed")
    return root, files, declared


def _verify_tokenizer_files(model_id: str, model: Mapping[str, Any]) -> dict[str, Any]:
    root, files, artifact_sha = _artifact_files(model)
    verified = []
    for item in files:
        name = item.get("path")
        if not isinstance(name, str):
            raise PreflightError(f"{model_id} artifact path changed")
        if name in WEIGHT_INDEXES or name.endswith(WEIGHT_SUFFIXES):
            continue
        path = root / name
        if not path.is_file():
            raise PreflightError(f"{model_id} tokenizer/config file missing: {path}")
        observed = file_sha256(path)
        if path.stat().st_size != item.get("bytes") or observed != item.get("sha256"):
            raise PreflightError(f"{model_id} tokenizer/config binding changed: {name}")
        verified.append({"path": name, "bytes": path.stat().st_size, "sha256": observed})
    required = {"config.json", "generation_config.json", "tokenizer_config.json"}
    if not required <= {item["path"] for item in verified}:
        raise PreflightError(f"{model_id} required tokenizer/config files are absent")
    return {
        "root": str(root.resolve()),
        "identity": model.get("identity"),
        "artifact_manifest_sha256": artifact_sha,
        "verified_files": verified,
    }


def _primary_eos(root: Path, tokenizer: Any) -> tuple[int, list[int]]:
    value = json.loads((root / "generation_config.json").read_text()).get("eos_token_id")
    accepted = value if isinstance(value, list) else [value]
    if (
        not accepted
        or any(isinstance(item, bool) or not isinstance(item, int) or item < 0 for item in accepted)
        or len(set(accepted)) != len(accepted)
    ):
        raise PreflightError("generation config EOS inventory changed")
    vocabulary = len(tokenizer)
    if any(item >= vocabulary for item in accepted):
        raise PreflightError("generation config EOS is outside tokenizer vocabulary")
    return int(accepted[0]), [int(item) for item in accepted]


def _ids(value: Sequence[Any]) -> list[int]:
    result = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, int):
            raise PreflightError("rendered token IDs must be integers")
        result.append(item)
    return result


def _answer_tail(tokenizer: Any, rendered: Mapping[str, Any], answer: str) -> list[int]:
    prompt = _ids([*rendered["prefix_ids"], *rendered["suffix_ids"]])
    full = _ids(tokenizer.encode(
        str(rendered["prefix"]) + str(rendered["suffix"]) + answer,
        add_special_tokens=False,
    ))
    if full[: len(prompt)] != prompt or len(full) <= len(prompt):
        raise PreflightError("answer changes the rendered prompt seam")
    return full[len(prompt):]


def _validate_data(value: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    if value.get("schema") != "four-model-native-roster-preflight-data/v1":
        raise PreflightError("data schema changed")
    body = dict(value)
    claimed = body.pop("payload_sha256", None)
    if claimed != canonical_sha256(body):
        raise PreflightError("data canonical hash changed")
    main = value.get("cases")
    parity = value.get("parity_cases")
    if not isinstance(main, list) or len(main) != 64 or not isinstance(parity, list) or len(parity) != 4:
        raise PreflightError("data case inventory changed")
    wrappers = [*main, *parity]
    for wrapper in wrappers:
        if (
            not isinstance(wrapper, Mapping)
            or set(wrapper) != {"case_id", "split", "category", "record_count", "case"}
            or not isinstance(wrapper.get("case"), Mapping)
            or wrapper.get("case_id") != wrapper["case"].get("id")
        ):
            raise PreflightError("data case wrapper changed")
    if len({wrapper["case_id"] for wrapper in wrappers}) != 68:
        raise PreflightError("data case IDs are not unique")
    return wrappers


def run_preflight(
    *,
    manifest_path: Path,
    data_path: Path,
    rendering_path: Path,
    aliases: Sequence[str],
    code_sha256: str,
    manifest_sha256: str,
    data_sha256: str,
    rendering_sha256: str,
    tokenizer_loader: Callable[[Path], Any] | None = None,
    rendering_module: Any | None = None,
) -> dict[str, Any]:
    bound = {
        "code": binding(Path(__file__), code_sha256),
        "manifest": binding(manifest_path, manifest_sha256),
        "data": binding(data_path, data_sha256),
        "rendering": binding(rendering_path, rendering_sha256),
    }
    manifest = json.loads(manifest_path.read_text())
    data = json.loads(data_path.read_text())
    wrappers = _validate_data(data)
    models = manifest.get("models")
    if not isinstance(models, Mapping):
        raise PreflightError("manifest model inventory changed")
    if not aliases or len(set(aliases)) != len(aliases) or any(alias not in models for alias in aliases):
        raise PreflightError("requested alias inventory changed")
    tokenizer_bindings = {
        alias: _verify_tokenizer_files(alias, models[alias]) for alias in aliases
    }
    if tokenizer_loader is None or rendering_module is None:
        production_loader, production_rendering = _production_dependencies(rendering_path)
        tokenizer_loader = production_loader if tokenizer_loader is None else tokenizer_loader
        rendering_module = production_rendering if rendering_module is None else rendering_module
    assert tokenizer_loader is not None
    assert rendering_module is not None
    records = []
    failures = []
    unequal = []
    model_summaries: dict[str, Any] = {}
    for alias in aliases:
        root = Path(tokenizer_bindings[alias]["root"])
        tokenizer = tokenizer_loader(root)
        primary_eos, accepted_eos = _primary_eos(root, tokenizer)
        maximum = {"prefix_tokens": 0, "total_tokens_with_buffer": 0, "gold_tokens_with_eos": 0}
        model_failures = []
        for wrapper in wrappers:
            case = wrapper["case"]
            variants: dict[str, Any] = {}
            for variant in VARIANTS:
                rendered = rendering_module.render_case(
                    tokenizer, case, counterfactual=(variant == "counterfactual")
                )
                required = {"prefix", "suffix", "empty", "prefix_ids", "suffix_ids", "empty_ids"}
                if not required <= set(rendered):
                    raise PreflightError("renderer output schema changed")
                prefix = _ids(rendered["prefix_ids"])
                suffix = _ids(rendered["suffix_ids"])
                empty = _ids(rendered["empty_ids"])
                answer_key = "counterfactual_answer" if variant == "counterfactual" else "answer"
                answer = _answer_tail(tokenizer, rendered, str(case[answer_key]))
                gold = [*answer, primary_eos]
                total = len(prefix) + len(suffix) + len(gold) + GENERATION_BUFFER
                checks = {
                    "prefix_within_limit": len(prefix) <= MAX_PREFIX,
                    "total_with_buffer_within_limit": total <= MAX_TOTAL,
                    "gold_with_eos_within_limit": 0 < len(gold) <= MAX_GOLD_WITH_EOS,
                }
                for name, passed in checks.items():
                    if not passed:
                        failure = {"model_id": alias, "case_id": wrapper["case_id"], "variant": variant, "check": name}
                        failures.append(failure)
                        model_failures.append(failure)
                maximum["prefix_tokens"] = max(maximum["prefix_tokens"], len(prefix))
                maximum["total_tokens_with_buffer"] = max(maximum["total_tokens_with_buffer"], total)
                maximum["gold_tokens_with_eos"] = max(maximum["gold_tokens_with_eos"], len(gold))
                variants[variant] = {
                    "prefix_tokens": len(prefix),
                    "prefix_ids_sha256": canonical_sha256(prefix),
                    "suffix_tokens": len(suffix),
                    "suffix_ids_sha256": canonical_sha256(suffix),
                    "empty_tokens": len(empty),
                    "empty_ids_sha256": canonical_sha256(empty),
                    "answer_tokens": len(answer),
                    "answer_ids_sha256": canonical_sha256(answer),
                    "gold_tokens_with_primary_eos": len(gold),
                    "gold_ids_sha256": canonical_sha256(gold),
                    "total_tokens_with_generation_buffer": total,
                    "checks": checks,
                }
            pair = {
                "prefix_tokens_equal": variants["original"]["prefix_tokens"] == variants["counterfactual"]["prefix_tokens"],
                "suffix_ids_equal": variants["original"]["suffix_ids_sha256"] == variants["counterfactual"]["suffix_ids_sha256"],
                "empty_ids_equal": variants["original"]["empty_ids_sha256"] == variants["counterfactual"]["empty_ids_sha256"],
            }
            pair["future_transfer_geometry_equal"] = all(pair.values())
            record = {
                "model_id": alias,
                "case_id": wrapper["case_id"],
                "split": wrapper["split"],
                "category": wrapper["category"],
                "record_count": wrapper["record_count"],
                "variants": variants,
                "paired_geometry": pair,
            }
            records.append(record)
            if not pair["future_transfer_geometry_equal"]:
                unequal.append({
                    "model_id": alias,
                    "case_id": wrapper["case_id"],
                    "paired_geometry": pair,
                })
        model_summaries[alias] = {
            "identity": models[alias].get("identity"),
            "artifact_manifest_sha256": tokenizer_bindings[alias]["artifact_manifest_sha256"],
            "verified_tokenizer_config_files": len(tokenizer_bindings[alias]["verified_files"]),
            "primary_eos_id": primary_eos,
            "accepted_eos_ids": accepted_eos,
            "cases": len(wrappers),
            "renders": len(wrappers) * 2,
            "maxima": maximum,
            "native_failures": len(model_failures),
            "paired_geometry_unequal": sum(
                item["model_id"] == alias for item in unequal
            ),
        }
    return {
        "schema": SCHEMA,
        "status": "PASS" if not failures else "FAIL_NATIVE_LIMIT_OR_SEAM",
        "bindings": bound,
        "environment": {
            "python": platform.python_version(),
            "USE_TF": "0",
            "USE_FLAX": "0",
            "CUDA_VISIBLE_DEVICES": "",
            "offline": True,
        },
        "aliases": list(aliases),
        "limits": {
            "maximum_prefix_tokens": MAX_PREFIX,
            "maximum_total_tokens_including_generation_buffer": MAX_TOTAL,
            "generation_buffer_tokens": GENERATION_BUFFER,
            "maximum_gold_tokens_including_primary_eos": MAX_GOLD_WITH_EOS,
        },
        "counts": {
            "main_cases": 64,
            "parity_cases": 4,
            "cases": 68,
            "variants_per_case": 2,
            "models": len(aliases),
            "renders": len(records) * 2,
            "paired_geometry_checks": len(records),
        },
        "tokenizer_bindings": tokenizer_bindings,
        "models": model_summaries,
        "records": records,
        "failures": failures,
        "paired_geometry_unequal": unequal,
        "native_ready": not failures,
        "future_transfer_geometry_ready": not unequal,
        "model_weights_loaded": False,
        "gpu_used": False,
        "quality_certified": False,
        "training_authorized": False,
    }


def write_new(path: Path, value: Mapping[str, Any]) -> None:
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w") as stream:
        json.dump(dict(value), stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--rendering", type=Path, required=True)
    parser.add_argument("--aliases", nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--code-sha256", required=True)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--data-sha256", required=True)
    parser.add_argument("--rendering-sha256", required=True)
    args = parser.parse_args()
    result = run_preflight(
        manifest_path=args.manifest,
        data_path=args.data,
        rendering_path=args.rendering,
        aliases=args.aliases,
        code_sha256=args.code_sha256,
        manifest_sha256=args.manifest_sha256,
        data_sha256=args.data_sha256,
        rendering_sha256=args.rendering_sha256,
    )
    write_new(args.output, result)
    print(json.dumps({
        "output": str(args.output.resolve()),
        "status": result["status"],
        "native_ready": result["native_ready"],
        "future_transfer_geometry_ready": result["future_transfer_geometry_ready"],
        "counts": result["counts"],
    }, sort_keys=True))
    if not result["native_ready"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
