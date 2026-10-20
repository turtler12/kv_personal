#!/usr/bin/env python3
"""Fit a preliminary real-weight Qwen3.5-9B -> Qwen3.8-27B stage-1 map.

The default run selects 24 pinned FineWeb documents with the pinned Qwen3.8
receiver tokenizer, captures the source model first, unloads it, then streams the
same exact token IDs through the receiver.  This keeps only one model resident at
a time and stores resumable source caches under ``--work-dir``.

Example::

    python tools/fit_qwen35_stage1.py \
      --output artifacts/qwen35-9b-to-qwen38-27b-prelim.safetensors \
      --device cuda:0 --documents 24 --sequence-length 256 --offline
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

SOURCE = "qwen35-9B"
TARGET = "qwen38-27B"
TOKENIZER_NAMESPACE = "qwen35-stage1-prelim-v1"


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="Qwen35Map artifact path")
    parser.add_argument(
        "--work-dir",
        type=Path,
        help="resumable source captures (default: .<output stem>-work beside output)",
    )
    parser.add_argument("--documents", type=int, default=24, help="preliminary fit documents, 16..32")
    parser.add_argument("--sequence-length", type=int, default=256)
    parser.add_argument("--scan-limit", type=int, default=10_000)
    parser.add_argument("--band-width", type=int, default=2)
    parser.add_argument("--ridge-alpha", type=float, default=1e-4)
    parser.add_argument("--chunk", type=int, default=256, help="prefill query chunk size")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument(
        "--stats-device",
        help="float64 sufficient-statistics device (default: --device for a fast GPU fit)",
    )
    parser.add_argument("--offline", action="store_true", help="require pinned snapshots locally")
    parser.add_argument(
        "--tokens-json",
        type=Path,
        help="reuse an exact JSON list of receiver-tokenized document ID lists instead of FineWeb selection",
    )
    parser.add_argument("--overwrite", action="store_true", help="replace an existing final artifact")
    return parser


def _validate_args(args: argparse.Namespace) -> None:
    if not 16 <= args.documents <= 32:
        raise ValueError("--documents must be between 16 and 32 for the preliminary fitter")
    if args.sequence_length <= 0 or args.chunk <= 0 or args.scan_limit <= 0:
        raise ValueError("sequence length, chunk, and scan limit must be positive")
    if args.band_width <= 0:
        raise ValueError("band width must be positive")
    if args.ridge_alpha < 0:
        raise ValueError("ridge alpha must be non-negative")
    if args.output.exists() and not args.overwrite:
        raise FileExistsError(f"output exists: {args.output}; pass --overwrite to replace it")


def _git_commit() -> str | None:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parents[1],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _layer_types(count: int) -> tuple[str, ...]:
    from kvt.qwen35_map import ATTENTION, LINEAR

    return tuple(ATTENTION if (index + 1) % 4 == 0 else LINEAR for index in range(count))


def _geometry(value: Any) -> Any:
    from kvt.qwen35_fit import HybridGeometry

    return HybridGeometry(
        attention_heads=value.kv_heads,
        attention_head_dim=value.head_dim,
        linear_qk_heads=value.linear_num_key_heads,
        linear_value_heads=value.linear_num_value_heads,
        linear_head_dim=value.linear_value_head_dim,
        conv_kernel_size=value.linear_conv_kernel_dim,
    )


def _load_documents(args: argparse.Namespace, tokenizer: Any) -> list[list[int]]:
    if args.tokens_json is not None:
        rows = json.loads(args.tokens_json.read_text())
        if not isinstance(rows, list) or any(not isinstance(row, list) for row in rows):
            raise ValueError("--tokens-json must contain a JSON list of token-ID lists")
        documents = [[int(token) for token in row] for row in rows]
        if len(documents) != args.documents:
            raise ValueError(
                f"--tokens-json has {len(documents)} documents, expected --documents={args.documents}"
            )
        if any(len(row) != args.sequence_length for row in documents):
            raise ValueError("every --tokens-json document must equal --sequence-length")
        return documents

    from kvt.calibration import CalibrationSpec, select_calibration_tokens

    spec = CalibrationSpec(
        train_sequences=args.documents,
        selection_prompts=0,
        sequence_length=args.sequence_length,
        capture_stride=1,
        scan_limit=args.scan_limit,
        namespace=TOKENIZER_NAMESPACE,
    )
    train, selection = select_calibration_tokens(spec, tokenizer)
    if selection or len(train) != args.documents:
        raise RuntimeError("calibration selector returned an unexpected document split")
    return train


def _log(event: str, **values: Any) -> None:
    print(json.dumps({"event": event, **values}, sort_keys=True), flush=True)


def _collect_model_memory() -> None:
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _save_source(path: Path, cache: Any) -> None:
    import torch

    from kvt.qwen35_fit import cache_payload

    temporary = path.with_name(f".{path.name}.tmp")
    torch.save(cache_payload(cache), temporary)
    temporary.replace(path)


def _load_source(path: Path) -> Any:
    import torch

    from kvt.qwen35_fit import cache_from_payload

    return cache_from_payload(torch.load(path, map_location="cpu", weights_only=True))


def main() -> int:
    args = _parser().parse_args()
    _validate_args(args)
    if args.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"

    import torch

    from kvt.calibration import CalibrationSpec
    from kvt.qwen35 import prefill
    from kvt.qwen35_fit import (
        FIT_FORMAT,
        RIDGE_SCHEME,
        Qwen35Stage1Fitter,
        cache_to,
        token_ids_digest,
        write_json_atomic,
    )
    from kvt.qwen35_loader import TOKENIZER_MODEL_ID, TOKENIZER_REVISION, expected_geometry
    from kvt.qwen35_map import same_type_proportional_bands
    from kvt.registry import load_model, load_tokenizer, resolve

    stats_device = args.stats_device or args.device
    source_spec = resolve(SOURCE)
    target_spec = resolve(TARGET)
    source_registered = expected_geometry(source_spec)
    target_registered = expected_geometry(target_spec)
    source_types = _layer_types(source_registered.layers)
    target_types = _layer_types(target_registered.layers)
    bands = same_type_proportional_bands(source_types, target_types, width=args.band_width)

    tokenizer = load_tokenizer(TARGET)
    documents = _load_documents(args, tokenizer)
    token_digest = token_ids_digest(documents)
    work_dir = args.work_dir or args.output.parent / f".{args.output.stem}-work"
    source_dir = work_dir / "source-caches"
    source_dir.mkdir(parents=True, exist_ok=True)

    calibration = CalibrationSpec(
        train_sequences=args.documents,
        selection_prompts=0,
        sequence_length=args.sequence_length,
        capture_stride=1,
        scan_limit=args.scan_limit,
        namespace=TOKENIZER_NAMESPACE,
    )
    run_provenance = {
        "fit_format": FIT_FORMAT,
        "ridge_scheme": RIDGE_SCHEME,
        "pair": f"{SOURCE}-to-{TARGET}",
        "source": {"model_id": source_spec.model_id, "revision": source_spec.revision},
        "target": {"model_id": target_spec.model_id, "revision": target_spec.revision},
        "tokenizer": {"model_id": TOKENIZER_MODEL_ID, "revision": TOKENIZER_REVISION},
        "token_ids_sha256": token_digest,
        "document_lengths": [len(row) for row in documents],
        "documents": args.documents,
        "sequence_length": args.sequence_length,
        "calibration": calibration.to_dict(),
        "tokens_source": "fineweb" if args.tokens_json is None else "provided_json",
        "band_width": args.band_width,
        "source_layers": [list(band) for band in bands],
        "preserve_linear_phase": True,
        "linear_phase_count": 3,
        "ridge_alpha": args.ridge_alpha,
        "chunk": args.chunk,
        "model_dtype": args.dtype,
        "statistics_device": stats_device,
        "statistics_dtype": "float64",
        "code_commit": _git_commit(),
    }
    work_manifest = work_dir / "manifest.json"
    if work_manifest.exists():
        existing = json.loads(work_manifest.read_text())
        if existing != run_provenance:
            raise ValueError(
                f"work directory provenance mismatch: {work_manifest}; choose a fresh --work-dir"
            )
    else:
        write_json_atomic(work_manifest, run_provenance)
    write_json_atomic(work_dir / "tokens.json", {"documents": documents, "sha256": token_digest})

    missing = [index for index in range(args.documents) if not (source_dir / f"{index:03d}.pt").exists()]
    if missing:
        started = time.time()
        _log("load_source", model=SOURCE, missing_documents=len(missing))
        source_bundle = load_model(
            SOURCE, device=args.device, dtype=args.dtype, local_files_only=args.offline
        )
        for index in missing:
            doc_started = time.time()
            _, cache = prefill(source_bundle.model, documents[index], chunk=args.chunk)
            path = source_dir / f"{index:03d}.pt"
            _save_source(path, cache)
            _log(
                "source_captured",
                document=index,
                tokens=len(documents[index]),
                seconds=round(time.time() - doc_started, 3),
                path=str(path),
            )
        del source_bundle
        _collect_model_memory()
        _log("source_complete", seconds=round(time.time() - started, 3))
    else:
        _log("source_reused", documents=args.documents, work_dir=str(work_dir))

    fitter = Qwen35Stage1Fitter(
        source_layer_types=source_types,
        target_layer_types=target_types,
        source_layers=bands,
        source_geometry=_geometry(source_registered),
        target_geometry=_geometry(target_registered),
        stats_device=stats_device,
    )

    started = time.time()
    _log("load_target", model=TARGET)
    target_bundle = load_model(
        TARGET, device=args.device, dtype=args.dtype, local_files_only=args.offline
    )
    for index, ids in enumerate(documents):
        doc_started = time.time()
        source_cache = cache_to(_load_source(source_dir / f"{index:03d}.pt"), stats_device)
        _, target_cache = prefill(target_bundle.model, ids, chunk=args.chunk)
        target_cache = cache_to(target_cache, stats_device)
        fitter.update(source_cache, target_cache)
        del source_cache, target_cache
        _log(
            "paired_document_accumulated",
            document=index,
            tokens=len(ids),
            seconds=round(time.time() - doc_started, 3),
        )
    del target_bundle
    _collect_model_memory()
    _log("statistics_complete", seconds=round(time.time() - started, 3))

    artifact = fitter.solve(
        alpha=args.ridge_alpha,
        source_model_id=source_spec.model_id,
        source_revision=source_spec.revision,
        target_model_id=target_spec.model_id,
        target_revision=target_spec.revision,
        metadata=run_provenance,
        output_dtype=torch.float32,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    artifact.save(args.output)
    final_manifest = {
        **run_provenance,
        "artifact": str(args.output.resolve()),
        "artifact_digest": artifact.digest(),
        "weights": {
            name: {"shape": list(tensor.shape), "dtype": str(tensor.dtype)}
            for name, tensor in sorted(artifact.weights.items())
        },
        "fit_diagnostics": artifact.metadata["fit_diagnostics"],
    }
    manifest_path = args.output.with_name(f"{args.output.name}.json")
    write_json_atomic(manifest_path, final_manifest)
    _log(
        "complete",
        artifact=str(args.output),
        manifest=str(manifest_path),
        digest=artifact.digest(),
        weights=len(artifact.weights),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
