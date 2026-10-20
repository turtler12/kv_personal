#!/usr/bin/env python3
"""Compare real-weight Qwen3.5 hybrid-state mapper artifacts on held-out prompts.

The command loads the exact pinned Qwen3.5-9B source, Qwen3.8-27B receiver, and
receiver tokenizer, then evaluates one or more structured mapper artifacts on the
canonical generic-mix stage-1 selection split and generic-selfstudy stage-2
held-out split.  Reports include receiver-boundary KL, native source/receiver and
zero-state controls, state NRMSE/cosine by slot family, greedy entropy/collapse,
and every feasible requested receiver-native tail.

Example::

    python tools/qwen35_mapper_diagnostics.py \
      --map stage1=artifacts/qwen35-stage1.safetensors \
      --map stage2=artifacts/qwen35-stage2.safetensors \
      --native-tail 1 --native-tail 1024 \
      --generic-prefix-tokens 1024 --generic-prefix-tokens 8192 \
      --output results/qwen35-mapper-diagnostics.json --offline

``--native-tail 1`` is the pure mapped M0 arm: the receiver processes only the
mandatory final boundary token.  A longer requested tail is recorded as skipped
for prompts too short to support it.  The output excludes timestamps and timing
measurements and is written as canonical sorted JSON with artifact digests.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

SOURCE = "qwen35-9B"
TARGET = "qwen38-27B"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--map",
        action="append",
        required=True,
        metavar="[LABEL=]PATH",
        help="Qwen35Map artifact; repeat to compare artifacts",
    )
    parser.add_argument("--output", required=True, help="JSON path, or '-' for stdout")
    parser.add_argument("--source-device", default="cuda:0")
    parser.add_argument("--target-device", default="cuda:1")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument(
        "--compute-dtype",
        choices=("auto", "float32", "bfloat16", "float16"),
        default="float32",
        help="mapper accumulation dtype",
    )
    parser.add_argument(
        "--offline", action="store_true", help="require pinned snapshots locally"
    )
    parser.add_argument("--source-chunk", type=int)
    parser.add_argument("--target-chunk", type=int)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument(
        "--native-tail",
        action="append",
        type=int,
        dest="native_tails",
        help="receiver prompt tokens after mapping; repeat (default: 1 and 1024)",
    )
    parser.add_argument(
        "--generic-prompts",
        type=int,
        default=32,
        help="generic-mix held-out documents, 0..32",
    )
    parser.add_argument(
        "--generic-prefix-tokens",
        action="append",
        type=int,
        dest="generic_prefix_tokens",
        help="generic-mix prefix length; repeat (default: 1024)",
    )
    parser.add_argument(
        "--generic-draw-tokens",
        type=int,
        default=32_768,
        help="eligibility/selection length preserving the canonical held-out documents",
    )
    parser.add_argument(
        "--selfstudy-prompts",
        type=int,
        default=100,
        help="generic-selfstudy held-out prompts, 0..100",
    )
    parser.add_argument(
        "--state-chunk-elements",
        type=int,
        default=1_048_576,
        help="bounded chunk size for state metric accumulation",
    )
    return parser


def _parse_maps(values: list[str]) -> list[tuple[str, Path]]:
    parsed: list[tuple[str, Path]] = []
    labels: set[str] = set()
    for value in values:
        if "=" in value:
            label, raw_path = value.split("=", 1)
            label = label.strip()
        else:
            raw_path = value
            label = Path(raw_path).stem
        path = Path(raw_path).expanduser().resolve()
        if not label:
            raise ValueError(f"mapper label must not be empty: {value!r}")
        if label in labels:
            raise ValueError(f"duplicate mapper label: {label!r}")
        if not path.is_file():
            raise FileNotFoundError(f"mapper artifact does not exist: {path}")
        labels.add(label)
        parsed.append((label, path))
    return sorted(parsed, key=lambda item: item[0])


def _compute_dtype(name: str) -> Any | None:
    if name == "auto":
        return None
    import torch

    return {
        "float32": torch.float32,
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
    }[name]


def _text_sha256(value: str | None) -> str | None:
    return None if value is None else hashlib.sha256(value.encode("utf-8")).hexdigest()


def _tokenizer_record(tokenizer: Any) -> dict[str, Any]:
    from kvt.qwen35_loader import TOKENIZER_MODEL_ID, TOKENIZER_REVISION

    backend = getattr(tokenizer, "backend_tokenizer", None)
    backend_json = (
        backend.to_str() if backend is not None and hasattr(backend, "to_str") else None
    )
    special = {
        name: getattr(tokenizer, name, None)
        for name in (
            "bos_token_id",
            "eos_token_id",
            "pad_token_id",
            "unk_token_id",
        )
    }
    return {
        "model_id": TOKENIZER_MODEL_ID,
        "revision": TOKENIZER_REVISION,
        "loaded_name_or_path": getattr(tokenizer, "name_or_path", None),
        "backend_json_sha256": _text_sha256(backend_json),
        "chat_template_sha256": _text_sha256(getattr(tokenizer, "chat_template", None)),
        "special_token_ids": special,
        "vocab_size": int(len(tokenizer)),
    }


def _validate_args(args: argparse.Namespace) -> None:
    if args.max_new_tokens < 0:
        raise ValueError("--max-new-tokens must be non-negative")
    for name in ("source_chunk", "target_chunk"):
        value = getattr(args, name)
        if value is not None and value <= 0:
            raise ValueError(f"--{name.replace('_', '-')} must be positive")
    if args.state_chunk_elements <= 0:
        raise ValueError("--state-chunk-elements must be positive")
    if not 0 <= args.generic_prompts <= 32:
        raise ValueError("--generic-prompts must be between 0 and 32")
    if not 0 <= args.selfstudy_prompts <= 100:
        raise ValueError("--selfstudy-prompts must be between 0 and 100")
    if args.generic_prompts == 0 and args.selfstudy_prompts == 0:
        raise ValueError("at least one held-out prompt source must be enabled")
    if args.generic_draw_tokens < 2:
        raise ValueError("--generic-draw-tokens must be at least 2")
    tails = args.native_tails or [1, 1024]
    if any(value <= 0 for value in tails):
        raise ValueError("--native-tail values must be positive")
    prefixes = args.generic_prefix_tokens or [1024]
    if args.generic_prompts and (
        any(value < 2 for value in prefixes) or max(prefixes) > args.generic_draw_tokens
    ):
        raise ValueError(
            "--generic-prefix-tokens must be at least 2 and no greater than --generic-draw-tokens"
        )


def _progress(event: str, **values: Any) -> None:
    print(
        json.dumps({"event": event, **values}, sort_keys=True),
        file=sys.stderr,
        flush=True,
    )


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    _validate_args(args)
    maps = _parse_maps(args.map)
    if args.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"

    import torch
    import transformers

    from kvt.qwen35_continue import validate_artifact_pair
    from kvt.qwen35_diagnostics import (
        ArtifactInput,
        COLLAPSE_DEFINITION,
        SCHEMA,
        canonical_json,
        evaluate_prompt,
        file_sha256,
        load_heldout_prompt_cases,
        prompt_manifest_digest,
        summarize_results,
        write_json,
    )
    from kvt.qwen35_map import load as load_map
    from kvt.registry import load_model

    torch.manual_seed(0)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(0)

    _progress("load_models", source=SOURCE, target=TARGET)
    source = load_model(
        SOURCE,
        device=args.source_device,
        dtype=args.dtype,
        local_files_only=args.offline,
    )
    target = load_model(
        TARGET,
        device=args.target_device,
        dtype=args.dtype,
        local_files_only=args.offline,
    )

    artifacts: list[ArtifactInput] = []
    for label, path in maps:
        artifact = load_map(path)
        validate_artifact_pair(artifact, source, target)
        artifacts.append(
            ArtifactInput(
                label=label,
                path=path,
                artifact=artifact,
                digest=artifact.digest(),
                file_sha256=file_sha256(path),
            )
        )
        _progress("loaded_mapper", label=label, artifact_digest=artifacts[-1].digest)

    native_tails = sorted(set(args.native_tails or [1, 1024]))
    generic_prefixes = sorted(set(args.generic_prefix_tokens or [1024]))
    prompts = load_heldout_prompt_cases(
        target.tokenizer,
        generic_prompts=args.generic_prompts,
        generic_prefix_tokens=generic_prefixes,
        generic_draw_tokens=args.generic_draw_tokens,
        selfstudy_prompts=args.selfstudy_prompts,
    )
    _progress(
        "loaded_prompts",
        prompts=len(prompts),
        manifest_digest=prompt_manifest_digest(prompts),
    )

    rows = []
    for index, case in enumerate(prompts):
        _progress(
            "evaluate_prompt",
            prompt=index + 1,
            total=len(prompts),
            corpus=case.corpus,
            prompt_id=case.prompt_id,
            prompt_tokens=len(case.token_ids),
        )
        rows.append(
            evaluate_prompt(
                source.model,
                target.model,
                target.tokenizer,
                artifacts,
                case,
                native_tail_tokens=native_tails,
                max_new_tokens=args.max_new_tokens,
                source_chunk=args.source_chunk,
                target_chunk=args.target_chunk,
                compute_dtype=_compute_dtype(args.compute_dtype),
                state_chunk_elements=args.state_chunk_elements,
            )
        )

    report = {
        "schema": SCHEMA,
        "models": {
            "source": {
                "name": SOURCE,
                "model_id": source.spec.model_id,
                "revision": source.spec.revision,
                "device": args.source_device,
            },
            "receiver": {
                "name": TARGET,
                "model_id": target.spec.model_id,
                "revision": target.spec.revision,
                "device": args.target_device,
            },
        },
        "receiver_tokenizer": _tokenizer_record(target.tokenizer),
        "runtime": {
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "dtype": args.dtype,
            "mapper_compute_dtype": args.compute_dtype,
            "seed": 0,
        },
        "configuration": {
            "source_chunk": args.source_chunk,
            "target_chunk": args.target_chunk,
            "max_new_tokens": args.max_new_tokens,
            "native_tail_tokens": native_tails,
            "generic_prompts": args.generic_prompts,
            "generic_prefix_tokens": generic_prefixes,
            "generic_draw_tokens": args.generic_draw_tokens,
            "selfstudy_prompts": args.selfstudy_prompts,
            "state_chunk_elements": args.state_chunk_elements,
        },
        "definitions": {
            "boundary_kl": "full-vocabulary forward KL(receiver native || candidate) after the complete prompt",
            "state_nrmse": "sqrt(sum squared error / sum squared native receiver state)",
            "state_cosine": "global Frobenius cosine against native receiver state",
            "native_tail": "number of trailing prompt tokens replayed by the receiver, including the final boundary token",
            "zero_state": "receiver processes only the final prompt token at its absolute position on an empty native cache",
            "collapse": COLLAPSE_DEFINITION,
        },
        "artifacts": [artifact.record() for artifact in artifacts],
        "prompt_manifest": {
            "digest": prompt_manifest_digest(prompts),
            "prompts": len(prompts),
            "cases": [case.record() for case in prompts],
        },
        "results": rows,
        "summary": summarize_results(rows),
    }

    if args.output == "-":
        sys.stdout.write(canonical_json(report))
    else:
        write_json(args.output, report)
        print(
            json.dumps(
                {
                    "output": str(Path(args.output).resolve()),
                    "schema": SCHEMA,
                    "prompt_manifest_digest": report["prompt_manifest"]["digest"],
                    "artifact_digests": {
                        artifact.label: artifact.digest for artifact in artifacts
                    },
                },
                sort_keys=True,
            ),
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
