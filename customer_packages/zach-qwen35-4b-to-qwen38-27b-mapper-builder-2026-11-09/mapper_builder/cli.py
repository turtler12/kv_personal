from __future__ import annotations

import argparse
import contextlib
import io
import json
import runpy
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import __version__
from .core import (
    SOURCE_GEOMETRY, SOURCE_MODEL_ID, SOURCE_NAME, SOURCE_REVISION, TARGET_NAME,
    fingerprint_tree, sha256_file, validate_config_dict, validate_target_files,
    validate_tokenizer_compatibility, write_json_atomic,
)
from .runtime import register


PROFILES: dict[str, dict[str, Any]] = {
    "smoke": {
        "documents": 16,
        "sequence_length": 128,
        "chunk": 128,
        "snapshot_stride": 0,
        "ridge_alpha": 1e-4,
        "stage2_steps": 10,
        "stage2_train_documents": 16,
        "stage2_heldout_documents": 4,
        "stage2_continuation_cap": 64,
        "stage2_context_length": 2048,
    },
    "standard": {
        "documents": 64,
        "sequence_length": 2048,
        "chunk": 512,
        "snapshot_stride": 512,
        "ridge_alpha": 0.01,
        "stage2_steps": 80,
        "stage2_train_documents": 128,
        "stage2_heldout_documents": 32,
        "stage2_continuation_cap": 512,
        "stage2_context_length": 16384,
    },
    # Closest customer-runnable profile to the validated 4B -> 27B campaign:
    # full-length calibration, rank-16 receiver-policy KL, 160 steps and early stop.
    "production": {
        "documents": 200,
        "sequence_length": 32768,
        "chunk": 8192,
        "snapshot_stride": 1024,
        "ridge_alpha": 0.01,
        "stage2_steps": 160,
        "stage2_train_documents": 384,
        "stage2_heldout_documents": 99,
        "stage2_continuation_cap": 1024,
        "stage2_context_length": 32768,
    },
}


class Tee(io.TextIOBase):
    def __init__(self, *streams: io.TextIOBase): self.streams = streams
    def write(self, value: str) -> int:
        for stream in self.streams:
            stream.write(value); stream.flush()
        return len(value)
    def flush(self) -> None:
        for stream in self.streams: stream.flush()


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="qwen-mapper-builder")
    p.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[3])
    p.add_argument("--target-checkpoint", type=Path, required=True)
    p.add_argument("--adapter", type=Path)
    p.add_argument(
        "--base-mapper",
        type=Path,
        help="validated general 4B-to-27B mapper used to warm-start stage 2; skips stage 1",
    )
    p.add_argument("--canonical-tokenizer-dir", type=Path)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--offline", action="store_true")
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("preflight")
    fit = sub.add_parser("fit")
    _fit_args(fit)
    val = sub.add_parser("validate")
    _validate_args(val)
    all_cmd = sub.add_parser("all")
    _fit_args(all_cmd); _validate_args(all_cmd)
    return p


def _fit_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--profile", choices=tuple(PROFILES), default="production")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--stats-device")
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--documents", type=int)
    p.add_argument("--sequence-length", type=int)
    p.add_argument("--tokens-json", type=Path)
    p.add_argument("--chunk", type=int)
    p.add_argument("--snapshot-stride", type=int)
    p.add_argument("--band-width", type=int, default=2)
    p.add_argument("--ridge-alpha", type=float)
    p.add_argument(
        "--stage2",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="refine the ridge map with frozen receiver-policy forward KL (default: enabled)",
    )
    p.add_argument("--policy-store", type=Path)
    p.add_argument("--stage2-source-device", default="cuda:0")
    p.add_argument("--stage2-target-device", default="cuda:1")
    p.add_argument("--stage2-steps", type=int)
    p.add_argument("--stage2-train-documents", type=int)
    p.add_argument("--stage2-heldout-documents", type=int)
    p.add_argument("--stage2-continuation-cap", type=int)
    p.add_argument("--stage2-context-length", type=int)
    p.add_argument("--stage2-rank", type=int, default=16)
    p.add_argument("--stage2-effective-batch", type=int, default=8)
    p.add_argument("--stage2-eval-every", type=int, default=5)
    p.add_argument("--stage2-patience", type=int, default=4)
    p.add_argument("--stage2-corpus", default="generic-selfstudy")
    p.add_argument("--overwrite", action="store_true")


def _validate_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--source-device", default="cuda:0")
    p.add_argument("--target-device", default="cuda:1")
    p.add_argument("--validation-dtype", default="bfloat16")
    p.add_argument("--prompt", default="Write one concise sentence explaining why cache transfer can reduce latency.")
    p.add_argument("--native-tail", type=int, default=2)
    p.add_argument("--max-new-tokens", type=int, default=8)


def _source_preflight(offline: bool) -> None:
    from transformers import AutoConfig
    config = AutoConfig.from_pretrained(
        SOURCE_MODEL_ID, revision=SOURCE_REVISION, local_files_only=offline, trust_remote_code=False,
    )
    if hasattr(config, "to_dict"):
        data = config.to_dict()
    else:
        data = dict(config)
    validate_config_dict(data, SOURCE_GEOMETRY, "source")


def preflight(args: argparse.Namespace) -> dict[str, Any]:
    base_mapper = getattr(args, "base_mapper", None)
    if base_mapper is None and not (args.repo_root / "tools" / "fit_qwen35_stage1.py").is_file():
        raise ValueError(f"canonical fit tool not found under repo root: {args.repo_root}")
    if base_mapper is not None and not base_mapper.is_file():
        raise ValueError(f"base mapper artifact not found: {base_mapper}")
    if getattr(args, "stage2", False) and not (args.repo_root / "tools" / "refine_qwen35_stage2.py").is_file():
        raise ValueError(f"canonical stage-2 tool not found under repo root: {args.repo_root}")
    fingerprints = validate_target_files(args.target_checkpoint, args.adapter)
    tokenizer = validate_tokenizer_compatibility(args.target_checkpoint, args.canonical_tokenizer_dir)
    _source_preflight(args.offline)
    revision = fingerprints["target"]["digest"]
    if args.adapter:
        revision = fingerprints["adapter"]["digest"]
    register(args.repo_root, args.target_checkpoint, revision, args.adapter)
    result = {
        "format": "qwen35-onprem-preflight-v1", "builder_version": __version__,
        "source": {"model_id": SOURCE_MODEL_ID, "revision": SOURCE_REVISION},
        "target": {"path": str(args.target_checkpoint.resolve()), "revision": revision},
        "adapter": str(args.adapter.resolve()) if args.adapter else None,
        "base_mapper": (
            {
                "path": str(base_mapper.resolve()),
                "bytes": base_mapper.stat().st_size,
                "sha256": sha256_file(base_mapper),
            }
            if base_mapper is not None else None
        ),
        "fingerprints": fingerprints, "tokenizer_check": tokenizer,
        "canonical_pipeline": {
            "stage1": "kvt.qwen35 + tools/fit_qwen35_stage1.py",
            "stage2": "kvt.qwen35_refine + tools/refine_qwen35_stage2.py",
        },
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    write_json_atomic(args.output_dir / "preflight.json", result)
    return result


def _run_script(path: Path, argv: list[str], log_path: Path) -> None:
    old_argv = sys.argv
    log_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        sys.argv = [str(path), *argv]
        with log_path.open("w") as log, contextlib.redirect_stdout(Tee(sys.stdout, log)), contextlib.redirect_stderr(Tee(sys.stderr, log)):
            try:
                runpy.run_path(str(path), run_name="__main__")
            except SystemExit as exc:
                if exc.code not in (None, 0):
                    raise RuntimeError(f"canonical tool exited with status {exc.code}") from exc
    finally:
        sys.argv = old_argv


def _profile_value(args: argparse.Namespace, name: str) -> Any:
    value = getattr(args, name)
    if value is not None:
        return value
    return PROFILES[args.profile][name]


def fit(args: argparse.Namespace, preflight_result: dict[str, Any]) -> Path:
    base_mapper = getattr(args, "base_mapper", None)
    if base_mapper is not None and not args.stage2:
        raise ValueError("--base-mapper requires stage 2; remove --no-stage2")
    stage1 = base_mapper or args.output_dir / ("stage1.safetensors" if args.stage2 else "mapper.safetensors")
    documents = _profile_value(args, "documents")
    sequence_length = _profile_value(args, "sequence_length")
    chunk = _profile_value(args, "chunk")
    snapshot_stride = _profile_value(args, "snapshot_stride")
    ridge_alpha = _profile_value(args, "ridge_alpha")
    if base_mapper is None:
        argv = [
            "--source", SOURCE_NAME, "--target", TARGET_NAME, "--output", str(stage1),
            "--work-dir", str(args.output_dir / "work"), "--device", args.device,
            "--dtype", args.dtype, "--documents", str(documents),
            "--sequence-length", str(sequence_length), "--chunk", str(chunk),
            "--snapshot-stride", str(snapshot_stride), "--band-width", str(args.band_width),
            "--ridge-alpha", str(ridge_alpha),
        ]
        if args.stats_device: argv += ["--stats-device", args.stats_device]
        if args.tokens_json: argv += ["--tokens-json", str(args.tokens_json)]
        if args.offline: argv.append("--offline")
        if args.overwrite: argv.append("--overwrite")
        _run_script(args.repo_root / "tools" / "fit_qwen35_stage1.py", argv, args.output_dir / "fit.log")

    output = stage1
    if args.stage2:
        if args.policy_store is None:
            args.policy_store = args.output_dir / "policy-store"
        output = args.output_dir / "mapper.safetensors"
        refine_argv = [
            "--source", SOURCE_NAME,
            "--target", TARGET_NAME,
            "--base", str(stage1),
            "--output", str(output),
            "--work-dir", str(args.output_dir / "stage2-work"),
            "--policy-store", str(args.policy_store),
            "--source-device", args.stage2_source_device,
            "--target-device", args.stage2_target_device,
            "--dtype", args.dtype,
            "--rank", str(args.stage2_rank),
            "--steps", str(_profile_value(args, "stage2_steps")),
            "--train-documents", str(_profile_value(args, "stage2_train_documents")),
            "--heldout-documents", str(_profile_value(args, "stage2_heldout_documents")),
            "--continuation-cap", str(_profile_value(args, "stage2_continuation_cap")),
            "--context-length", str(_profile_value(args, "stage2_context_length")),
            "--effective-batch", str(args.stage2_effective_batch),
            "--eval-every", str(args.stage2_eval_every),
            "--patience", str(args.stage2_patience),
            "--learning-rate", "0.0003",
            "--corpus", args.stage2_corpus,
        ]
        if args.offline:
            refine_argv.append("--offline")
        if args.overwrite:
            refine_argv.append("--overwrite")
        _run_script(
            args.repo_root / "tools" / "refine_qwen35_stage2.py",
            refine_argv,
            args.output_dir / "stage2.log",
        )

    artifact = fingerprint_tree(args.output_dir)["files"]
    mapper_row = next(row for row in artifact if row["path"] == "mapper.safetensors")
    manifest = {
        **preflight_result,
        "format": "qwen35-onprem-mapper-manifest-v2",
        "profile": args.profile,
        "stage2_enabled": bool(args.stage2),
        "initialization": {
            "method": "validated_general_mapper_warm_start" if base_mapper is not None else "stage1_fit",
            "base_mapper": preflight_result.get("base_mapper"),
        },
        "mapper": mapper_row,
        "fit_parameters": {
            "documents": documents,
            "sequence_length": sequence_length,
            "chunk": chunk,
            "snapshot_stride": snapshot_stride,
            "band_width": args.band_width,
            "ridge_alpha": ridge_alpha,
        },
    }
    write_json_atomic(args.output_dir / "manifest.json", manifest)
    return output


def validate(args: argparse.Namespace, preflight_result: dict[str, Any]) -> dict[str, Any]:
    mapper = args.output_dir / "mapper.safetensors"
    if not mapper.is_file(): raise ValueError(f"mapper artifact not found: {mapper}")
    argv = [
        "--source", SOURCE_NAME, "--target", TARGET_NAME, "--map", str(mapper),
        "--source-device", args.source_device, "--target-device", args.target_device,
        "--dtype", args.validation_dtype, "--prompt", args.prompt,
        "--native-tail", str(args.native_tail), "--max-new-tokens", str(args.max_new_tokens),
    ]
    if args.offline: argv.append("--offline")
    log = args.output_dir / "validation.log"
    _run_script(args.repo_root / "tools" / "qwen35_smoke.py", argv, log)
    lines = [line for line in log.read_text().splitlines() if line.strip().startswith("{")]
    smoke = json.loads(lines[-1]) if lines else {"status": "completed", "log": str(log)}
    report = {
        "format": "qwen35-onprem-validation-v1", "mapper": str(mapper),
        "source_device": args.source_device, "target_device": args.target_device,
        "smoke": smoke, "target_revision": preflight_result["target"]["revision"],
    }
    write_json_atomic(args.output_dir / "validation-report.json", report)
    return report


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    result = preflight(args)
    if args.command in {"fit", "all"}: fit(args, result)
    if args.command in {"validate", "all"}: validate(args, result)
    print(json.dumps({"status": "ok", "command": args.command, "output_dir": str(args.output_dir)}, sort_keys=True))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
