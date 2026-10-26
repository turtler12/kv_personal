#!/usr/bin/env python3
"""Refine a Qwen3.5-9B -> Qwen3.8-27B stage-1 map with receiver-policy KL.

Canonical overnight run::

    CUDA_VISIBLE_DEVICES=0,1 python tools/refine_qwen35_stage2.py \
      --base artifacts/qwen35-9b-to-qwen38-27b-stage1.safetensors \
      --output artifacts/qwen35-9b-to-qwen38-27b-stage2.safetensors \
      --source-device cuda:0 --target-device cuda:1 \
      --policy-store /workspace/qwen35-policy --offline

Use smaller ``--train-documents``, ``--heldout-documents``, ``--continuation-cap``,
``--steps``, and ``--eval-every`` values for a preliminary overnight gate. The
work directory contains a provenance-locked checkpoint and resumes by default.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

DEFAULT_SOURCE = "qwen35-9B"
DEFAULT_TARGET = "qwen38-27B"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", default=DEFAULT_SOURCE, help="registry name of the prefill/source model")
    parser.add_argument("--target", default=DEFAULT_TARGET, help="registry name of the receiver/target model")
    parser.add_argument(
        "--teacher",
        choices=("receiver", "source"),
        default="receiver",
        help="forward-KL teacher: receiver-native logits (production) or source/verifier logits "
        "(speculative-decoding verifier agreement; kl_only objective required)",
    )
    parser.add_argument("--base", type=Path, required=True, help="stage-1 Qwen35Map artifact")
    parser.add_argument("--output", type=Path, required=True, help="selected stage-2 artifact")
    parser.add_argument(
        "--work-dir",
        type=Path,
        help="provenance manifest and resumable checkpoint (default: .<output stem>-work)",
    )
    parser.add_argument("--policy-store", type=Path, help="receiver-policy continuation store (required for policy mode)")
    parser.add_argument("--source-device", default="cuda:0")
    parser.add_argument("--target-device", default="cuda:1")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--offline", action="store_true", help="require pinned local model snapshots")
    parser.add_argument("--corpus", default="generic-selfstudy")
    parser.add_argument(
        "--data-mode",
        choices=("policy", "task_choice"),
        default="policy",
        help="legacy natural-policy documents (default) or explicit document-boundary task choices",
    )
    parser.add_argument(
        "--task-pools",
        default="quality,contractnli",
        help="comma-separated decontaminated task-choice pools",
    )

    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--init-std", type=float, default=0.02)
    parser.add_argument("--slots", default="attention,conv,recurrent", help="comma-separated slot families")
    parser.add_argument(
        "--recurrent-coordinate-mode",
        choices=("shared", "qk_value_grouped"),
        default="shared",
        help=(
            "bilateral recurrent-coordinate parameterization: legacy shared transforms "
            "(default) or left-by-QK-group/right-by-value-head transforms"
        ),
    )
    parser.add_argument("--steps", type=int, default=640, help="hard optimizer-step cap")
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--warmup-fraction", type=float, default=0.05)
    parser.add_argument("--effective-batch", type=int, default=8)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--eval-every", type=int, default=5)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--min-delta", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=0)

    parser.add_argument("--heldout-documents", type=int, default=100, help="first N corpus rows")
    parser.add_argument("--train-documents", type=int, default=1280, help="next N corpus rows")
    parser.add_argument("--continuation-cap", type=int, default=1024)
    parser.add_argument("--context-length", type=int, default=32768)
    parser.add_argument("--source-chunk", type=int, default=256)
    parser.add_argument("--target-chunk", type=int, default=256)
    parser.add_argument("--kl-position-chunk", type=int, default=8)
    parser.add_argument("--teacher-memo-gb", type=float, default=24.0)
    parser.add_argument("--no-recompute", action="store_true", help="disable decoder-layer activation recomputation")
    parser.add_argument(
        "--objective",
        default="kl_only",
        choices=[
            "kl_only", "kl_state", "kl_transition", "kl_transition_state",
            "choice_kl", "choice_kl_transition",
        ],
        help=(
            "stage-2 loss: 'kl_only' is the frozen production default (exact pure receiver-policy "
            "forward KL). 'kl_state'/'kl_transition'/'kl_transition_state' are explicit ablations "
            "that add a normalized, frozen-calibration-scale typed-cache state and/or exact "
            "receiver replay transition term; see kvt.qwen35_stage2_objective."
        ),
    )
    parser.add_argument(
        "--state-loss-weight",
        type=float,
        default=0.0,
        help="weight of the normalized typed-cache state MSE ablation term (only for --objective kl_state/kl_transition_state)",
    )
    parser.add_argument(
        "--transition-loss-weight",
        type=float,
        default=0.0,
        help="weight of the normalized receiver replay transition MSE ablation term (only for --objective kl_transition/kl_transition_state)",
    )
    parser.add_argument(
        "--transition-horizon",
        type=int,
        default=1,
        help=(
            "maximum teacher-forced receiver replay tokens for transition objectives; default 1 "
            "preserves the existing objective, with 16/64/256 intended multi-step horizons"
        ),
    )
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--stop-file", type=Path, help="stop at the next heldout check while preserving best/resume")
    parser.add_argument("--overwrite", action="store_true", help="allow replacing an existing final artifact")
    return parser


def _log(event: str, **values: Any) -> None:
    print(json.dumps({"event": event, **values}, sort_keys=True, default=str), flush=True)


def _config(args: argparse.Namespace) -> Any:
    from kvt.qwen35_refine import Stage2Config

    families = tuple(value.strip() for value in args.slots.split(",") if value.strip())
    task_pools = tuple(value.strip() for value in args.task_pools.split(",") if value.strip())
    return Stage2Config(
        rank=args.rank,
        init_std=args.init_std,
        steps=args.steps,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        warmup_fraction=args.warmup_fraction,
        effective_batch=args.effective_batch,
        grad_clip=args.grad_clip,
        eval_every=args.eval_every,
        patience=args.patience,
        min_delta=args.min_delta,
        seed=args.seed,
        continuation_cap=args.continuation_cap,
        context_length=args.context_length,
        train_documents=args.train_documents,
        heldout_documents=args.heldout_documents,
        source_chunk=args.source_chunk,
        target_chunk=args.target_chunk,
        kl_position_chunk=args.kl_position_chunk,
        teacher_memo_gb=args.teacher_memo_gb,
        correction_families=families,
        recurrent_coordinate_mode=args.recurrent_coordinate_mode,
        data_mode=args.data_mode,
        task_pools=task_pools,
        recompute_layers=not args.no_recompute,
        objective=args.objective,
        state_loss_weight=args.state_loss_weight,
        transition_loss_weight=args.transition_loss_weight,
        transition_horizon=args.transition_horizon,
    )


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not args.base.exists():
        raise FileNotFoundError(args.base)
    if args.output.exists() and not args.overwrite:
        raise FileExistsError(f"output exists: {args.output}; pass --overwrite to replace it")
    if args.source_device == args.target_device:
        _log(
            "warning",
            message="source and 27B receiver share one device; two H100s are strongly recommended",
            device=args.source_device,
        )
    if args.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
    if args.data_mode == "policy":
        if args.policy_store is None:
            raise ValueError("--policy-store is required for --data-mode policy")
        os.environ["KVT_POLICY_STORE"] = str(args.policy_store.resolve())
        args.policy_store.mkdir(parents=True, exist_ok=True)

    import torch

    from kvt.qwen35_continue import validate_artifact_pair
    from kvt.qwen35_loader import TOKENIZER_MODEL_ID, TOKENIZER_REVISION
    from kvt.qwen35_map import load as load_map
    from kvt.qwen35_refine import (
        environment_provenance,
        freeze_models,
        git_commit,
        prepare_policy_split,
        prepare_task_choice_split,
        refine_stage2,
        tokenizer_digest,
    )
    from kvt.registry import load_model, load_tokenizer, resolve

    config = _config(args)
    torch.manual_seed(config.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.seed)

    base = load_map(args.base, device="cpu")
    SOURCE, TARGET = args.source, args.target
    source_spec, target_spec = resolve(SOURCE), resolve(TARGET)
    expected_pair = (
        source_spec.model_id,
        source_spec.revision,
        target_spec.model_id,
        target_spec.revision,
    )
    actual_pair = (
        base.source_model_id,
        base.source_revision,
        base.target_model_id,
        base.target_revision,
    )
    if actual_pair != expected_pair:
        raise ValueError(f"stage-1 map pins {actual_pair!r}, expected {expected_pair!r}")

    tokenizer = load_tokenizer(TARGET)
    tok_digest = tokenizer_digest(tokenizer)
    _log(
        "load_target",
        model=TARGET,
        device=args.target_device,
        dtype=args.dtype,
        config=asdict(config),
    )
    target_bundle = load_model(
        TARGET,
        device=args.target_device,
        dtype=args.dtype,
        local_files_only=args.offline,
    )
    freeze_models(target_bundle.model)
    if config.data_mode == "task_choice":
        split = prepare_task_choice_split(tokenizer, config=config)
    else:
        split = prepare_policy_split(
            tokenizer,
            target_bundle.model,
            target_name=TARGET,
            config=config,
            corpus=args.corpus,
        )
    _log(
        "policy_ready",
        heldout=len(split.heldout),
        train=len(split.train),
        token_ids_sha256=split.provenance["token_ids_sha256"],
        policy_files=split.provenance.get("policy_files", []),
    )

    _log("load_source", model=SOURCE, device=args.source_device, dtype=args.dtype)
    source_bundle = load_model(
        SOURCE,
        device=args.source_device,
        dtype=args.dtype,
        local_files_only=args.offline,
    )
    freeze_models(source_bundle.model)
    validate_artifact_pair(base, source_bundle, target_bundle)

    work_dir = args.work_dir or args.output.parent / f".{args.output.stem}-work"
    provenance = {
        "pair": f"{SOURCE}-to-{TARGET}",
        "source": {"model_id": source_spec.model_id, "revision": source_spec.revision},
        "target": {"model_id": target_spec.model_id, "revision": target_spec.revision},
        "tokenizer": {
            "model_id": TOKENIZER_MODEL_ID,
            "revision": TOKENIZER_REVISION,
            "sha256": tok_digest,
        },
        "stage1_artifact": str(args.base.resolve()),
        "stage1_digest": base.digest(),
        "corpus": args.corpus if config.data_mode == "policy" else None,
        "policy_store": str(args.policy_store.resolve()) if args.policy_store is not None else None,
        "code_commit": git_commit(),
        "environment": environment_provenance(),
        "devices": {"source": args.source_device, "target": args.target_device},
        "model_dtype": args.dtype,
    }
    teacher_model = source_bundle.model if args.teacher == "source" else None
    result, manifest = refine_stage2(
        source_bundle.model,
        target_bundle.model,
        base,
        split,
        config,
        output=args.output,
        work_dir=work_dir,
        provenance=provenance,
        resume=not args.no_resume,
        stop_file=args.stop_file,
        log=lambda record: _log(record.pop("event"), **record),
        teacher_model=teacher_model,
    )
    _log(
        "complete",
        artifact=str(args.output.resolve()),
        manifest=str(args.output.with_name(f"{args.output.name}.json").resolve()),
        digest=result.digest(),
        best_step=manifest["summary"]["best_step"],
        best_kl=manifest["summary"]["best_kl"],
        steps_run=manifest["summary"]["steps_run"],
        work_dir=str(work_dir.resolve()),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
