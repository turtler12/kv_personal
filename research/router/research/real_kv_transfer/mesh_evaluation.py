# pyright: reportMissingImports=false
"""Evaluate one direct, two-hop, or round-trip cache route.

Only the route's original source and final receiver language models are loaded.
Intermediate architectures are represented by RoPE codecs and never execute an
LM forward.  Every result produced here is development evidence and carries no
quality certification claim.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import torch
from transformers import AutoConfig, AutoTokenizer

try:
    from .mesh_campaign import ModelRuntime, file_digest, initialize_runtime, load_adapter, write_json
    from .mesh_manifest import verify_model_spec
    from .mesh_receiver import REQUEST_SCHEMA, answer_from_cache
    from .mesh_rendering import render_case, render_natural
    from .mesh_transport import (
        ALIGNMENT_BACKENDS,
        cache_digest,
        cache_from_message,
        load_message,
        make_codec,
        make_message,
        save_message,
        transfer_message,
    )
except ImportError:  # pragma: no cover - standalone module loading
    from mesh_campaign import ModelRuntime, file_digest, initialize_runtime, load_adapter, write_json
    from mesh_manifest import verify_model_spec
    from mesh_receiver import REQUEST_SCHEMA, answer_from_cache
    from mesh_rendering import render_case, render_natural
    from mesh_transport import (
        ALIGNMENT_BACKENDS,
        cache_digest,
        cache_from_message,
        load_message,
        make_codec,
        make_message,
        save_message,
        transfer_message,
    )


def _json_digest(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def _tensor_bytes(tensor: torch.Tensor) -> bytes:
    return tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()


def route_id(path: Sequence[str]) -> str:
    if len(path) == 2:
        return f"direct:{path[0]}->{path[1]}"
    if len(path) == 3 and path[0] == path[-1]:
        return f"roundtrip:{path[0]}->{path[1]}->{path[2]}"
    if len(path) == 3:
        return f"two_hop:{path[0]}->{path[1]}->{path[2]}"
    raise ValueError("a route path must contain two or three aliases")


def _native_cache(runtime: ModelRuntime, rendered: Mapping[str, Any]) -> Any:
    prefix_ids = rendered["prefix_ids"]
    runtime.trace.clear()
    runtime._native_prefix_length = len(prefix_ids)
    try:
        with torch.no_grad():
            output = runtime.model(
                input_ids=runtime.ids(prefix_ids), use_cache=True, logits_to_keep=1
            )
    finally:
        runtime._native_prefix_length = 0
    return output.past_key_values


def _without_logits(result: Mapping[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in result.items() if key != "first_logits"}


class RouteEvaluator:
    """Reusable execution state for every case on one frozen route."""

    def __init__(
        self,
        manifest: dict[str, Any],
        path: Sequence[str],
        checkpoint_paths: Sequence[Path],
        output: Path,
        *,
        device: str,
        dtype: str,
        attention: str,
        max_new_tokens: int = 32,
        alignment_backend: str = "reference",
    ) -> None:
        if alignment_backend not in ALIGNMENT_BACKENDS:
            raise ValueError(f"unknown alignment backend: {alignment_backend}")
        self.manifest = manifest
        self.path = list(path)
        self.route_id = route_id(path)
        self.output = output
        self.device = device
        self.dtype = dtype
        self.max_new_tokens = max_new_tokens
        self.alignment_backend = alignment_backend
        models = manifest.get("models")
        if not isinstance(models, dict) or any(alias not in models for alias in self.path):
            raise ValueError("route aliases must belong to the frozen manifest")
        if any(left == right for left, right in zip(self.path, self.path[1:])):
            raise ValueError("adjacent route aliases must differ")
        if len(checkpoint_paths) != len(self.path) - 1:
            raise ValueError("one directed adapter checkpoint is required per route edge")

        self.source = ModelRuntime(manifest, self.path[0], device, dtype, attention)
        self.target = (
            self.source
            if self.path[-1] == self.path[0]
            else ModelRuntime(manifest, self.path[-1], device, dtype, attention)
        )
        if self.source.identity != models[self.path[0]]["identity"]:
            raise ValueError("loaded source identity differs from the manifest")
        if self.target.identity != models[self.path[-1]]["identity"]:
            raise ValueError("loaded target identity differs from the manifest")

        self.tokenizers: dict[str, Any] = {}
        non_lm_aliases = set(models) - {self.path[0], self.path[-1]}
        for alias in non_lm_aliases:
            spec = models[alias]
            if "artifact_manifest" in spec:
                verify_model_spec(spec)
            elif manifest.get("require_model_integrity"):
                raise ValueError(f"non-LM model {alias} requires a frozen artifact_manifest")
        for alias, spec in models.items():
            if alias == self.path[0]:
                tokenizer = self.source.tokenizer
            elif alias == self.path[-1]:
                tokenizer = self.target.tokenizer
            else:
                tokenizer = AutoTokenizer.from_pretrained(
                    spec["path"], use_fast=True, trust_remote_code=False
                )
            self.tokenizers[alias] = tokenizer

        self.codecs: dict[str, Any] = {
            self.path[0]: self.source.model,
            self.path[-1]: self.target.model,
        }
        for alias in self.path[1:-1]:
            config = AutoConfig.from_pretrained(models[alias]["path"], trust_remote_code=False)
            self.codecs[alias] = make_codec(config, getattr(torch, dtype), device)

        self.adapters: list[Any] = []
        self.adapter_hashes: list[str] = []
        for checkpoint_path, (source_alias, target_alias) in zip(
            checkpoint_paths, zip(self.path, self.path[1:]), strict=True
        ):
            adapter, saved = load_adapter(
                checkpoint_path,
                device,
                source_identity=models[source_alias]["identity"],
                target_identity=models[target_alias]["identity"],
            )
            if saved.get("quality_certified") is not False:
                raise ValueError("development evaluator requires uncertified adapter checkpoints")
            self.adapters.append(adapter.eval())
            self.adapter_hashes.append(file_digest(checkpoint_path))

    def render_all(self, case: Mapping[str, Any], counterfactual: bool = False) -> dict[str, Any]:
        natural = "continuation" in case
        if natural and counterfactual:
            raise ValueError("natural cases do not have a counterfactual variant")
        rendered = {
            alias: (
                render_natural(tokenizer, case)
                if natural
                else render_case(tokenizer, case, counterfactual=counterfactual)
            )
            for alias, tokenizer in self.tokenizers.items()
        }
        for alias, value in rendered.items():
            prefix = len(value["prefix_ids"])
            following = len(value["continuation_ids"]) if natural else len(value["suffix_ids"]) + self.max_new_tokens
            if prefix > int(self.manifest["maximum_prefix_tokens"]):
                raise ValueError(f"{alias}: prefix exceeds the manifest limit")
            if prefix + following > int(self.manifest["maximum_total_tokens"]):
                raise ValueError(f"{alias}: total context exceeds the manifest limit")
        return rendered

    def transfer(
        self,
        case: Mapping[str, Any],
        rendered: Mapping[str, Mapping[str, Any]],
        *,
        variant: str,
        source_cache_intervention: str = "none",
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        if source_cache_intervention not in {"none", "zero_content"}:
            raise ValueError("unknown source cache intervention")
        source_rendered = rendered[self.path[0]]
        source_cache = _native_cache(self.source, source_rendered)
        geometries = {alias: value["geometry"] for alias, value in rendered.items()}
        message = make_message(
            source_cache,
            self.path[0],
            geometries,
            self.manifest,
            _json_digest({"case_id": case["id"], "variant": variant}),
        )
        if source_cache_intervention == "zero_content":
            message = {
                **message,
                "layers": tuple(
                    (torch.zeros_like(key), torch.zeros_like(value))
                    for key, value in message["layers"]
                ),
            }
        trace: list[dict[str, Any]] = []
        wire = self.output / "wire"
        wire.mkdir(parents=True, exist_ok=True)
        for edge_index, (target_alias, adapter, adapter_hash) in enumerate(
            zip(self.path[1:], self.adapters, self.adapter_hashes, strict=True)
        ):
            source_alias = self.path[edge_index]
            source_hash = cache_digest(message)
            transfer_options: dict[str, Any] = {"research": True}
            if self.alignment_backend != "reference":
                transfer_options["alignment_backend"] = self.alignment_backend
            message = transfer_message(
                message,
                target_alias,
                adapter,
                self.codecs[source_alias],
                self.codecs[target_alias],
                adapter_hash,
                self.manifest,
                **transfer_options,
            )
            target_hash = cache_digest(message)
            trace.append(
                {
                    "source_model_id": source_alias,
                    "target_model_id": target_alias,
                    "adapter_sha256": adapter_hash,
                    "checkpoint_sha256": adapter_hash,
                    "source_cache_sha256": source_hash,
                    "target_cache_sha256": target_hash,
                    "source_rope_removed": True,
                    "semantic_alignment_applied": True,
                    "target_rope_applied": True,
                    "intermediate_lm_forwarded": False,
                    "alignment_backend": self.alignment_backend,
                    "source_cache_intervention": (
                        "zero_content"
                        if edge_index == 0 and source_cache_intervention == "zero_content"
                        else "none"
                    ),
                }
            )
            if len(self.path) == 3 and edge_index == 0:
                name = f"{_json_digest({'case': case['id'], 'variant': variant})}-hop1.pt"
                intermediate = save_message(message, wire / name)
                try:
                    message = load_message(intermediate, self.manifest)
                finally:
                    intermediate.unlink(missing_ok=True)
        return message, trace

    def _mapped(
        self,
        case: Mapping[str, Any],
        rendered: Mapping[str, Mapping[str, Any]],
        *,
        variant: str,
        source_cache_intervention: str = "none",
    ) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
        message, transfer_trace = self.transfer(
            case,
            rendered,
            variant=variant,
            source_cache_intervention=source_cache_intervention,
        )
        cache = cache_from_message(message, self.target.model, self.target.device)
        result = answer_from_cache(
            self.target,
            cache,
            rendered[self.path[-1]]["suffix_ids"],
            self.max_new_tokens,
        )
        return _without_logits(result), transfer_trace, message

    def _row(
        self,
        case: Mapping[str, Any],
        variant: str,
        arm: str,
        result: Mapping[str, Any],
        transfer_trace: Sequence[Mapping[str, Any]] = (),
        *,
        measurement_id: str | None = None,
    ) -> dict[str, Any]:
        learned = arm in {"mapped", "wrong_source", "zero_source"}
        final_alias = self.path[-1]
        return {
            "route_id": self.route_id,
            "alignment_backend": self.alignment_backend,
            "case_id": case["id"],
            "category": case["category"],
            "record_count": case["record_count"],
            "variant": variant,
            "arm": arm,
            "response": result["response"],
            "gold": case["counterfactual_answer"] if variant == "counterfactual" else case["answer"],
            "terminated": result["terminated"],
            "source_model_id": final_alias if arm in {"native", "split_native"} else self.path[0],
            "receiver_model_id": final_alias,
            "measurement_id": measurement_id or f"{self.route_id}:{case['id']}:{variant}:{arm}",
            "producer_process_id": os.getpid(),
            "receiver_process_id": os.getpid(),
            "target_context_prefilled": arm in {"native", "split_native"},
            "native_fallback": False,
            "forward_trace": list(result["forward_trace"]),
            "transfer_trace": [dict(item) for item in transfer_trace] if learned else [],
            "quality_certified": False,
        }

    def evaluate_exact(
        self,
        cases: Sequence[Mapping[str, Any]],
        row_sink: Callable[[Sequence[Mapping[str, Any]]], None] | None = None,
        *,
        retain_rows: bool = True,
    ) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for case in cases:
            case_start = len(rows)
            original = self.render_all(case)
            counterfactual = self.render_all(case, counterfactual=True)
            for alias in self.tokenizers:
                if original[alias]["suffix_ids"] != counterfactual[alias]["suffix_ids"]:
                    raise ValueError(f"{alias}: original/counterfactual suffix IDs differ")
                if len(original[alias]["prefix_ids"]) != len(counterfactual[alias]["prefix_ids"]):
                    raise ValueError(f"{alias}: counterfactual leaks through prefix length")

            mapped_results: dict[str, tuple[dict[str, Any], list[dict[str, Any]]]] = {}
            for variant, rendered in (("original", original), ("counterfactual", counterfactual)):
                target_rendered = rendered[self.path[-1]]
                native = _without_logits(
                    self.target.answer(target_rendered, mode="native", max_new_tokens=self.max_new_tokens)
                )
                split = _without_logits(
                    self.target.answer(target_rendered, mode="split_native", max_new_tokens=self.max_new_tokens)
                )
                mapped, transfer_trace, _ = self._mapped(case, rendered, variant=variant)
                mapped_results[variant] = (mapped, transfer_trace)
                rows.extend(
                    (
                        self._row(case, variant, "native", native),
                        self._row(case, variant, "split_native", split),
                        self._row(case, variant, "mapped", mapped, transfer_trace),
                    )
                )
                if variant == "original":
                    zero_source, zero_source_trace, _ = self._mapped(
                        case,
                        rendered,
                        variant="original-zero-source",
                        source_cache_intervention="zero_content",
                    )
                    no_context = _without_logits(
                        self.target.answer(target_rendered, mode="no_context", max_new_tokens=self.max_new_tokens)
                    )
                    final_message, _ = self.transfer(case, rendered, variant="original-zero")
                    zero_message = {
                        **final_message,
                        "layers": tuple(
                            (torch.zeros_like(key), torch.zeros_like(value))
                            for key, value in final_message["layers"]
                        ),
                    }
                    zero_cache = cache_from_message(zero_message, self.target.model, self.target.device)
                    zero = _without_logits(
                        answer_from_cache(
                            self.target,
                            zero_cache,
                            target_rendered["suffix_ids"],
                            self.max_new_tokens,
                        )
                    )
                    rows.extend(
                        (
                            self._row(
                                case,
                                variant,
                                "zero_source",
                                zero_source,
                                zero_source_trace,
                            ),
                            self._row(case, variant, "no_context", no_context),
                            self._row(case, variant, "zero", zero),
                        )
                    )

            counter_mapped, counter_trace = mapped_results["counterfactual"]
            measurement = f"{self.route_id}:{case['id']}:counterfactual:mapped"
            # Point at the exact same physical execution while scoring the original gold.
            wrong = self._row(
                case,
                "original",
                "wrong_source",
                counter_mapped,
                counter_trace,
                measurement_id=measurement,
            )
            rows.append(wrong)
            counter_row = next(
                row
                for row in rows
                if row["case_id"] == case["id"]
                and row["variant"] == "counterfactual"
                and row["arm"] == "mapped"
            )
            counter_row["measurement_id"] = measurement
            if row_sink is not None:
                row_sink(rows[case_start:])
            if not retain_rows:
                del rows[case_start:]
        return rows

    def evaluate_natural(
        self,
        cases: Sequence[Mapping[str, Any]],
        row_sink: Callable[[Sequence[Mapping[str, Any]]], None] | None = None,
        *,
        retain_rows: bool = True,
    ) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for case in cases:
            rendered = self.render_all(case)
            target_rendered = rendered[self.path[-1]]
            native = self.target.continuation_nll(target_rendered)
            message, transfer_trace = self.transfer(case, rendered, variant="natural")
            cache = cache_from_message(message, self.target.model, self.target.device)
            mapped = self.target.continuation_nll(target_rendered, cache)
            zero_source_message, zero_source_transfer_trace = self.transfer(
                case,
                rendered,
                variant="natural-zero-source",
                source_cache_intervention="zero_content",
            )
            zero_source_cache = cache_from_message(
                zero_source_message, self.target.model, self.target.device
            )
            zero_source = self.target.continuation_nll(
                target_rendered, zero_source_cache
            )
            if zero_source["scored_tokens"] != mapped["scored_tokens"]:
                raise RuntimeError("zero-source and mapped NLL labels differ")
            if any(call.get("prefix_tokens_forwarded") != 0 for call in mapped["forward_trace"]):
                raise RuntimeError("mapped NLL trace forwarded a native target prefix")
            if any(
                call.get("prefix_tokens_forwarded") != 0
                for call in zero_source["forward_trace"]
            ):
                raise RuntimeError("zero-source NLL trace forwarded a native target prefix")
            row = {
                    "route_id": self.route_id,
                    "alignment_backend": self.alignment_backend,
                    "document_id": case["id"],
                    "article_sha256": case["article_sha256"],
                    "document_sha256": case["document_sha256"],
                    "continuation_sha256": case["continuation_sha256"],
                    "target_ids_sha256": _json_digest([target_rendered["target_ids"]]),
                    "scored_tokens": mapped["scored_tokens"],
                    "native_nll": native["nll"],
                    "mapped_nll": mapped["nll"],
                    "zero_source_nll": zero_source["nll"],
                    "producer_process_id": os.getpid(),
                    "receiver_process_id": os.getpid(),
                    "target_context_prefilled": False,
                    "native_fallback": False,
                    "forward_trace": mapped["forward_trace"],
                    "transfer_trace": transfer_trace,
                    "zero_source_forward_trace": zero_source["forward_trace"],
                    "zero_source_transfer_trace": zero_source_transfer_trace,
                    "quality_certified": False,
                }
            rows.append(row)
            if row_sink is not None:
                row_sink([row])
            if not retain_rows:
                rows.pop()
        return rows


def _unload_for_receiver(evaluator: RouteEvaluator) -> None:
    del evaluator.adapters[:]
    del evaluator.codecs
    del evaluator.tokenizers
    del evaluator.source
    del evaluator.target
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


def transport_proof(
    evaluator: RouteEvaluator,
    case: Mapping[str, Any],
    manifest_path: Path,
    output: Path,
    *,
    device: str,
    dtype: str,
    attention: str,
    memory_fraction: float,
) -> dict[str, Any]:
    """Compare in-memory decode with the same message in a fresh receiver process."""

    rendered = evaluator.render_all(case)
    message, transfer_trace = evaluator.transfer(case, rendered, variant="transport-proof")
    in_memory_cache_sha = cache_digest(message)
    message_path = save_message(message, output / "transport-proof-message.pt")
    cache = cache_from_message(message, evaluator.target.model, evaluator.target.device)
    memory = answer_from_cache(
        evaluator.target,
        cache,
        rendered[evaluator.path[-1]]["suffix_ids"],
        evaluator.max_new_tokens,
    )
    memory_logits_sha = hashlib.sha256(_tensor_bytes(memory["first_logits"])).hexdigest()
    memory_tokens = list(memory["tokens"])
    memory_terminated = bool(memory["terminated"])
    producer_pid = os.getpid()
    request_path = output / "transport-proof-request.json"
    write_json(
        request_path,
        {
            "schema_version": REQUEST_SCHEMA,
            "target_alias": evaluator.path[-1],
            "target_identity": evaluator.target.identity,
            "suffix_token_ids": rendered[evaluator.path[-1]]["suffix_ids"],
            "max_new_tokens": evaluator.max_new_tokens,
        },
    )
    del cache, message, memory
    _unload_for_receiver(evaluator)
    receiver_output = output / "transport-proof-receiver"
    command = [
        sys.executable,
        "-m",
        "router.research.real_kv_transfer.mesh_receiver",
        "--manifest",
        str(manifest_path),
        "--message",
        str(message_path),
        "--request",
        str(request_path),
        "--output",
        str(receiver_output),
        "--device",
        device,
        "--dtype",
        dtype,
        "--attention",
        attention,
        "--memory-fraction",
        str(memory_fraction),
        "--research",
    ]
    subprocess.run(command, check=True, capture_output=True, text=True)
    fresh = json.loads((receiver_output / "result.json").read_text())
    verified = (
        fresh["first_logits_sha256"] == memory_logits_sha
        and fresh["loaded_cache_sha256"] == in_memory_cache_sha
        and fresh["token_ids"] == memory_tokens
        and fresh["terminated"] == memory_terminated
        and fresh["process_id"] != producer_pid
    )
    if not verified:
        raise AssertionError("fresh receiver output differs from in-memory transport output")
    return {
        "route_id": evaluator.route_id,
        "alignment_backend": evaluator.alignment_backend,
        "producer_process_id": producer_pid,
        "receiver_process_id": fresh["process_id"],
        "transport_verified": True,
        "serialized_message_sha256": file_digest(message_path),
        "in_memory_output_sha256": memory_logits_sha,
        "loaded_output_sha256": fresh["first_logits_sha256"],
        "in_memory_cache_sha256": in_memory_cache_sha,
        "loaded_cache_sha256": fresh["loaded_cache_sha256"],
        "final_cache_sha256": in_memory_cache_sha,
        "edge_checkpoint_sha256s": list(evaluator.adapter_hashes),
        "transfer_trace": transfer_trace,
        "excluded_case_id": case["id"],
        "quality_certified": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--path", nargs="+", required=True)
    parser.add_argument("--checkpoint", type=Path, action="append", required=True)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--kind", choices=("exact", "natural"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--transport-proof-case", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", choices=("float32", "float16", "bfloat16"), default="bfloat16")
    parser.add_argument("--attention", choices=("eager", "sdpa"), default="eager")
    parser.add_argument("--memory-fraction", type=float, default=0.30)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument(
        "--alignment-backend", choices=ALIGNMENT_BACKENDS, default="reference"
    )
    args = parser.parse_args()
    if len(args.path) not in {2, 3} or args.max_new_tokens <= 0:
        parser.error("--path needs two or three aliases and max-new-tokens must be positive")
    args.output.mkdir(parents=True, exist_ok=False)
    try:
        manifest = json.loads(args.manifest.read_text())
        cases = json.loads(args.cases.read_text())
        if not isinstance(cases, list) or not cases:
            raise ValueError("cases JSON must be a non-empty array")
        write_json(
            args.output / "config.json",
            {
                "arguments": json.loads(json.dumps(vars(args), default=str)),
                "manifest_sha256": file_digest(args.manifest),
                "cases_sha256": file_digest(args.cases),
                "checkpoint_sha256": [file_digest(path) for path in args.checkpoint],
                "execution_source_sha256": file_digest(Path(__file__)),
                "quality_certified": False,
            },
        )
        initialize_runtime(args.device, args.memory_fraction)
        evaluator = RouteEvaluator(
            manifest,
            args.path,
            args.checkpoint,
            args.output,
            device=args.device,
            dtype=args.dtype,
            attention=args.attention,
            max_new_tokens=args.max_new_tokens,
            alignment_backend=args.alignment_backend,
        )
        row_count = 0
        completed_cases = 0
        rows_path = args.output / f"{args.kind}-rows.jsonl"
        with rows_path.open("x") as stream:
            def sink(batch: Sequence[Mapping[str, Any]]) -> None:
                nonlocal row_count, completed_cases
                for row in batch:
                    stream.write(json.dumps(row, sort_keys=True) + "\n")
                stream.flush()
                row_count += len(batch)
                completed_cases += 1
                print(
                    json.dumps(
                        {
                            "event": "evaluation_progress",
                            "route_id": evaluator.route_id,
                            "completed_cases": completed_cases,
                            "total_cases": len(cases),
                            "rows": row_count,
                        },
                        sort_keys=True,
                    ),
                    flush=True,
                )

            if args.kind == "exact":
                evaluator.evaluate_exact(cases, row_sink=sink, retain_rows=False)
            else:
                evaluator.evaluate_natural(cases, row_sink=sink, retain_rows=False)
        write_json(
            args.output / "summary.json",
            {
                "route_id": evaluator.route_id,
                "kind": args.kind,
                "cases": completed_cases,
                "rows": row_count,
                "alignment_backend": args.alignment_backend,
                "quality_certified": False,
            },
        )
        if args.transport_proof_case:
            if args.kind != "exact":
                raise ValueError("transport proof requires an excluded exact case")
            proof_case = json.loads(args.transport_proof_case.read_text())
            if any(case.get("id") == proof_case.get("id") for case in cases):
                raise ValueError("transport proof case must be excluded from quality rows")
            evidence = transport_proof(
                evaluator,
                proof_case,
                args.manifest,
                args.output,
                device=args.device,
                dtype=args.dtype,
                attention=args.attention,
                memory_fraction=args.memory_fraction,
            )
            write_json(args.output / "transport-evidence.json", evidence)
        write_json(
            args.output / "DONE.json",
            {
                "route_id": evaluator.route_id,
                "rows": row_count,
                "alignment_backend": args.alignment_backend,
                "quality_certified": False,
            },
        )
    except Exception as exc:
        write_json(args.output / "FAILED.json", {"error": repr(exc), "quality_certified": False})
        raise


if __name__ == "__main__":
    main()
