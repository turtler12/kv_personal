"""Benchmark exact target-cache reuse for mapped-draft speculative decoding.

The focused three-arm comparison is:

* native Qwen3-32B greedy decoding;
* ordinary speculation with independent Qwen3-32B and Qwen3-8B prompt caches;
* mapped-draft speculation, where one exact Qwen3-32B prefix prefill is retained
  by the verifier and mapped through the frozen 32B-to-8B mapper to initialize
  the draft. The mapped arm never performs a native Qwen3-8B prompt prefill.

Model loading stays behind :func:`run`. State construction and result accounting
are separated so the crucial cache-reuse invariant is covered by CPU tests.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

from .artifacts import sha256_file, write_json_atomic
from .cache_adapter import create_dynamic_cache
from .config import load_config
from .mapper import load_mapper_artifact, map_source_cache_to_target_cache
from .modeling import QwenRotaryAdapter, load_pinned_checkpoint
from .target_kv_draft_backend import TargetKVConditionedHfBackend
from .target_kv_proposer import load_proposer_checkpoint
from .qwen3_speculative_greedy_benchmark import (
    DecodeState,
    GenerationResult,
    GreedyBackend,
    HfGreedyBackend,
    _cache_to_device,
    _load_prompts,
    _model_pin,
    _source_cache_rope_for_device,
    _token_ids,
    _tokenize,
    run_native_greedy,
    run_speculative_greedy,
)

SCHEMA_VERSION = "qwen3-target-cache-mapped-draft-benchmark/v1"
DEFAULT_CONFIG = Path("configs/kv-transfer/qwen3-32b-to-8b.yaml")


@dataclass(frozen=True, slots=True)
class SetupStates:
    """States and complete setup accounting for one speculative arm."""

    draft: DecodeState
    target: DecodeState
    phase_timings_ms: dict[str, float]
    setup_wall_ms: float


@dataclass(frozen=True, slots=True)
class BenchmarkRow:
    arm: str
    prompt_index: int
    repetition: int
    prompt_sha256: str
    output_equal_native: bool
    draft_prefill_eliminated: bool
    output_text: str
    result: GenerationResult

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        result = payload.pop("result")
        payload.update(result)
        return payload


def _elapsed_ms(started: float, clock: Callable[[], float]) -> float:
    return max(clock() - started, 0.0) * 1000.0


def _timed_value(
    fn: Callable[[], Any], *, clock: Callable[[], float]
) -> tuple[Any, float]:
    started = clock()
    value = fn()
    return value, _elapsed_ms(started, clock)


def _synchronize(torch: Any, *devices: str) -> None:
    for device in dict.fromkeys(devices):
        if device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.synchronize(device)


def _timed_device_value(
    fn: Callable[[], Any],
    *,
    torch: Any,
    devices: tuple[str, ...],
    clock: Callable[[], float],
) -> tuple[Any, float]:
    _synchronize(torch, *devices)
    started = clock()
    value = fn()
    _synchronize(torch, *devices)
    return value, _elapsed_ms(started, clock)


def initialize_independent_states(
    *,
    draft_backend: GreedyBackend,
    target_backend: GreedyBackend,
    draft_ids: Any,
    target_ids: Any,
    clock: Callable[[], float] = time.perf_counter,
) -> SetupStates:
    """Prefill independent draft and target caches concurrently.

    Both per-model durations and concurrent setup wall time are retained. The
    per-model values are diagnostics and are not added together for TTFT.
    """

    setup_started = clock()

    def prefill(backend: GreedyBackend, input_ids: Any) -> tuple[DecodeState, float]:
        method = getattr(backend, "prefill")
        return _timed_value(lambda: method(input_ids), clock=clock)

    with ThreadPoolExecutor(max_workers=2) as pool:
        draft_future = pool.submit(prefill, draft_backend, draft_ids)
        target_future = pool.submit(prefill, target_backend, target_ids)
        draft_state, draft_ms = draft_future.result()
        target_state, target_ms = target_future.result()
    setup_wall_ms = _elapsed_ms(setup_started, clock)
    return SetupStates(
        draft=draft_state,
        target=target_state,
        phase_timings_ms={
            "draft_prompt_prefill_ms": draft_ms,
            "target_prompt_prefill_ms": target_ms,
            "parallel_prompt_prefill_wall_ms": setup_wall_ms,
        },
        setup_wall_ms=setup_wall_ms,
    )


def initialize_mapped_draft_states(
    *,
    target_backend: GreedyBackend,
    draft_backend: GreedyBackend,
    target_ids: Any,
    draft_ids: Any,
    mapper: Any,
    source_rope: Any,
    draft_rope: Any,
    draft_device: str,
    torch: Any,
    clock: Callable[[], float] = time.perf_counter,
    cache_to_device: Callable[..., Any] = _cache_to_device,
    map_cache: Callable[..., Any] = map_source_cache_to_target_cache,
    make_dynamic_cache: Callable[[Any], Any] = create_dynamic_cache,
) -> SetupStates:
    """Build exact target and mapped draft states from one target prefix prefill.

    The final prompt token is held out. The target prefills ``prompt[:-1]`` once,
    and that exact cache is both retained for authoritative verification and
    copied to the draft device for mapping. Each model then consumes the held-out
    boundary token, yielding full-prompt states with model-native next-token
    logits. No call to ``draft_backend.prefill`` is made.
    """

    if int(target_ids.shape[-1]) < 2:
        raise ValueError("mapped-draft speculation requires at least two prompt tokens")
    if _token_ids(target_ids) != _token_ids(draft_ids):
        raise ValueError("target and draft token IDs differ")

    target_prefill = getattr(target_backend, "prefill")
    setup_started = clock()
    timings: dict[str, float] = {}

    target_prefix, timings["target_prefix_prefill_ms"] = _timed_value(
        lambda: target_prefill(target_ids[:, :-1]), clock=clock
    )
    boundary = int(target_ids[0, -1].item())
    # Copy the prefix before advancing the exact target. Transformers DynamicCache
    # updates in place, so copying after the boundary decode would accidentally map
    # a full-prompt cache while claiming prefix-length positions.
    source_cache, timings["target_cache_transfer_ms"] = _timed_device_value(
        lambda: cache_to_device(
            target_prefix.cache,
            draft_device,
            dtype=getattr(getattr(draft_backend, "model", None), "dtype", None),
        ),
        torch=torch,
        devices=(getattr(target_backend, "device", "cpu"), draft_device),
        clock=clock,
    )
    exact_target, timings["exact_target_boundary_decode_ms"] = _timed_value(
        lambda: target_backend.advance(target_prefix, boundary), clock=clock
    )
    positions = torch.arange(target_prefix.length, device=draft_device, dtype=torch.long)
    mapped_layers, timings["target_cache_mapping_ms"] = _timed_device_value(
        lambda: map_cache(
            source_cache,
            mapper,
            positions=positions,
            source_rope=source_rope,
            target_rope=draft_rope,
        ),
        torch=torch,
        devices=(draft_device,),
        clock=clock,
    )
    mapped_cache, timings["mapped_cache_materialization_ms"] = _timed_value(
        lambda: make_dynamic_cache(
            tuple((layer.keys, layer.values) for layer in mapped_layers)
        ),
        clock=clock,
    )
    placeholder = DecodeState(
        cache=mapped_cache,
        next_token=boundary,
        length=target_prefix.length,
    )
    mapped_draft, timings["mapped_draft_boundary_decode_ms"] = _timed_value(
        lambda: draft_backend.advance(placeholder, boundary), clock=clock
    )
    setup_wall_ms = _elapsed_ms(setup_started, clock)
    timings["mapped_draft_setup_wall_ms"] = setup_wall_ms
    return SetupStates(
        draft=mapped_draft,
        target=exact_target,
        phase_timings_ms=timings,
        setup_wall_ms=setup_wall_ms,
    )


def include_setup(
    result: GenerationResult,
    *,
    phase_timings_ms: dict[str, float],
    setup_wall_ms: float,
    end_to_end_wall_ms: float,
) -> GenerationResult:
    """Attach setup timing without double-counting concurrent sub-phases."""

    merged = dict(phase_timings_ms)
    merged.update(result.phase_timings_ms)
    return GenerationResult(
        token_ids=result.token_ids,
        ttft_ms=setup_wall_ms + result.ttft_ms,
        total_latency_ms=end_to_end_wall_ms,
        committed_tokens_per_second=(
            len(result.token_ids) / (end_to_end_wall_ms / 1000.0)
            if end_to_end_wall_ms > 0
            else math.inf
        ),
        draft_proposed=result.draft_proposed,
        draft_accepted=result.draft_accepted,
        draft_acceptance_rate=result.draft_acceptance_rate,
        approximate_proposed=result.approximate_proposed,
        approximate_accepted=result.approximate_accepted,
        approximate_acceptance_rate=result.approximate_acceptance_rate,
        phase_timings_ms=merged,
    )


def _prompt_hash(prompt: str) -> str:
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()


def _dtype(torch: Any, name: str) -> Any:
    return {
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float16": torch.float16,
        "fp16": torch.float16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }.get(name, torch.bfloat16)


def validate_mapper_direction(
    mapper: Any,
    *,
    source_model_id: str,
    source_revision: str,
    target_model_id: str,
    target_revision: str,
) -> None:
    """Require the configured exact-target to draft mapping direction."""

    expected = {
        "source_model_id": source_model_id,
        "source_revision": source_revision,
        "target_model_id": target_model_id,
        "target_revision": target_revision,
    }
    mismatches = [
        name for name, value in expected.items() if getattr(mapper, name, None) != value
    ]
    if mismatches:
        raise ValueError(
            "mapper direction does not match configured target-to-draft models: "
            + ", ".join(mismatches)
        )


def run(args: argparse.Namespace) -> dict[str, Any]:
    """Load pinned models lazily and run the focused three-arm comparison."""

    import torch

    cfg = load_config(args.config)
    # In the 32B-to-8B config, source is the exact target and target is the draft.
    target_bundle = load_pinned_checkpoint(
        _model_pin(cfg.source),
        torch_dtype=args.dtype,
        device_map={"": args.target_device},
        local_files_only=args.local_files_only,
    )
    draft_bundle = load_pinned_checkpoint(
        _model_pin(cfg.target),
        torch_dtype=args.dtype,
        device_map={"": args.draft_device},
        local_files_only=args.local_files_only,
    )
    target_bundle.model.eval().requires_grad_(False)
    draft_bundle.model.eval().requires_grad_(False)

    mapper = load_mapper_artifact(
        args.mapper, device=args.draft_device, dtype=_dtype(torch, args.dtype)
    )
    validate_mapper_direction(
        mapper,
        source_model_id=cfg.source.model_id,
        source_revision=cfg.source.revision,
        target_model_id=cfg.target.model_id,
        target_revision=cfg.target.revision,
    )
    target_backend = HfGreedyBackend(
        target_bundle.model, torch=torch, device=args.target_device
    )
    draft_backend = HfGreedyBackend(
        draft_bundle.model, torch=torch, device=args.draft_device
    )
    conditioned_backend = None
    proposer_metadata = None
    if args.proposer_checkpoint is not None:
        proposer, proposer_metadata = load_proposer_checkpoint(
            args.proposer_checkpoint, map_location="cpu"
        )
        expected_proposer = {
            "draft_model_id": cfg.target.model_id,
            "draft_revision": cfg.target.revision,
            "target_model_id": cfg.source.model_id,
            "target_revision": cfg.source.revision,
        }
        mismatches = [
            key for key, value in expected_proposer.items()
            if proposer_metadata.get(key) != value
        ]
        if mismatches:
            raise ValueError("proposer checkpoint model pins differ: " + ", ".join(mismatches))
        conditioned_backend = TargetKVConditionedHfBackend(
            draft_bundle.model,
            proposer,
            target_bundle.model,
            torch=torch,
            device=args.draft_device,
        )
    target_rope = QwenRotaryAdapter(target_bundle.model)
    draft_rope = QwenRotaryAdapter(draft_bundle.model)
    mapping_source_rope = _source_cache_rope_for_device(
        source_model=target_bundle.model,
        target_model=draft_bundle.model,
        source_rope=target_rope,
        target_rope=draft_rope,
        source_device=args.target_device,
        target_device=args.draft_device,
    )

    rows: list[dict[str, Any]] = []
    prompts = _load_prompts(args)
    for prompt_index, prompt in enumerate(prompts):
        target_ids = _tokenize(
            target_bundle.tokenizer,
            prompt,
            torch=torch,
            device=args.target_device,
        )
        draft_ids = _tokenize(
            draft_bundle.tokenizer,
            prompt,
            torch=torch,
            device=args.draft_device,
        )
        if _token_ids(target_ids) != _token_ids(draft_ids):
            raise ValueError("target and draft token IDs differ")
        eos = target_bundle.tokenizer.eos_token_id if args.stop_at_eos else None

        for repetition in range(-args.warmups, args.repetitions):
            native_started = time.perf_counter()
            native_state, native_prefill_ms = _timed_value(
                lambda: target_backend.prefill(target_ids), clock=time.perf_counter
            )
            native_generation = run_native_greedy(
                target=target_backend,
                state=native_state,
                max_new_tokens=args.max_new_tokens,
                eos_token_id=eos,
            )
            native = include_setup(
                native_generation,
                phase_timings_ms={"target_prompt_prefill_ms": native_prefill_ms},
                setup_wall_ms=native_prefill_ms,
                end_to_end_wall_ms=_elapsed_ms(native_started, time.perf_counter),
            )

            ordinary_started = time.perf_counter()
            ordinary_setup = initialize_independent_states(
                draft_backend=draft_backend,
                target_backend=target_backend,
                draft_ids=draft_ids,
                target_ids=target_ids,
            )
            ordinary_generation = run_speculative_greedy(
                draft=draft_backend,
                draft_state=ordinary_setup.draft,
                verifier=target_backend,
                verifier_state=ordinary_setup.target,
                max_new_tokens=args.max_new_tokens,
                proposal_length=args.proposal_length,
                eos_token_id=eos,
            )
            ordinary = include_setup(
                ordinary_generation,
                phase_timings_ms=ordinary_setup.phase_timings_ms,
                setup_wall_ms=ordinary_setup.setup_wall_ms,
                end_to_end_wall_ms=_elapsed_ms(ordinary_started, time.perf_counter),
            )

            conditioned = None
            if conditioned_backend is not None:
                conditioned_started = time.perf_counter()
                conditioned_setup = initialize_independent_states(
                    draft_backend=conditioned_backend,
                    target_backend=target_backend,
                    draft_ids=draft_ids,
                    target_ids=target_ids,
                )
                conditioned_generation = run_speculative_greedy(
                    draft=conditioned_backend,
                    draft_state=conditioned_setup.draft,
                    verifier=target_backend,
                    verifier_state=conditioned_setup.target,
                    max_new_tokens=args.max_new_tokens,
                    proposal_length=args.proposal_length,
                    eos_token_id=eos,
                )
                conditioned = include_setup(
                    conditioned_generation,
                    phase_timings_ms=conditioned_setup.phase_timings_ms,
                    setup_wall_ms=conditioned_setup.setup_wall_ms,
                    end_to_end_wall_ms=_elapsed_ms(conditioned_started, time.perf_counter),
                )

            mapped_started = time.perf_counter()
            mapped_setup = initialize_mapped_draft_states(
                target_backend=target_backend,
                draft_backend=draft_backend,
                target_ids=target_ids,
                draft_ids=draft_ids,
                mapper=mapper,
                source_rope=mapping_source_rope,
                draft_rope=draft_rope,
                draft_device=args.draft_device,
                torch=torch,
            )
            mapped_generation = run_speculative_greedy(
                draft=draft_backend,
                draft_state=mapped_setup.draft,
                verifier=target_backend,
                verifier_state=mapped_setup.target,
                max_new_tokens=args.max_new_tokens,
                proposal_length=args.proposal_length,
                eos_token_id=eos,
            )
            mapped = include_setup(
                mapped_generation,
                phase_timings_ms=mapped_setup.phase_timings_ms,
                setup_wall_ms=mapped_setup.setup_wall_ms,
                end_to_end_wall_ms=_elapsed_ms(mapped_started, time.perf_counter),
            )

            if repetition >= 0:
                compared = [
                    ("native_target", native, False),
                    ("ordinary_independent_cache_speculation", ordinary, False),
                    ("mapped_draft_exact_speculation", mapped, True),
                ]
                if conditioned is not None:
                    compared.append(("target_kv_conditioned_speculation", conditioned, False))
                for arm, result, eliminated in compared:
                    rows.append(
                        BenchmarkRow(
                            arm=arm,
                            prompt_index=prompt_index,
                            repetition=repetition,
                            prompt_sha256=_prompt_hash(prompt),
                            output_equal_native=result.token_ids == native.token_ids,
                            draft_prefill_eliminated=eliminated,
                            output_text=target_bundle.tokenizer.decode(
                                result.token_ids, skip_special_tokens=True
                            ),
                            result=result,
                        ).to_dict()
                    )
            write_json_atomic(
                args.output,
                {
                    "schema_version": SCHEMA_VERSION,
                    "status": "running",
                    "results": rows,
                },
            )

    payload = {
        "schema_version": SCHEMA_VERSION,
        "status": "complete",
        "config": str(args.config),
        "mapper": str(args.mapper),
        "mapper_sha256": sha256_file(args.mapper),
        "proposer_checkpoint": str(args.proposer_checkpoint) if args.proposer_checkpoint else None,
        "proposer_checkpoint_sha256": (
            sha256_file(args.proposer_checkpoint) if args.proposer_checkpoint else None
        ),
        "target_model": {
            "model_id": cfg.source.model_id,
            "revision": cfg.source.revision,
        },
        "draft_model": {
            "model_id": cfg.target.model_id,
            "revision": cfg.target.revision,
        },
        "runtime": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "target_device": args.target_device,
            "draft_device": args.draft_device,
            "dtype": args.dtype,
            "proposal_length": args.proposal_length,
            "max_new_tokens": args.max_new_tokens,
            "warmups": args.warmups,
            "repetitions": args.repetitions,
        },
        "invariants": {
            "mapped_arm_target_prefill_count_per_trial": 1,
            "mapped_arm_native_draft_prefill_count_per_trial": 0,
            "mapped_arm_verifier_cache": "exact_target_cache_retained_from_mapping_source_prefill",
            "only_exact_target_tokens_committed": True,
        },
        "results": rows,
    }
    write_json_atomic(args.output, payload)
    return payload


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--mapper", type=Path, required=True)
    parser.add_argument("--proposer-checkpoint", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prompt", action="append")
    parser.add_argument("--prompts-file", type=Path)
    parser.add_argument("--prefix", default="")
    parser.add_argument("--draft-device", default="cuda:0")
    parser.add_argument("--target-device", default="cuda:1")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--proposal-length", type=int, default=2)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument(
        "--local-files-only", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--stop-at-eos", action="store_true")
    args = parser.parse_args(argv)
    if args.proposal_length <= 0 or args.max_new_tokens <= 0:
        parser.error("proposal-length and max-new-tokens must be positive")
    if args.warmups < 0 or args.repetitions <= 0:
        parser.error("warmups must be non-negative and repetitions must be positive")
    if not args.prompt and args.prompts_file is None:
        parser.error("provide --prompt or --prompts-file")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    payload = run(args)
    print(json.dumps(payload, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
