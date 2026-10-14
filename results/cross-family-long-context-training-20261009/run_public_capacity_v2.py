#!/usr/bin/env python3
"""Public-model capacity only: five ascending full four-context mapper updates.

Each budget first allocates AdamW moments through a real zero-gradient priming
step, then measures full backward with those same moments resident.

No parent checkpoint or prepared experiment split is accepted by this runner.
The scripted facts and randomly initialized mapper establish allocation and
backward feasibility only; their losses are not scientific quality results.
"""
from __future__ import annotations

import argparse
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import asdict
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any

sys.dont_write_bytecode = True
import gpu_parity_smoke as smoke  # noqa: E402
import canonical_qualification_runner_v2 as qualification  # noqa: E402
import run_public_capacity as predecessor  # noqa: E402
import long_context_runtime_v2 as implementation  # noqa: E402
import prepare_campaign as preparation  # noqa: E402
import prepare_cases as cases_helper  # noqa: E402
import run_training as training  # noqa: E402
import torch  # noqa: E402

SCHEMA = "long-context-public-capacity/v2"
ROOT = smoke.ROOT
BUDGETS = (8192, 16384, 32768, 49152, 65536)
RANDOM_MAPPER_SEED = 202610096
CHUNK_TOKENS = 1024
EOS_IDS = [151645, 151643]
QUALIFICATION_SCHEMA = "long-context-canonical-qualification/v2"
QUALIFICATION_RUNNER_SHA256 = "40986a6c3308587a2c6fa84dbb5f2558e13ac0647dff338399b23393bfe7feef"
QUALIFICATION_POLICY_SHA256 = "71d84212e2e7b71cdb902f08fa8533981c66e9304503a1fa94e2b300c34251f3"
CAPACITY_PREDECESSOR_SHA256 = "fd7dc59397aee523bfb07b8e96242f945fc6e3d9dac2182b5c68bfc2ef98d033"
CANONICAL_QUALIFICATION_DONE_SHA256: str | None = "e16e5720ff26e6e4230b5b13bbe1b08a36ee559c975c4a146e19df12ffbea4bd"
QUALIFICATION_CONFIGS = predecessor.QUALIFICATION_CONFIGS
CANONICAL_METHOD = {"name": "fixed-token-block-v2", "block_tokens": 1024,
    "block_origin": 0, "tail_padding": "raw BF16 zeros before FP32 normalization; padding discarded",
    "legacy_parity_claimed": False, "reference_tie_rule": "lowest sorted negative token ID", "capture_runtime": "long_context_runtime_v2.capture_training_pair_cpu",
    "update_runtime": "long_context_runtime_v2.streamed_four_context_update"}
CAPACITY_ONLY = {
    "capacity_only": True, "scientific_quality_result": False,
    "parent_checkpoint_loaded": False, "experiment_split_read": False,
    "synthetic_cases_from_this_script_only": True,
    "canonical_method_only": True, "legacy_parity_claimed": False,
}
LIMITATIONS = [
    "One zero-gradient AdamW priming step then one full synthetic four-context update per budget; no quality or speed claim.",
    "Success proves this allocation/backward path only, not sustained training or other data shapes.",
    "Public models persist across ascending budgets; mapper and AdamW are freshly initialized per budget.",
    "CUDA peak allocated and reserved bytes are allocator measurements, not total device usage.",
    "No native baseline, generation accuracy, parent checkpoint, or held-out data is used.",
]


def read(path: Path) -> Any:
    return json.loads(path.read_bytes())


def digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def source_index() -> dict[str, dict[str, str]]:
    here = Path(__file__).resolve().parent
    for module, name, expected in ((qualification, "canonical_qualification_runner_v2.py", QUALIFICATION_RUNNER_SHA256),
                                  (predecessor, "run_public_capacity.py", CAPACITY_PREDECESSOR_SHA256)):
        if (not isinstance(module.__file__, str) or Path(module.__file__).resolve() != here / name
                or training.sha(here / name) != expected):
            raise ValueError("capacity dependency source origin or bytes differ")
    policy = qualification.load_policy()
    if qualification.POLICY_SHA256 != QUALIFICATION_POLICY_SHA256:
        raise ValueError("capacity qualification policy pin differs")
    result = qualification.source_index(policy)
    for module in (implementation,):
        if not isinstance(module.__file__, str) or Path(module.__file__).resolve() != here / "long_context_runtime_v2.py":
            raise ValueError("capacity must use the canonical runtime origin")
    for filename in (__file__, predecessor.__file__, preparation.__file__, cases_helper.__file__):
        if not isinstance(filename, str):
            raise ValueError("capacity helper has no concrete source origin")
        path = Path(filename).resolve()
        result[path.name] = {"path": str(path), "sha256": training.sha(path)}
    return result


# Pinned predecessor pure raw arithmetic checks; no legacy admission path is exposed.
_sha256_value = predecessor._sha256_value
_finite_number = predecessor._finite_number
_comparison_pass = predecessor._comparison_pass
_qualification_comparison = predecessor._qualification_comparison
_elementwise_failures = predecessor._elementwise_failures


def _qualification_precision(record: Mapping[str, Any], config: Mapping[str, Any], precision: str) -> None:
    if digest(record.get("config")) != digest(config) or record.get("precision") != precision:
        raise ValueError("qualification precision/configuration differs")
    captures = record.get("capture_checks")
    if not isinstance(captures, list) or len(captures) != 4:
        raise ValueError("qualification must verify four captures")
    if record.get("capture_checks_passed") is not True:
        raise ValueError("qualification capture check did not pass")
    for index, (capture, tokens) in enumerate(zip(captures, config["prefix_tokens"], strict=True)):
        if (type(capture.get("context")) is not int or capture["context"] != index
                or type(capture.get("target_tokens")) is not int or capture["target_tokens"] != tokens
                or capture.get("source_tokens") != math.ceil(3 * tokens / 2)
                or capture.get("source_sparse_no_dense_verified") is not True
                or set(capture.get("capture_sha256", {})) != {"source", "target"}
                or not all(_sha256_value(value) for value in capture["capture_sha256"].values())):
            raise ValueError("qualification capture geometry or sparse proof differs")
        for name, layers in (("source", 3), ("target", 2)):
            value = capture[name]
            if (value.get("shape") != [layers, tokens, 256] or value.get("tolerance") != smoke.TOLERANCES["capture"]
                    or any(not _finite_number(value.get(key)) or value[key] < 0 for key in ("max_abs_error", "relative_l2_error"))
                    or value["relative_l2_error"] > smoke.TOLERANCES["capture"]["relative_l2"]):
                raise ValueError("qualification raw capture check differs")
    for name, expected in smoke.RECEIVER_MAP.items():
        module = record.get("receiver_modules", {}).get(name, {})
        if (module.get("tensor_devices") != [f"cuda:{expected}"]
                or module.get("hook_execution_device") not in (str(expected), f"cuda:{expected}")
                or not isinstance(module.get("hook"), str) or module["hook"] in ("", "None")):
            raise ValueError("qualification CUDA receiver placement differs")
    before, after = record.get("frozen_models_sha256_before"), record.get("frozen_models_sha256_after")
    if (not isinstance(before, dict) or set(before) != {"source", "target"} or before != after
            or not all(_sha256_value(value) for value in before.values())
            or record.get("frozen_model_gradients_absent") is not True
            or record.get("frozen_mapper_state_unchanged") is not True):
        raise ValueError("qualification frozen model or mapper proof differs")
    mapper_hashes = record.get("frozen_mapper_state_sha256")
    if (not isinstance(mapper_hashes, dict)
            or set(mapper_hashes) != {"fresh_full_reference", "fresh_full_control", "streamed"}
            or any(set(value) != {"before", "after"} or not _sha256_value(value["before"])
                   or value["before"] != value["after"] for value in mapper_hashes.values())
            or len({value["before"] for value in mapper_hashes.values()}) != 1):
        raise ValueError("qualification frozen mapper hashes differ")
    dtype = "torch.float32" if precision == "fp32" else "torch.bfloat16"
    expected_dtypes = {
        "frozen_source": {"parameter_dtypes": [dtype], "buffer_dtypes": ["torch.float32"]},
        "frozen_receiver": {"parameter_dtypes": [dtype], "buffer_dtypes": ["torch.float32"]},
        "mapper": {"parameter_dtypes": ["torch.float32"], "buffer_dtypes": ["torch.float32", "torch.int64"]},
        "capture": {"source_dtypes": ["torch.bfloat16"], "target_dtypes": ["torch.bfloat16"], "devices": ["cpu"]},
        "cache_probe": {"layers": 2, "key_dtypes": [dtype], "value_dtypes": [dtype],
                        "key_devices": ["cuda:1", "cuda:7"], "value_devices": ["cuda:1", "cuda:7"],
                        "uses_actual_canonical_cache_builder": True, "use_checkpoint": True},
        "not_end_to_end_fp32": True,
    }
    if digest(record.get("dtype_evidence")) != digest(expected_dtypes):
        raise ValueError("qualification actual model/capture/cache precision differs")
    control_strict, _ = _qualification_comparison(record["fresh_full_control"])
    streamed_strict, streamed_norm = _qualification_comparison(record["streamed_vs_fresh_full"])
    if (not control_strict or not streamed_norm or (precision == "fp32" and not streamed_strict)
            or record.get("fresh_full_control_original_strict_passed") is not control_strict
            or record.get("streamed_vs_fresh_full_original_strict_passed") is not streamed_strict
            or record.get("streamed_vs_fresh_full_global_norm_passed") is not streamed_norm):
        raise ValueError("qualification raw FP32/fresh-control/global-norm criteria failed")
    for field, comparison in (("fresh_full_control_elementwise_failures", "fresh_full_control"),
                              ("streamed_vs_fresh_full_elementwise_failures", "streamed_vs_fresh_full")):
        if (not isinstance(record.get(field), list)
                or sorted(record[field]) != sorted(_elementwise_failures(record[comparison]))):
            raise ValueError("qualification must preserve original elementwise failures")


def _canonical_precision(record: Mapping[str, Any], config: Mapping[str, Any], precision: str) -> None:
    _qualification_precision(record, config, precision)
    if any(type(record.get(key)) is not int or record[key] != expected for key, expected in
           {"canonical_block_tokens": 1024, "contexts": 4, "questions": 32, "supervised_tokens": 64}.items()):
        raise ValueError("canonical qualification block or objective geometry differs")
    if any(capture.get("actual_v2_capture_exercised") is not True for capture in record["capture_checks"]):
        raise ValueError("canonical qualification must exercise the actual v2 capture")
    checks = record.get("cache_checks")
    if not isinstance(checks, list) or len(checks) != 4 or record.get("cache_checks_passed") is not True:
        raise ValueError("canonical qualification cache coverage differs")
    exact = True
    dtype = "torch.float32" if precision == "fp32" else "torch.bfloat16"
    for index, (context, tokens) in enumerate(zip(checks, config["prefix_tokens"], strict=True)):
        if type(context.get("context")) is not int or context["context"] != index or set(context.get("layers", {})) != {"0", "1"}:
            raise ValueError("canonical qualification cache context/layer product differs")
        for layer, leaves in context["layers"].items():
            if set(leaves) != {"key", "value"}:
                raise ValueError("canonical qualification K/V cache product differs")
            for leaf in leaves.values():
                if not _comparison_pass(leaf, "cache", [1, 1, tokens, 128]):
                    raise ValueError("canonical qualification raw strict cache comparison failed")
                device = f"cuda:{1 if layer == '0' else 7}"
                if (leaf.get("dtype") != dtype or leaf.get("device") != device
                        or type(leaf.get("exact_equal")) is not bool):
                    raise ValueError("canonical qualification cache dtype/device/exact flag differs")
                if leaf["exact_equal"] and (leaf["max_abs_error"] != 0 or leaf["relative_l2_error"] != 0):
                    raise ValueError("canonical exact cache flag contradicts raw error")
                exact = exact and leaf["exact_equal"]
    if record.get("cache_exact_equal") is not exact:
        raise ValueError("canonical qualification exact cache summary differs")


def _source_digests(sources: Any) -> dict[str, str]:
    """Preserve recorded origins while comparing byte identity across immutable bundles."""
    if not isinstance(sources, dict) or not sources:
        raise ValueError("qualification source inventory is absent")
    result = {}
    for name, value in sources.items():
        if (not isinstance(name, str) or not isinstance(value, dict) or set(value) != {"path", "sha256"}
                or not isinstance(value["path"], str) or not Path(value["path"]).is_absolute()
                or Path(value["path"]).name != name or not _sha256_value(value["sha256"])):
            raise ValueError("qualification source entry differs")
        result[name] = value["sha256"]
    return result


def verify_canonical_qualification(done_path: Path, expected_sha256: str,
                                    sources: Mapping[str, Mapping[str, str]]) -> dict[str, Any]:
    """Recompute every raw fixed-block criterion; no failed historical run can admit."""
    if not _sha256_value(CANONICAL_QUALIFICATION_DONE_SHA256):
        raise ValueError("canonical qualification DONE pin is unresolved")
    if expected_sha256 != CANONICAL_QUALIFICATION_DONE_SHA256:
        raise ValueError("canonical qualification DONE argument differs from frozen pin")
    current_sources = source_index()
    if current_sources != sources:
        raise ValueError("current capacity source closure differs")
    policy = qualification.load_policy()
    expected_sources = qualification.source_index(policy)
    if any(sources.get(name) != value for name, value in expected_sources.items()):
        raise ValueError("canonical qualification runtime source closure differs")
    folder = done_path.parent
    if (done_path.name != "DONE.json" or any((folder / name).exists() for name in ("FAILED.json", "PARTIAL.json"))):
        raise ValueError("canonical qualification did not complete cleanly")
    for name in ("DONE.json", "RESULT.json", "RESERVED.json"):
        path = folder / name
        if not path.is_file() or path.is_symlink():
            raise ValueError("canonical qualification requires regular terminal evidence")
    if training.sha(done_path) != expected_sha256:
        raise ValueError("canonical qualification DONE pin differs")
    done, result, reservation = (read(folder / name) for name in ("DONE.json", "RESULT.json", "RESERVED.json"))
    status = "qualified_canonical_one_step_numerically"
    historical_sources = reservation.get("source_sha256")
    if _source_digests(historical_sources) != _source_digests(expected_sources):
        raise ValueError("canonical qualification historical source digests differ")
    for value in (done, result, reservation):
        if (value.get("schema_version") != QUALIFICATION_SCHEMA
                or any(value.get(key) is not flag for key, flag in qualification.FLAGS.items())
                or value.get("policy_sha256") != QUALIFICATION_POLICY_SHA256
                or value.get("source_sha256") != historical_sources):
            raise ValueError("canonical qualification schema/flags/policy/source binding differs")
    if (done.get("status") != status or result.get("status") != status or reservation.get("status") != "reserved"
            or done.get("all_predeclared_configurations_passed") is not True
            or reservation.get("machine_sha256") != smoke.MACHINE_SHA256
            or done.get("result_sha256") != training.sha(folder / "RESULT.json")
            or done.get("reservation_sha256") != training.sha(folder / "RESERVED.json")
            or result.get("reservation_sha256") != done["reservation_sha256"]
            or digest(result.get("policy")) != digest(policy) or digest(reservation.get("policy")) != digest(policy)):
        raise ValueError("canonical qualification terminal chain or policy differs")
    if any(result.get(key) != value for key, value in reservation.items() if key != "status"):
        raise ValueError("canonical qualification result changed reserved admission")
    if reservation.get("reference_source_sha256") != QUALIFICATION_RUNNER_SHA256:
        raise ValueError("canonical independent reference source differs")
    recorded_runtime = result.get("runtime")
    if (not isinstance(recorded_runtime, dict) or set(recorded_runtime) != {"python", "packages", "cuda_initialized"}
            or recorded_runtime["cuda_initialized"] is not False
            or recorded_runtime["packages"] != training.RUNTIME_VERSIONS
            or not isinstance(recorded_runtime["python"], str)):
        raise ValueError("canonical qualification recorded runtime differs")
    python_parts = recorded_runtime["python"].split(".")
    if len(python_parts) != 3 or python_parts[:2] != ["3", "10"] or not python_parts[2].isdigit():
        raise ValueError("canonical qualification recorded Python version differs")
    old_failure = qualification.load_legacy_failure(Path(result["legacy_failure"]["failed_path"]), policy)
    if old_failure != result["legacy_failure"] or old_failure != reservation.get("legacy_failure"):
        raise ValueError("canonical qualification must preserve every historical failed artifact")
    prior_failure = qualification.load_prior_canonical_failure(
        Path(result["prior_canonical_failure"]["failed_path"]), policy, old_failure)
    if prior_failure != result["prior_canonical_failure"] or prior_failure != reservation.get("prior_canonical_failure"):
        raise ValueError("canonical qualification must preserve prior incorrect-reference failure")
    matrix = result.get("matrix", {})
    records = matrix.get("records")
    if (matrix.get("all_predeclared_configurations_passed") is not True or not isinstance(records, list) or len(records) != 12
            or digest([record.get("config") for record in records]) != digest(QUALIFICATION_CONFIGS)):
        raise ValueError("canonical qualification requires the exact twelve-configuration product")
    report_names = {f"configuration-{index:02d}.json" for index in range(12)}
    report_hashes = result.get("reports_sha256")
    if (not isinstance(report_hashes, dict) or set(report_hashes) != report_names or done.get("reports_sha256") != report_hashes
            or (folder / "reports").is_symlink() or {p.name for p in (folder / "reports").iterdir()} != report_names):
        raise ValueError("canonical qualification report inventory differs")
    for index, (record, config) in enumerate(zip(records, QUALIFICATION_CONFIGS, strict=True)):
        path = folder / "reports" / f"configuration-{index:02d}.json"
        if not path.is_file() or path.is_symlink() or training.sha(path) != report_hashes[path.name]:
            raise ValueError("canonical qualification raw report hash differs")
        stored = read(path)
        if (stored.get("schema_version") != QUALIFICATION_SCHEMA or digest(stored.get("report")) != digest(record)
                or any(stored.get(key) is not flag for key, flag in qualification.FLAGS.items())):
            raise ValueError("canonical qualification raw report differs from matrix")
        if any(record.get(key) is not True for key in ("gpu_fp32_mathematical_parity_passed", "bf16_fresh_full_control_passed",
                "bf16_numerical_qualification_passed", "strict_capture_cache_checks_passed", "passed")):
            raise ValueError("canonical qualification contains an unqualified configuration")
        for precision in ("fp32", "bf16"):
            _canonical_precision(record[precision], config, precision)
    times = (old_failure["finished"], prior_failure["finished"], reservation.get("started"), result.get("finished"), done.get("finished"))
    if any(not _finite_number(value) for value in times) or list(times) != sorted(times):
        raise ValueError("canonical qualification chronology differs")
    return {"done_sha256": expected_sha256, "result_sha256": done["result_sha256"],
        "reservation_sha256": done["reservation_sha256"], "reports_sha256": report_hashes,
        "source_sha256": historical_sources, "current_runtime_source_sha256": expected_sources,
        "policy_sha256": QUALIFICATION_POLICY_SHA256,
        "legacy_failure": old_failure, "prior_canonical_failure": prior_failure, "configurations": 12, "canonical_method": CANONICAL_METHOD,
        "legacy_parity_claimed": False, "one_step_numerical_qualification_only": True,
        "not_end_to_end_fp32": True, "captures_remain_bf16": True, "cache_dtype_follows_receiver_weights": True,
        "bf16_original_strict_failures": [record["config"] for record in records
            if not record["bf16"]["streamed_vs_fresh_full_original_strict_passed"]]}


def verify_public_inputs(public_manifest: Path, source_model: Path, target_model: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    # The preparation verifier binds tokenizers, original configs and EOS; the
    # training verifier streams through every public model shard before CUDA.
    bindings = preparation.verify_model_files(public_manifest, source_model, target_model, EOS_IDS)
    config = {"source": str(source_model.resolve()), "target": str(target_model.resolve()),
              "tokenizer_bindings": bindings, "target_runtime_config": training.TARGET_RUNTIME_CONFIG,
              "target_generation_eos_ids": EOS_IDS}
    inventory = training.verify_public_model_inventory(public_manifest, config)
    return config, inventory


def file_stamps(inventory: Mapping[str, Any]) -> dict[str, list[int]]:
    """Detect file replacement after the fresh streaming content-hash audit."""
    result = {}
    for model in inventory.values():
        for relative in model["files_sha256"]:
            path = Path(model["path"]) / relative
            value = path.stat()
            result[str(path)] = [value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns, value.st_ctime_ns]
    return result


def scripted_base(tokenizer: Any) -> dict[str, Any]:
    """An explicit public toy fact set, unrelated to prepared experiment cases."""
    names = ("cedar", "maple", "pine", "oak", "elm", "birch", "ash", "willow")
    colors = ("red", "blue", "green", "yellow", "white", "black", "purple", "orange")
    wrong = (colors[1], colors[0], *colors[2:])
    system = {"role": "system", "content": cases_helper.SYSTEM_PROMPT}
    question = {"role": "user", "content": "What color is the cedar box?"}

    def render(values: tuple[str, ...]) -> tuple[str, str]:
        document = "Box records:\n" + "\n".join(f"The {name} box is {color}." for name, color in zip(names, values, strict=True))
        messages = [system, {"role": "user", "content": document},
                    {"role": "assistant", "content": "I will use these records."}]
        whole = tokenizer.apply_chat_template(messages + [question], tokenize=False,
            add_generation_prompt=True, enable_thinking=False)
        marker = "<|im_start|>user\n"
        if marker not in whole:
            raise ValueError("pinned target chat template lacks the stable question boundary")
        boundary = whole.rindex(marker)
        return whole[:boundary], whole[boundary:]

    prefix, suffix = render(colors)
    wrong_prefix, wrong_suffix = render(wrong)
    if suffix != wrong_suffix:
        raise ValueError("scripted counterfactual changed the question")
    empty = tokenizer.apply_chat_template([system, question], tokenize=False,
        add_generation_prompt=True, enable_thinking=False)
    return {"id": "public-capacity-scripted-base-v1", "base_id": "public-capacity-scripted-base-v1",
            "prefix": prefix, "wrong_prefix": wrong_prefix, "suffix": suffix, "empty": empty,
            "answer": "red", "wrong_answer": "blue", "records": 8}


def safe_geometry(contexts: Sequence[Mapping[str, Any]], budget: int) -> dict[str, Any]:
    if [case["context_name"] for case in contexts] != list(cases_helper.CONTEXT_ORDER):
        raise ValueError("capacity requires the exact four-context product")
    rows = []
    for case in contexts:
        if (case["total_token_budget"] != budget or len(case["questions"]) != 8
                or case["questions_per_context"] != 8 or case["supervised_tokens_per_context"] != 16
                or case["target_prefix_tokens"] + case["max_question_suffix_tokens"] + 8 > budget
                or case["source_tokens"] > 131072
                or not 0 <= case["unused_budget_tokens"] < case["next_padding_unit_tokens"]):
            raise ValueError("capacity case does not fill the declared total budget")
        rows.append({key: case[key] for key in ("context_name", "source_tokens", "target_prefix_tokens",
            "max_question_suffix_tokens", "max_new_tokens", "unused_budget_tokens", "next_padding_unit_tokens",
            "source_token_hash", "target_token_hash", "permutation_sha256")})
    return {"total_token_budget": budget, "contexts": 4, "questions": 32, "supervised_tokens": 64,
            "base_id_sha256": hashlib.sha256(contexts[0]["base_id"].encode()).hexdigest(),
            "factual_identity_sha256": sorted({cases_helper.identity(case["prefix"]) for case in contexts}),
            "context_rows": rows, "generated_contexts_sha256": digest(contexts),
            "case_text_exported": False, "input_token_arrays_exported": False}


def capture_case(runtime: Any, source_tokenizer: Any, target_tokenizer: Any,
                 case: Mapping[str, Any], *, token_chunk_size: int) -> dict[str, torch.Tensor]:
    prefix = case["prefix"]
    source_encoding = source_tokenizer(
        prefix, add_special_tokens=False, return_offsets_mapping=True
    )
    target_encoding = target_tokenizer(
        prefix, add_special_tokens=False, return_offsets_mapping=True
    )
    plan = training.token_overlap_plan(
        source_encoding["offset_mapping"],
        target_encoding["offset_mapping"],
        text_length=len(prefix),
    )
    source_ids = torch.tensor(
        [source_encoding["input_ids"]],
        dtype=torch.long,
        device=training._model_input_device(runtime.source),
    )
    target_ids = torch.tensor(
        [target_encoding["input_ids"]],
        dtype=torch.long,
        device=training._model_input_device(runtime.target),
    )
    return implementation.capture_training_pair_cpu(
        runtime.source,
        runtime.target,
        source_ids,
        target_ids,
        plan,
        token_chunk_size=token_chunk_size,
    )



class LazyCaptures(Sequence[Mapping[str, torch.Tensor]]):
    """Capture each context only as the objective consumes it; retain no tensors."""
    def __init__(self, count: int, capture: Callable[[int], Mapping[str, torch.Tensor]]) -> None:
        self.context_count, self.capture = count, capture
        self.visited: list[int] = []

    def __len__(self) -> int:
        return self.context_count

    def __getitem__(self, index: Any) -> Any:
        if type(index) is not int or index < 0 or index >= self.context_count:
            raise IndexError(index)
        if index != len(self.visited):
            raise ValueError("capacity capture must be consumed once in order")
        self.visited.append(index)
        return self.capture(index)

    def __iter__(self) -> Iterator[Mapping[str, torch.Tensor]]:
        for index in range(self.context_count):
            yield self[index]


def initialize_random_mapper(mapper: Any) -> dict[str, Any]:
    torch.manual_seed(RANDOM_MAPPER_SEED)
    with torch.no_grad():
        mapper.x_mean.zero_()
        mapper.x_scale.fill_(1.0)
        mapper.y_mean.zero_()
        mapper.y_scale.fill_(1.0)
        mapper.weight.normal_(std=1.0 / math.sqrt(mapper.weight.shape[1]))
        mapper.bias.zero_()
        mapper.down.normal_(std=1.0 / math.sqrt(mapper.down.shape[1]))
        mapper.up.normal_(std=0.01)
    for parameter in mapper.parameters():
        parameter.grad = None
    qualification.canonical_mapper.configure_residual_only(mapper)
    return {"initialization": "random-affine-and-residual", "seed": RANDOM_MAPPER_SEED,
            "rank": mapper.down.shape[-1], "parent_checkpoint_loaded": False,
            "affine_and_down_std": 1.0 / math.sqrt(mapper.weight.shape[1]), "up_std": 0.01}


def tensor_metadata(model: Any) -> dict[str, Any]:
    """No model-sized CPU snapshot: versions/storage detect in-process mutations."""
    return {name: [str(parameter.device), str(parameter.dtype), list(parameter.shape),
                   parameter.data_ptr(), parameter._version, parameter.requires_grad]
            for name, parameter in model.named_parameters()}


def finite_tensor(tensor: torch.Tensor) -> bool:
    if tensor.ndim == 0:
        return bool(torch.isfinite(tensor))
    return all(bool(torch.isfinite(layer).all()) for layer in tensor)


def optimizer_parameters(optimizer: Any, mapper: Any) -> None:
    parameters = [parameter for group in optimizer.param_groups for parameter in group["params"]]
    if {id(parameter) for parameter in parameters} != {id(mapper.down), id(mapper.up)} or len(parameters) != 2:
        raise ValueError("capacity optimizer must contain down/up only")


def optimizer_summary(optimizer: Any, mapper: Any, *, expected_step: int = 1,
                      require_gradients: bool = True) -> dict[str, Any]:
    optimizer_parameters(optimizer, mapper)
    if type(expected_step) is not int or expected_step < 1:
        raise ValueError("positive expected optimizer step required")
    if len(optimizer.state) != 2:
        raise ValueError("AdamW must allocate exactly two residual states")
    records = {}
    for name in ("down", "up"):
        parameter = getattr(mapper, name)
        state = optimizer.state.get(parameter)
        if not isinstance(state, dict) or set(state) != {"step", "exp_avg", "exp_avg_sq"}:
            raise ValueError("complete AdamW state was not allocated")
        if float(state["step"]) != float(expected_step):
            raise ValueError("capacity optimizer step differs")
        if ((require_gradients and parameter.grad is None)
                or (parameter.grad is not None and not finite_tensor(parameter.grad)) or not finite_tensor(parameter)):
            raise FloatingPointError("nonfinite/missing residual state or gradient")
        for key in ("exp_avg", "exp_avg_sq"):
            value = state[key]
            if value.shape != parameter.shape or value.device != parameter.device or value.dtype != parameter.dtype or not finite_tensor(value):
                raise ValueError("AdamW moment allocation or values differ")
        records[name] = {"step": expected_step, "parameter_shape": list(parameter.shape), "device": str(parameter.device),
                         "moment_bytes": sum(state[key].numel() * state[key].element_size() for key in ("exp_avg", "exp_avg_sq")),
                         "finite": True}
    return {"parameters": records, "state_entries": len(optimizer.state),
            "moment_bytes": sum(row["moment_bytes"] for row in records.values())}


def moment_storages(optimizer: Any, mapper: Any) -> tuple[tuple[Any, ...], ...]:
    """Local identity check; no moment values or device pointers are exported."""
    return tuple((name, key, str(value.device), str(value.dtype), tuple(value.shape), value.data_ptr())
                 for name in ("down", "up") for key in ("exp_avg", "exp_avg_sq")
                 for value in [optimizer.state[getattr(mapper, name)][key]])


def prime_optimizer(optimizer: Any, mapper: Any) -> dict[str, Any]:
    """Allocate states through AdamW itself, without a model forward or manual state writes."""
    optimizer_parameters(optimizer, mapper)
    if optimizer.state:
        raise ValueError("priming requires a fresh optimizer")
    for parameter in (mapper.down, mapper.up):
        if parameter.grad is not None:
            raise ValueError("priming requires absent residual gradients")
        parameter.grad = torch.zeros_like(parameter)
    optimizer.step()
    state = optimizer_summary(optimizer, mapper, expected_step=1)
    for parameter in (mapper.down, mapper.up):
        if any(bool((optimizer.state[parameter][key] != 0).any()) for key in ("exp_avg", "exp_avg_sq")):
            raise ValueError("zero-gradient priming produced nonzero moments")
    optimizer.zero_grad(set_to_none=True)
    return {"method": "real-zero-gradient-adamw-step", "optimizer_step": 1,
            "model_forward_or_backward_performed": False, "zero_moments_verified": True,
            "weight_decay_applied_to_random_residual": True, "optimizer_state": state,
            "post_priming_parameter_sha256": {name: smoke.tensor_hash(getattr(mapper, name)) for name in ("down", "up")}}


def full_update_with_resident_moments(mapper: Any, target: Any, captures: Any, groups: Any,
                                    optimizer: Any, resident_storages: tuple[tuple[Any, ...], ...]) -> dict[str, Any]:
    before = optimizer_summary(optimizer, mapper, expected_step=1, require_gradients=False)
    if moment_storages(optimizer, mapper) != resident_storages:
        raise ValueError("primed AdamW moments were replaced before full backward")
    result = implementation.streamed_four_context_update(mapper, target, captures, groups,
        optimizer, token_chunk_size=CHUNK_TOKENS, mse_weight=0.05, margin_weight=0.1,
        margin=1.0, gradient_clip=1.0, use_checkpoint=True)
    metrics = asdict(result)
    validate_metrics(metrics)
    after = optimizer_summary(optimizer, mapper, expected_step=2)
    if moment_storages(optimizer, mapper) != resident_storages:
        raise ValueError("AdamW moment storage was replaced during full backward")
    return {"metrics": metrics, "optimizer_state_before": before, "optimizer_state_after": after,
            "primed_moment_storages_retained": True, "moments_resident_during_capture_and_backward": True}


def validate_metrics(metrics: Mapping[str, Any]) -> None:
    if any(type(metrics.get(key)) is not int or metrics[key] != value
           for key, value in {"contexts": 4, "questions": 32, "supervised_tokens": 64}.items()):
        raise ValueError("capacity update was not the full four-context objective")
    for key in ("ce", "mse", "hinge", "loss", "gradient_norm"):
        if type(metrics.get(key)) not in (int, float) or not math.isfinite(metrics[key]):
            raise FloatingPointError("capacity metrics must be finite")
    if metrics["gradient_norm"] <= 0 or not math.isclose(
        metrics["loss"], metrics["ce"] + 0.05 * metrics["mse"] + 0.1 * metrics["hinge"], rel_tol=1e-6, abs_tol=1e-6):
        raise ValueError("capacity objective arithmetic or gradient differs")


def event(name: str, **values: Any) -> None:
    print(json.dumps({"event": name, "time": time.time(), **values}, sort_keys=True, allow_nan=False), flush=True)


def peaks() -> dict[str, Any]:
    return {str(i): {"allocated_bytes": torch.cuda.max_memory_allocated(i),
                     "reserved_bytes": torch.cuda.max_memory_reserved(i)} for i in range(8)}


def failure_record(exc: BaseException) -> dict[str, Any]:
    return {"error_type": type(exc).__name__, "error_sha256": hashlib.sha256(str(exc).encode()).hexdigest(),
            "out_of_memory": isinstance(exc, torch.OutOfMemoryError), "finished": time.time()}


def execute_budgets(output: Path, run_one: Callable[[int], Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Ascending, once-only state machine; never continue/retry after failure."""
    completed = []
    for budget in BUDGETS:
        stage = output / f"budget-{budget:05d}"
        stage.mkdir()
        smoke.write_new(stage / "RESERVED.json", {"schema_version": SCHEMA, "budget": budget,
            "started": time.time(), "campaign_reservation_sha256": training.sha(output / "RESERVED.json"),
            **CAPACITY_ONLY})
        event("capacity_budget_started", budget=budget)
        try:
            report = dict(run_one(budget))
            validate_metrics(report["metrics"])
            report.update(schema_version=SCHEMA, status="capacity_passed", budget=budget,
                          reservation_sha256=training.sha(stage / "RESERVED.json"), **CAPACITY_ONLY)
            smoke.write_new(stage / "RESULT.json", report)
            done = {"schema_version": SCHEMA, "status": "complete", "budget": budget,
                "result_sha256": training.sha(stage / "RESULT.json"),
                "reservation_sha256": training.sha(stage / "RESERVED.json"), "finished": time.time(), **CAPACITY_ONLY}
            smoke.write_new(stage / "DONE.json", done)
            completed.append({"budget": budget, "done_sha256": training.sha(stage / "DONE.json"),
                              "result_sha256": done["result_sha256"]})
            event("capacity_budget_completed", budget=budget)
        except BaseException as exc:
            smoke.write_new(stage / "FAILED.json", {"schema_version": SCHEMA, "status": "failed", "budget": budget,
                "reservation_sha256": training.sha(stage / "RESERVED.json"), **failure_record(exc), **CAPACITY_ONLY})
            raise
    return completed


def recorded_update(stage: Path, update: int, kind: str,
                    run_update: Callable[[], Mapping[str, Any]]) -> dict[str, Any]:
    """Preserve priming success even when the subsequent full update fails."""
    folder = stage / f"update-{update:02d}"
    folder.mkdir()
    smoke.write_new(folder / "RESERVED.json", {"schema_version": SCHEMA, "update": update, "kind": kind,
        "started": time.time(), "budget_reservation_sha256": training.sha(stage / "RESERVED.json"), **CAPACITY_ONLY})
    try:
        report = dict(run_update())
        report.update(schema_version=SCHEMA, status="complete", update=update, kind=kind,
                      reservation_sha256=training.sha(folder / "RESERVED.json"), **CAPACITY_ONLY)
        smoke.write_new(folder / "RESULT.json", report)
        smoke.write_new(folder / "DONE.json", {"schema_version": SCHEMA, "status": "complete", "update": update,
            "kind": kind, "result_sha256": training.sha(folder / "RESULT.json"),
            "reservation_sha256": training.sha(folder / "RESERVED.json"), "finished": time.time(), **CAPACITY_ONLY})
        return {"report": report, "done_sha256": training.sha(folder / "DONE.json"),
                "result_sha256": training.sha(folder / "RESULT.json")}
    except BaseException as exc:
        failure = {"schema_version": SCHEMA, "status": "failed", "update": update, "kind": kind,
            "reservation_sha256": training.sha(folder / "RESERVED.json"), **failure_record(exc), **CAPACITY_ONLY}
        if torch.cuda.is_initialized():
            try:
                failure["cuda_peak_memory"] = peaks()
            except Exception:
                failure["cuda_peak_memory_unavailable"] = True
        smoke.write_new(folder / "FAILED.json", failure)
        raise


def verify_loaded_runtime(runtime: Any, config: Mapping[str, Any]) -> dict[str, Any]:
    binding = training.validate_runtime_binding(runtime, config)
    source_devices = {str(parameter.device) for parameter in runtime.source.parameters()}
    if source_devices != {"cuda:0"} or runtime.source.config.num_hidden_layers != 32:
        raise ValueError("public source placement/geometry differs")
    if runtime.target.config.num_hidden_layers != 80:
        raise ValueError("public target geometry differs")
    if runtime.target.generation_config.eos_token_id != EOS_IDS:
        raise ValueError("actual receiver generation EOS differs")
    for model in (runtime.source, runtime.target):
        if any(parameter.dtype != torch.bfloat16 or parameter.requires_grad or parameter.grad is not None
               or parameter.device.type != "cuda" for parameter in model.parameters()):
            raise ValueError("models must be frozen CUDA BF16 with no offload")
        if getattr(model.config, "_attn_implementation", None) != "sdpa":
            raise ValueError("capacity requires the fixed SDPA implementation")
    expected_map = implementation.contiguous_balanced_qwen_device_map(80)
    for name, device in expected_map.items():
        module = dict(runtime.target.named_modules())[name]
        if {str(parameter.device) for parameter in module.parameters()} != {f"cuda:{device}"}:
            raise ValueError("actual receiver parameter placement differs from the map")
    if runtime.mapper.weight.device != torch.device("cuda:0") or runtime.mapper.down.shape[-1] != 64:
        raise ValueError("capacity mapper placement/rank differs")
    return binding


def run(*, output: Path, public_manifest: Path, source_model: Path, target_model: Path,
        canonical_qualification_done: Path, canonical_qualification_done_sha256: str) -> dict[str, Any]:
    if torch.cuda.is_initialized() or training.sha(Path("/etc/machine-id")) != smoke.MACHINE_SHA256:
        raise ValueError("capacity requires original-host pre-CUDA admission")
    leases = smoke.verify_leases(os.environ)
    output = smoke.validate_output(output)
    if os.environ.get("CUDA_VISIBLE_DEVICES") not in (None, "0,1,2,3,4,5,6,7"):
        raise ValueError("physical CUDA device numbering must remain 0..7")
    sources = source_index()
    if any(not Path(item["path"]).is_relative_to(ROOT) for item in sources.values()):
        raise ValueError("capacity helpers must originate in the campaign root")
    versions = training.verify_runtime_versions()
    numerical = training.configure_numerical_policy()
    numerical["capacity_mapper_seed"] = RANDOM_MAPPER_SEED
    integration = {"canonical_qualification": verify_canonical_qualification(
        canonical_qualification_done, canonical_qualification_done_sha256, sources)}
    if training.sha(public_manifest) != training.PUBLIC_MANIFEST_SHA256:
        raise ValueError("pinned public manifest differs")
    output.mkdir()
    smoke.write_new(output / "RESERVED.json", {"schema_version": SCHEMA, "status": "reserved", "started": time.time(),
        "source_sha256": sources, "public_manifest_sha256": training.sha(public_manifest),
        "public_model_paths": {"source": str(source_model), "target": str(target_model)},
        **integration, "canonical_method": CANONICAL_METHOD, "runtime_versions": versions, "numerical_policy": numerical,
        "budgets": list(BUDGETS), "token_chunk_size": CHUNK_TOKENS, "leases": leases,
        "limitations": LIMITATIONS, **CAPACITY_ONLY})
    phase: dict[str, Any] = {"stage": "public_model_rehash", "budget": None, "update": None, "context": None}
    try:
        event("capacity_public_inventory_started")
        config, inventory = verify_public_inputs(public_manifest, source_model, target_model)
        stamps = file_stamps(inventory)
        smoke.write_new(output / "PUBLIC-INVENTORY.json", {"schema_version": SCHEMA,
            "public_manifest_sha256": training.sha(public_manifest), "inventory": inventory,
            "fresh_content_rehash": True, "cuda_initialized": torch.cuda.is_initialized()})
        event("capacity_public_inventory_completed")
        source_tokenizer, target_tokenizer = preparation.load_tokenizers(source_model, target_model, EOS_IDS)
        base = scripted_base(target_tokenizer)
        # Freeze every geometry before any model outcome.  Only short Python
        # strings are retained here, never native or mapped cache tensors.
        all_cases = {budget: cases_helper.extend_training_base(base, budget, 0, source_tokenizer, target_tokenizer)
                     for budget in BUDGETS}
        geometry = {str(budget): safe_geometry(contexts, budget) for budget, contexts in all_cases.items()}
        smoke.write_new(output / "GEOMETRY.json", {"schema_version": SCHEMA, "geometry": geometry,
            "scripted_base_sha256": digest(base), "frozen_before_cuda": not torch.cuda.is_initialized(), **CAPACITY_ONLY})
        if torch.cuda.is_initialized():
            raise ValueError("public admission/data construction initialized CUDA")
        phase["stage"] = "public_model_load"
        if torch.cuda.device_count() != 8 or any("A100" not in torch.cuda.get_device_name(i) for i in range(8)):
            raise ValueError("eight admitted A100 GPUs are required")
        event("capacity_model_load_started")
        runtime = implementation.LongContextRuntime.from_pretrained(str(source_model), str(target_model),
                                                                     rank=64, local_files_only=True)
        binding = verify_loaded_runtime(runtime, config)
        model_metadata = {name: tensor_metadata(getattr(runtime, name)) for name in ("source", "target")}
        smoke.write_new(output / "MODELS.json", {"schema_version": SCHEMA, "binding": binding,
            "public_inventory_sha256": training.sha(output / "PUBLIC-INVENTORY.json"),
            "parameter_metadata_sha256": digest(model_metadata), "model_state_copied_to_cpu": False, **CAPACITY_ONLY})
        event("capacity_model_load_completed")

        def run_one(budget: int) -> Mapping[str, Any]:
            phase.update(stage="initialize_budget", budget=budget, update=None, context=None)
            gc.collect()
            initialized = initialize_random_mapper(runtime.mapper)
            frozen_mapper = {name: value for name, value in tensor_metadata(runtime.mapper).items()
                             if name not in {"down", "up"}}
            optimizer = torch.optim.AdamW([runtime.mapper.down, runtime.mapper.up], **smoke.OPTIMIZER)
            contexts = all_cases[budget]
            stage = output / f"budget-{budget:05d}"

            def reset_peaks() -> None:
                for gpu in range(8):
                    torch.cuda.synchronize(gpu)
                    torch.cuda.reset_peak_memory_stats(gpu)

            def priming_update() -> Mapping[str, Any]:
                phase.update(stage="optimizer_state_priming", update=1, context=None)
                reset_peaks()
                started = time.time()
                report = prime_optimizer(optimizer, runtime.mapper)
                for gpu in range(8):
                    torch.cuda.synchronize(gpu)
                return {**report, "cuda_peak_memory": peaks(), "elapsed_seconds": time.time() - started}

            try:
                priming = recorded_update(stage, 1, "zero_gradient_optimizer_priming", priming_update)
                resident_storages = moment_storages(optimizer, runtime.mapper)

                def full_update() -> Mapping[str, Any]:
                    phase.update(stage="full_update_with_resident_moments", update=2, context=None)
                    reset_peaks()
                    started = time.time()
                    groups = [training.question_batches(case, target_tokenizer, EOS_IDS[0]) for case in contexts]

                    def capture(index: int) -> Mapping[str, torch.Tensor]:
                        phase.update(stage="capture_context", context=index)
                        event("capacity_context_capture_started", budget=budget, context=index)
                        result = capture_case(runtime, source_tokenizer, target_tokenizer, contexts[index],
                                                       token_chunk_size=CHUNK_TOKENS)
                        if result["source"].shape[1] != contexts[index]["target_prefix_tokens"] or result["target"].shape[1] != contexts[index]["target_prefix_tokens"]:
                            raise ValueError("actual capacity capture length differs from frozen geometry")
                        phase["stage"] = "four_context_backward"
                        event("capacity_context_capture_completed", budget=budget, context=index)
                        return result

                    captures = LazyCaptures(4, capture)
                    update = full_update_with_resident_moments(runtime.mapper, runtime.target, captures, groups,
                                                               optimizer, resident_storages)
                    if captures.visited != [0, 1, 2, 3]:
                        raise ValueError("not every capacity context was captured exactly once")
                    phase["stage"] = "post_update_validation"
                    current_frozen = {name: value for name, value in tensor_metadata(runtime.mapper).items()
                                      if name not in {"down", "up"}}
                    if current_frozen != frozen_mapper or any(parameter.grad is not None for parameter in runtime.mapper.parameters() if not parameter.requires_grad):
                        raise ValueError("frozen mapper parameters changed")
                    for name in ("source", "target"):
                        model = getattr(runtime, name)
                        if tensor_metadata(model) != model_metadata[name] or any(parameter.grad is not None for parameter in model.parameters()):
                            raise ValueError("frozen public model metadata or gradients changed")
                    for gpu in range(8):
                        torch.cuda.synchronize(gpu)
                    result_peaks = peaks()
                    if source_index() != sources or smoke.verify_leases(os.environ) != leases or file_stamps(inventory) != stamps:
                        raise ValueError("source, leases or freshly verified public files changed")
                    return {**update, "cuda_peak_memory": result_peaks, "elapsed_seconds": time.time() - started,
                        "frozen_model_gradients_absent": True, "frozen_parameter_versions_unchanged": True,
                        "cpu_capture_policy": "on-demand; no capture list; the prior loop item may overlap the next capture",
                        "frozen_parameter_verification": "in-process version/storage metadata; no full-model CPU copy",
                        "model_state_copied_to_cpu": False, "allocator_cache_cleared_between_budgets": False}

                full = recorded_update(stage, 2, "full_four_context_update_with_resident_moments", full_update)
                return {"metrics": full["report"]["metrics"], "geometry": geometry[str(budget)], "random_mapper": initialized,
                        "optimizer": smoke.OPTIMIZER, "optimizer_priming": priming, "full_update": full,
                        "optimizer_steps": 2, "full_objective_updates": 1,
                        "moments_resident_during_capture_and_backward": True,
                        "cuda_peak_memory": full["report"]["cuda_peak_memory"]}
            finally:
                for parameter in runtime.mapper.parameters():
                    parameter.grad = None

        completed = execute_budgets(output, run_one)
        if verify_canonical_qualification(canonical_qualification_done, canonical_qualification_done_sha256, sources) != integration["canonical_qualification"]:
            raise ValueError("canonical qualification evidence changed during capacity")
        done = {"schema_version": SCHEMA, "status": "complete", "capacity_passed": True,
            "optimizer_steps_per_budget": 2, "full_objective_updates_per_budget": 1,
            "moment_allocation_policy": "real zero-gradient AdamW step before full backward; state step1 -> step2",
            "completed_budgets": completed, "source_sha256": sources,
            "canonical_method": CANONICAL_METHOD, **integration,
            "reservation_sha256": training.sha(output / "RESERVED.json"),
            "public_inventory_sha256": training.sha(output / "PUBLIC-INVENTORY.json"),
            "geometry_sha256": training.sha(output / "GEOMETRY.json"), "models_sha256": training.sha(output / "MODELS.json"),
            "finished": time.time(), "limitations": LIMITATIONS, **CAPACITY_ONLY}
        smoke.write_new(output / "DONE.json", done)
        return done
    except BaseException as exc:
        failure = {"schema_version": SCHEMA, "status": "failed", "phase": phase,
            "reservation_sha256": training.sha(output / "RESERVED.json"),
            "completed_budget_done_sha256": {str(b): training.sha(output / f"budget-{b:05d}" / "DONE.json")
                for b in BUDGETS if (output / f"budget-{b:05d}" / "DONE.json").exists()},
            **failure_record(exc), **CAPACITY_ONLY}
        # Allocator counters are safe after OOM; no synchronization or retry.
        if torch.cuda.is_initialized():
            try:
                failure["cuda_peak_memory"] = peaks()
            except Exception:
                failure["cuda_peak_memory_unavailable"] = True
        smoke.write_new(output / "FAILED.json", failure)
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--public-manifest", type=Path, required=True)
    parser.add_argument("--source-model", type=Path, required=True)
    parser.add_argument("--target-model", type=Path, required=True)
    parser.add_argument("--canonical-qualification-done", type=Path, required=True)
    parser.add_argument("--canonical-qualification-done-sha256", required=True)
    args = parser.parse_args()
    run(**vars(args))


if __name__ == "__main__":
    main()
