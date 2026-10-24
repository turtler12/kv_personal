"""kvt-backed runner factory for the Qwen2.5 full benchmark.

Set ``Q25_FULL_RESOURCES=module:function``. The function receives ``arms``,
``sweep_path`` and ``provenance`` and returns a mapping with loaded resources:
``models``, ``tokenizers``, and for transfer ``mapper``, ``source_rope``,
``target_rope``. This file delegates all cache execution to kvt.
"""
from __future__ import annotations

import importlib
import os
from typing import Any, Mapping, Sequence

from kvt.benchmarks.spec import BenchmarkRow
from kvt.evaluate_benchmark import _PrefixCache, _native_result, _transfer_split_result


def _resource_factory() -> Any:
    spec = os.environ.get("Q25_FULL_RESOURCES", "")
    module_name, sep, attr = spec.partition(":")
    if not sep:
        raise RuntimeError("set Q25_FULL_RESOURCES=module:function")
    return getattr(importlib.import_module(module_name), attr)


def _row(case: Mapping[str, Any]) -> BenchmarkRow:
    source = case.get("source", {})
    choices = source.get("choices") or [""]
    label = source.get("label", 0)
    if not isinstance(choices, list) or not all(isinstance(item, str) for item in choices):
        raise ValueError(f"{case['id']}: choices must be a list of strings")
    if not isinstance(label, int) or isinstance(label, bool) or not 0 <= label < len(choices):
        raise ValueError(f"{case['id']}: label must index choices")
    return BenchmarkRow(
        exact_id=str(case["id"]), prompt=str(case["prefix"]) + str(case["probe"]),
        choices=choices, label=label, context=str(case["prefix"]), tail=str(case["probe"]),
    )


def build_runners(*, arms: Sequence[Any], sweep_path: Any, provenance: Mapping[str, Any]):
    resources = _resource_factory()(arms=arms, sweep_path=sweep_path, provenance=provenance)
    models = resources["models"]
    tokenizers = resources["tokenizers"]

    def native(model_name: str):
        prefixes = _PrefixCache(None)

        def run(case: Mapping[str, Any]) -> Mapping[str, Any]:
            return _native_result(models[model_name], tokenizers[model_name], _row(case), prefixes, model_name)

        return run

    runners = {}
    for arm in arms:
        if arm.kind == "native":
            runners[arm.name] = native(arm.model)
            continue
        prefixes = _PrefixCache(None)

        def transfer(case: Mapping[str, Any], arm=arm, prefixes=prefixes) -> Mapping[str, Any]:
            return _transfer_split_result(
                models[arm.source_model], models[arm.model], tokenizers[arm.model],
                resources["mapper"], _row(case), prefixes, split=arm.transfer_split,
                bridge="mapped", srope=resources["source_rope"], trope=resources["target_rope"],
                sink=arm.native_sink, window=arm.native_window,
            )

        runners[arm.name] = transfer
    return runners
