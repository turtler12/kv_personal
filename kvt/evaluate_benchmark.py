"""evaluate_benchmark: QA accuracy for A->A / A->B / B->B across one or many decode models.

Cache-aware: the full per-prompt result (per-choice NLLs + prediction) is cached per
(arm, model(s), mapper digest, example, dtype). A rerun with the same inputs never
recomputes a prompt, and a fully-cached run loads no models at all. The mapper digest is
read from the store manifest without loading the mapper, so cache hits are checkable cheaply.

Arms (prefill -> decode): A->A native small (floor), A->B mapped transfer,
A->B(direct) optional raw copy, B->B native big (ceiling). Scoring = per-choice
continuation NLL, prediction = argmin.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Callable

import numpy as np

from . import arm as arm_mod
from . import cache as cache_mod
from . import store
from .benchmarks import get_specs, load_benchmark_rows
from .calibration import CalibrationSpec
from .decode import _torch, empty_cuda, model_device, score_continuation
from .evaluate import compute_task_retention
from .learn import learn
from .modeling import QwenRotaryAdapter
from .registry import load_model, resolve

# Fixed learn() knobs the cache/mapper lookup must agree with.
_K = 4
_LAMBDA = 0.01
_STRIDE = 4


def _encode(tokenizer: Any, text: str) -> list[int]:
    ids = tokenizer.encode(text, add_special_tokens=False)
    if len(ids) < 2:
        ids = tokenizer.encode("Question: " + text, add_special_tokens=False)
    return ids


def evaluate_benchmark(
    benchmarks: Sequence[str],
    prefill_name: str,
    decode_names: Sequence[str],
    *,
    examples: int | None = None,
    include_direct: bool = False,
    device: str = "cuda:0",
    dtype: str = "bfloat16",
) -> dict[str, Any]:
    torch = _torch()
    specs = get_specs(benchmarks)
    rows_by_bench = {s.name: load_benchmark_rows(s, examples=examples) for s in specs}
    source_pin = resolve(prefill_name)
    calib_key = CalibrationSpec(capture_stride=_STRIDE).key()

    # Lazily-loaded prefill (source) model, shared across decode models.
    _src: dict[str, Any] = {}

    def get_prefill() -> tuple[Any, Any]:
        if "model" not in _src:
            bundle = load_model(prefill_name, device=device, dtype=dtype)
            _src["model"] = bundle.model.eval()
            _src["tok"] = bundle.tokenizer
            _src["rope"] = QwenRotaryAdapter(_src["model"])
        return _src["model"], _src["rope"]

    report_rows: list[dict[str, Any]] = []
    for decode_name in decode_names:
        target_pin = resolve(decode_name)
        rec = store.find(
            prefill_name, decode_name, k=_K, lam=_LAMBDA, stride=_STRIDE, calib_key=calib_key
        )
        _dst: dict[str, Any] = {"digest": rec.digest if rec else None}

        def get_decode() -> tuple[Any, Any, Any]:
            if "model" not in _dst:
                bundle = load_model(decode_name, device=device, dtype=dtype)
                _dst["model"] = bundle.model.eval()
                _dst["tok"] = bundle.tokenizer
                _dst["rope"] = QwenRotaryAdapter(_dst["model"])
            return _dst["model"], _dst["tok"], _dst["rope"]

        def get_mapper() -> Any:
            if "artifact" not in _dst:
                lm = learn(prefill_name, decode_name, k=_K, ridge_lambda=_LAMBDA,
                           capture_stride=_STRIDE, device=device, dtype=dtype)
                _dst["artifact"] = lm.artifact
                _dst["digest"] = lm.artifact.digest()
            return _dst["artifact"]

        # No cached mapper -> A->B is uncached and needs the mapper; fit it now so the
        # A->B cache keys use the real digest.
        if _dst["digest"] is None:
            get_mapper()
        digest = _dst["digest"]

        for spec in specs:
            store_cache = cache_mod.benchmark_cache(prefill_name, decode_name, spec.name)
            correct: dict[str, list[float]] = {"A->A": [], "A->B": [], "B->B": []}
            if include_direct:
                correct["A->B(direct)"] = []

            for row in rows_by_bench[spec.name]:
                def compute_bb() -> dict[str, Any]:
                    model, tok, _ = get_decode()
                    dev = model_device(model)
                    prompt = torch.tensor([_encode(tok, row.prompt)], dtype=torch.long)
                    choices = [torch.tensor([tok.encode(c, add_special_tokens=False)],
                                            device=dev, dtype=torch.long) for c in row.choices]
                    res = arm_mod.run_native(model, prompt)
                    nlls = [score_continuation(model, res.logits, res.cache, c) for c in choices]
                    pred = int(np.argmin(np.asarray(nlls)))
                    empty_cuda()
                    return {"choice_nll": nlls, "predicted": pred, "label": row.label,
                            "correct": pred == row.label}

                def compute_ab(bridge: str) -> dict[str, Any]:
                    pmodel, srope = get_prefill()
                    dmodel, tok, trope = get_decode()
                    dev = model_device(dmodel)
                    prompt = torch.tensor([_encode(tok, row.prompt)], dtype=torch.long)
                    choices = [torch.tensor([tok.encode(c, add_special_tokens=False)],
                                            device=dev, dtype=torch.long) for c in row.choices]
                    res = arm_mod.run_bridged(pmodel, dmodel, get_mapper(), prompt,
                                              bridge=bridge, source_rope=srope, target_rope=trope)
                    nlls = [score_continuation(dmodel, res.logits, res.cache, c) for c in choices]
                    pred = int(np.argmin(np.asarray(nlls)))
                    empty_cuda()
                    return {"choice_nll": nlls, "predicted": pred, "label": row.label,
                            "correct": pred == row.label}

                def compute_aa() -> dict[str, Any]:
                    model, _ = get_prefill()
                    tok = _src["tok"]
                    dev = model_device(model)
                    try:
                        prompt = torch.tensor([_encode(tok, row.prompt)], dtype=torch.long)
                        choices = [torch.tensor([tok.encode(c, add_special_tokens=False)],
                                                device=dev, dtype=torch.long) for c in row.choices]
                        res = arm_mod.run_native(model, prompt)
                        nlls = [score_continuation(model, res.logits, res.cache, c) for c in choices]
                        pred = int(np.argmin(np.asarray(nlls)))
                        empty_cuda()
                        return {"choice_nll": nlls, "predicted": pred, "label": row.label,
                                "correct": pred == row.label}
                    except Exception as exc:  # noqa: BLE001 - A->A must never sink the eval
                        return {"error": str(exc), "correct": None}

                base = {"benchmark": spec.name, "exact_id": row.exact_id, "dtype": dtype}
                arms: list[tuple[str, dict[str, Any], Callable[[], dict[str, Any]]]] = [
                    ("B->B", {**base, "arm": "B->B", "decode_id": target_pin.model_id,
                              "decode_rev": target_pin.revision}, compute_bb),
                    ("A->A", {**base, "arm": "A->A", "prefill_id": source_pin.model_id,
                              "prefill_rev": source_pin.revision}, compute_aa),
                    ("A->B", {**base, "arm": "A->B", "prefill_id": source_pin.model_id,
                              "prefill_rev": source_pin.revision, "decode_id": target_pin.model_id,
                              "decode_rev": target_pin.revision, "mapper_digest": digest},
                     lambda: compute_ab("mapped")),
                ]
                if include_direct:
                    arms.append(("A->B(direct)", {**base, "arm": "A->B(direct)",
                                 "prefill_id": source_pin.model_id, "prefill_rev": source_pin.revision,
                                 "decode_id": target_pin.model_id, "decode_rev": target_pin.revision,
                                 "mapper_digest": digest}, lambda: compute_ab("direct")))

                for arm_name, components, compute in arms:
                    key = cache_mod.make_key(components)
                    value = store_cache.get(key)
                    if value is None:
                        value = compute()
                        store_cache.put(key, components, value)
                    c = value.get("correct")
                    correct[arm_name].append(float("nan") if c is None else float(c))
                # Persist after every prompt so the eval is resumable to the last prompt.
                store_cache.flush()

            store_cache.flush()
            acc = {arm: float(np.nanmean(v)) for arm, v in correct.items()}
            retention = compute_task_retention(
                spec.name, oracle_score=acc["B->B"], candidate_score=acc["A->B"],
                chance_floor=spec.chance_floor, min_oracle_margin=0.01,
            )
            row_out = {
                "decode": decode_name, "benchmark": spec.name,
                "A->A": acc["A->A"], "A->B": acc["A->B"], "B->B": acc["B->B"],
                "retention": retention.floor_normalized_retention,
                "n": len(rows_by_bench[spec.name]),
            }
            if include_direct:
                row_out["A->B(direct)"] = acc["A->B(direct)"]
            report_rows.append(row_out)

        _dst.pop("model", None)
        _dst.pop("artifact", None)
        empty_cuda()

    return {
        "command": "evaluate-benchmark", "prefill": prefill_name,
        "decode_names": list(decode_names), "benchmarks": [s.name for s in specs],
        "examples": examples, "include_direct": include_direct, "rows": report_rows,
    }
