"""evaluate_benchmark: QA accuracy for A->A / A->B / B->B across one or many decode models.

Cache-aware and reuse-aware:
  - Native results (A->A, B->B) are the SAME computation ("native model M") and are cached
    per MODEL, so in a fan-out A->{B,C,D} the A->A column is computed once and reused, and
    each B->B is cached per decode model.
  - Transfer results (A->B) are cached per (prefill, decode) pair + mapper digest.
Each prompt's full result (per-choice NLLs) is flushed immediately, so a rerun resumes
from the last completed prompt and a fully-cached run loads no models. The mapper digest
is read from the store manifest without loading the mapper.

Scoring = per-choice continuation NLL, prediction = argmin.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from . import arm as arm_mod
from . import cache as cache_mod
from . import store
from .benchmarks import get_specs, load_benchmark_rows
from .benchmarks.spec import BenchmarkRow
from .calibration import CalibrationSpec
from .decode import _torch, empty_cuda, model_device, score_continuation
from .evaluate import bootstrap_ci, compute_task_retention
from .learn import learn
from .mapper import load_mapper_artifact
from .modeling import QwenRotaryAdapter
from .registry import load_model, resolve

_K = 1
_LAMBDA = 0.01
_STRIDE = 4
_STANDARDIZE = False


def _encode(tokenizer: Any, text: str) -> list[int]:
    ids = tokenizer.encode(text, add_special_tokens=False)
    if len(ids) < 2:
        ids = tokenizer.encode("Question: " + text, add_special_tokens=False)
    return ids


def _row_tokens(tokenizer: Any, row: BenchmarkRow) -> tuple[list[int], int | None]:
    """Full-prompt token ids, plus the context boundary (in tokens) when the row is split.

    For a split row the ids are enc(context) + enc(tail), so the native and both transfer arms
    operate on an IDENTICAL token sequence and the boundary is exactly len(enc(context)). For a
    non-split row the ids are enc(prompt) and the boundary is None (bridge uses its last-token
    default).
    """

    if row.context is not None and row.tail is not None:
        ctx_ids = tokenizer.encode(row.context, add_special_tokens=False)
        tail_ids = tokenizer.encode(row.tail, add_special_tokens=False)
        if not ctx_ids or not tail_ids:
            raise ValueError(f"split row {row.exact_id} has empty context or tail after tokenization")
        return ctx_ids + tail_ids, len(ctx_ids)
    return _encode(tokenizer, row.prompt), None


def _native_result(model: Any, tokenizer: Any, row: BenchmarkRow) -> dict[str, Any]:
    """Native prefill+decode+score on one model (used for both A->A and B->B)."""

    torch = _torch()
    dev = model_device(model)
    ids, _ = _row_tokens(tokenizer, row)
    prompt = torch.tensor([ids], dtype=torch.long)
    choices = [
        torch.tensor([tokenizer.encode(c, add_special_tokens=False)], device=dev, dtype=torch.long)
        for c in row.choices
    ]
    res = arm_mod.run_native(model, prompt)
    nlls = [score_continuation(model, res.logits, res.cache, c) for c in choices]
    pred = int(np.argmin(np.asarray(nlls)))
    return {"choice_nll": nlls, "predicted": pred, "label": row.label, "correct": pred == row.label}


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

    _src: dict[str, Any] = {}

    def get_prefill() -> tuple[Any, Any, Any]:
        if "model" not in _src:
            bundle = load_model(prefill_name, device=device, dtype=dtype)
            _src["model"] = bundle.model.eval()
            _src["tok"] = bundle.tokenizer
            _src["rope"] = QwenRotaryAdapter(_src["model"])
        return _src["model"], _src["tok"], _src["rope"]

    report_rows: list[dict[str, Any]] = []
    for decode_name in decode_names:
        target_pin = resolve(decode_name)
        rec = store.find(prefill_name, decode_name, lam=_LAMBDA, stride=_STRIDE,
                         standardize=_STANDARDIZE, calib_key=calib_key)
        _dst: dict[str, Any] = {"digest": rec.digest if rec else None}

        def get_decode() -> tuple[Any, Any, Any]:
            if "model" not in _dst:
                bundle = load_model(decode_name, device=device, dtype=dtype)
                _dst["model"] = bundle.model.eval()
                _dst["tok"] = bundle.tokenizer
                _dst["rope"] = QwenRotaryAdapter(_dst["model"])
            return _dst["model"], _dst["tok"], _dst["rope"]

        def get_mapper() -> Any:
            # Use the already-selected cached mapper; only run learn() (candidate sweep)
            # if no mapper is cached for this pair yet. Evaluation never expands candidates.
            if "artifact" not in _dst:
                if rec is not None:
                    _dst["artifact"] = load_mapper_artifact(rec.path, device=device)
                    _dst["digest"] = rec.digest
                else:
                    lm = learn(prefill_name, decode_name, ridge_lambda=_LAMBDA,
                               capture_stride=_STRIDE, device=device, dtype=dtype)
                    _dst["artifact"] = lm.artifact
                    _dst["digest"] = lm.artifact.digest()
            return _dst["artifact"]

        if _dst["digest"] is None:  # no cached mapper -> fit so A->B keys use the real digest
            get_mapper()
        digest = _dst["digest"]

        for spec in specs:
            rows = rows_by_bench[spec.name]
            aa_store = cache_mod.native_cache(prefill_name, spec.name)
            bb_store = cache_mod.native_cache(decode_name, spec.name)
            ab_store = cache_mod.transfer_cache(prefill_name, decode_name, spec.name)
            has_ctx = any(r.context is not None for r in rows)
            correct: dict[str, list[float]] = {"A->A": [], "A->B": [], "B->B": []}
            if has_ctx:  # context-only prefill arm (A sees context, B runs the tail)
                correct["A->B(ctx)"] = []
            if include_direct:
                correct["A->B(direct)"] = []

            for row in rows:
                base = {"benchmark": spec.name, "exact_id": row.exact_id, "dtype": dtype}

                # B->B == native(decode)
                bb_comp = {**base, "arm": "native", "model_id": target_pin.model_id,
                           "model_rev": target_pin.revision}
                bb_key = cache_mod.make_key(bb_comp)
                bb = bb_store.get(bb_key)
                if bb is None:
                    model, tok, _ = get_decode()
                    bb = _native_result(model, tok, row)
                    bb_store.put(bb_key, bb_comp, bb)
                correct["B->B"].append(float(bb["correct"]))

                # A->A == native(prefill)
                aa_comp = {**base, "arm": "native", "model_id": source_pin.model_id,
                           "model_rev": source_pin.revision}
                aa_key = cache_mod.make_key(aa_comp)
                aa = aa_store.get(aa_key)
                if aa is None:
                    try:
                        model, tok, _ = get_prefill()
                        aa = _native_result(model, tok, row)
                    except Exception as exc:  # noqa: BLE001 - A->A must not sink the eval
                        aa = {"error": str(exc), "correct": None}
                    aa_store.put(aa_key, aa_comp, aa)
                correct["A->A"].append(float("nan") if aa.get("correct") is None else float(aa["correct"]))

                # A->B transfer arms. `split` sets where prefill (A) hands off to decode (B):
                #   "ctx"  -> A prefills the context only; B runs the tail (question) + scores.
                #   "full" -> A prefills the whole prompt; B only decodes the answer (historical
                #             last-token boundary). Non-split benchmarks have only the "full" arm.
                arm_plan: list[tuple[str, str, str]] = (
                    [("A->B(ctx)", "mapped", "ctx")] if row.context is not None else []
                )
                arm_plan.append(("A->B", "mapped", "full"))
                if include_direct:
                    arm_plan.append(("A->B(direct)", "direct", "full"))

                prompt = None  # tokenized once, only if an arm is uncached (cached runs load no models)
                choices: list[Any] = []
                ctx_prefix_len: int | None = None
                for arm_label, bridge, split in arm_plan:
                    comp = {**base, "arm": arm_label, "prefill_id": source_pin.model_id,
                            "prefill_rev": source_pin.revision, "decode_id": target_pin.model_id,
                            "decode_rev": target_pin.revision, "mapper_digest": digest}
                    key = cache_mod.make_key(comp)
                    val = ab_store.get(key)
                    if val is None:
                        pmodel, _, srope = get_prefill()
                        dmodel, dtok, trope = get_decode()
                        if prompt is None:
                            ids, ctx_prefix_len = _row_tokens(dtok, row)
                            dev = model_device(dmodel)
                            prompt = torch.tensor([ids], dtype=torch.long)
                            choices = [torch.tensor([dtok.encode(c, add_special_tokens=False)],
                                                    device=dev, dtype=torch.long) for c in row.choices]
                        prefix_len = ctx_prefix_len if split == "ctx" else None
                        res = arm_mod.run_bridged(pmodel, dmodel, get_mapper(), prompt,
                                                  bridge=bridge, source_rope=srope, target_rope=trope,
                                                  prefix_len=prefix_len)
                        nlls = [score_continuation(dmodel, res.logits, res.cache, c) for c in choices]
                        pred = int(np.argmin(np.asarray(nlls)))
                        val = {"choice_nll": nlls, "predicted": pred, "label": row.label,
                               "correct": pred == row.label}
                        ab_store.put(key, comp, val)
                    correct[arm_label].append(float(val["correct"]))

                # Per-prompt durability -> resumable.
                aa_store.flush()
                bb_store.flush()
                ab_store.flush()
                empty_cuda()

            acc = {arm: float(np.nanmean(v)) for arm, v in correct.items()}

            def _ci(vals: list[float]) -> list[float] | None:
                finite = [x for x in vals if x == x]  # drop NaN (e.g. A->A errors)
                if not finite:
                    return None
                c = bootstrap_ci(finite, n_resamples=2000)
                return [round(c.lower, 4), round(c.upper, 4)]

            # Chance = mean of 1/n_options over the actual rows (exact for variable-option
            # benchmarks like ARC), not a hardcoded floor.
            chance = float(np.mean([1.0 / len(row.choices) for row in rows]))
            retention = compute_task_retention(
                spec.name, oracle_score=acc["B->B"], candidate_score=acc["A->B"],
                chance_floor=chance, min_oracle_margin=0.01,
            )
            row_out = {
                "decode": decode_name, "benchmark": spec.name, "A->A": acc["A->A"],
                "A->B": acc["A->B"], "B->B": acc["B->B"],
                "A->A_ci": _ci(correct["A->A"]), "A->B_ci": _ci(correct["A->B"]),
                "B->B_ci": _ci(correct["B->B"]),
                "retention": retention.floor_normalized_retention, "n": len(rows),
            }
            if has_ctx:
                row_out["A->B(ctx)"] = acc["A->B(ctx)"]
                row_out["A->B(ctx)_ci"] = _ci(correct["A->B(ctx)"])
                row_out["retention_ctx"] = compute_task_retention(
                    spec.name, oracle_score=acc["B->B"], candidate_score=acc["A->B(ctx)"],
                    chance_floor=chance, min_oracle_margin=0.01,
                ).floor_normalized_retention
            if include_direct:
                row_out["A->B(direct)"] = acc["A->B(direct)"]
                row_out["A->B(direct)_ci"] = _ci(correct["A->B(direct)"])
            report_rows.append(row_out)

        _dst.pop("model", None)
        _dst.pop("artifact", None)
        empty_cuda()

    return {
        "command": "evaluate-benchmark", "prefill": prefill_name,
        "decode_names": list(decode_names), "benchmarks": [s.name for s in specs],
        "examples": examples, "include_direct": include_direct, "rows": report_rows,
    }
