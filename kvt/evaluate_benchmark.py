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

import re
from collections.abc import Sequence
from typing import Any

import numpy as np

from . import arm as arm_mod
from . import cache as cache_mod
from . import store
from .benchmarks import get_specs, load_benchmark_rows
from .benchmarks.spec import BenchmarkRow, with_chat_options, with_letter_options
from .calibration import CALIBRATIONS, DEFAULT_CALIBRATION
from .cache_adapter import create_dynamic_cache, to_legacy_cache
from .decode import _torch, decode_boundary, empty_cuda, model_device, score_continuation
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


# Cache-key tag for split rows: their context prefill is computed once per document and the
# tail decoded on top (all arms), which is numerically ~equal to -- but not bit-identical
# with -- a single full-prompt pass, so these results get their own cache entries.
_AMORTIZED = "amortized-ctx-v1"


class _PrefixCache:
    """Context-prefix KV caches for the CURRENT document only, keyed by role.

    Roles: "A" (prefill model's native context cache, shared by A->A and both transfer arms),
    "B" (decode model's native context cache, for B->B) and "bridged:<bridge>" (A's context
    cache mapped into B, shared by every A->B(ctx) question). Rows arrive grouped by document
    (`group_key` selection), so holding one document at a time gives full reuse at bounded
    memory; a new context evicts the old one.
    """

    def __init__(self) -> None:
        self.context: str | None = None
        self.caches: dict[str, Any] = {}

    def get(self, context: str, role: str, compute: Any) -> Any:
        if context != self.context:
            self.context, self.caches = context, {}
        if role not in self.caches:
            self.caches[role] = compute()
        return self.caches[role]

    def clear(self) -> None:
        self.context, self.caches = None, {}


def _split_tokens(tokenizer: Any, row: BenchmarkRow) -> tuple[list[int], list[int]]:
    ctx_ids = tokenizer.encode(row.context, add_special_tokens=False)
    tail_ids = tokenizer.encode(row.tail, add_special_tokens=False)
    if not ctx_ids or not tail_ids:
        raise ValueError(f"split row {row.exact_id} has empty context or tail after tokenization")
    return ctx_ids, tail_ids


def _user_turn_end(tokenizer: Any, ids: list[int]) -> int | None:
    """Index of the chat end-of-user-turn token (<|im_end|>) in `ids`, else None. In chat format
    the assistant turn (header + prefill + answer) belongs to model B: A->B hands off there."""

    convert = getattr(tokenizer, "convert_tokens_to_ids", None)
    eot = convert("<|im_end|>") if convert is not None else None
    return ids.index(eot) if isinstance(eot, int) and eot in ids else None


def _prefill(model: Any, ids: list[int]) -> tuple:
    torch = _torch()
    return arm_mod.run_native(model, torch.tensor([ids], dtype=torch.long)).cache


def _decode_tail(model: Any, tail_ids: list[int], prefix_cache: tuple) -> tuple[Any, tuple]:
    """Run `tail_ids` on `model` over a (reused) prefix cache -> (next-token logits, full cache).
    The prefix cache is not mutated, so it can serve the next question of the document."""

    torch = _torch()
    tail = torch.tensor([tail_ids], device=model_device(model), dtype=torch.long)
    out = decode_boundary(model, tail, prefix_cache)
    cache = tuple((k.detach(), v.detach()) for k, v in to_legacy_cache(out.past_key_values))
    return out.logits[:, -1, :].detach(), cache


def shard_rows(rows: Sequence[BenchmarkRow], index: int, count: int) -> list[BenchmarkRow]:
    """Rows of shard `index` of `count` for multi-GPU evaluation, in their original order.

    A document's questions stay together (one shared context prefill per document, exactly as
    on one GPU); short rows are their own group. Groups go largest-first to the least-loaded
    shard (by question count), deterministically, so every worker computes the same partition.
    """

    keys = [row.context if row.context is not None else f"\0{i}" for i, row in enumerate(rows)]
    sizes: dict[str, int] = {}
    for key in keys:
        sizes[key] = sizes.get(key, 0) + 1
    load, owner = [0] * count, {}
    for key in sorted(sizes, key=lambda g: -sizes[g]):  # stable: ties keep first-seen order
        target = min(range(count), key=lambda s: (load[s], s))
        load[target] += sizes[key]
        owner[key] = target
    return [row for row, key in zip(rows, keys) if owner[key] == index]


def ensure_mappers(prefill_name: str, decode_names: Sequence[str], *, calibration: str = DEFAULT_CALIBRATION,
                   k: int | None = None, device: str = "cuda:0", dtype: str = "bfloat16") -> None:
    """Fit (canonical sweep + selection) any missing mapper up front, so parallel shard workers
    only ever read the mapper store and never race on `learn`."""

    calib = CALIBRATIONS[calibration]
    for decode_name in decode_names:
        if store.find(prefill_name, decode_name, lam=_LAMBDA, stride=calib.capture_stride,
                      standardize=_STANDARDIZE, calib_key=calib.key(), k=k) is None:
            learn(prefill_name, decode_name, ridge_lambda=_LAMBDA, calibration=calib,
                  device=device, dtype=dtype, k=k)


def parse_choice(text: str, letters: str, options: Sequence[str] = (), *, final: bool = True) -> str | None:
    """Which option letter does a generated reply pick? Most explicit evidence first.

    Explicit forms ("answer is B", "**B**", a leading "B." / "(B)") are safe to stop generation on;
    with final=True also: a reply that is just the letter, a delimited letter anywhere ("B)" /
    "B."), or exactly one option's text appearing verbatim.
    """

    L = f"[{letters}]"
    explicit = [rf"answer is\W{{0,4}}\(?\**({L})\b", rf"\*\*\(?({L})[\).:*\s]", rf"^\W*\(?({L})[\).:]"]
    tail = [rf"^\W*({L})\W*$", rf"(?<![A-Za-z])\(?({L})[\).]"]
    for pattern in explicit + (tail if final else []):
        m = re.search(pattern, text)
        if m:
            return m.group(1)
    if final and options:
        low = text.lower()
        hits = [letters[i] for i, o in enumerate(options) if o and o.lower() in low]
        if len(hits) == 1:
            return hits[0]
    return None


def _generate_and_parse(model: Any, tokenizer: Any, row: BenchmarkRow, logits: Any, cache: tuple,
                        *, max_new_tokens: int = 48) -> dict[str, Any]:
    """Greedy-generate the reply from (logits, cache) and parse the chosen option. Stops at the end
    of turn or as soon as an explicit answer appears. Parse failure counts as incorrect."""

    torch = _torch()
    letters = "".join(row.choices)
    options = [t for _, t in re.findall(r"\n([A-J])\. (.*)", row.prompt)][-len(letters):]
    stop = {tokenizer.eos_token_id}
    convert = getattr(tokenizer, "convert_tokens_to_ids", None)
    if convert is not None:
        stop.add(convert("<|im_end|>"))
    dynamic = create_dynamic_cache(to_legacy_cache(cache))
    position = int(to_legacy_cache(cache)[0][0].shape[2])
    next_logits, out = logits, []
    for step in range(max_new_tokens):
        token = int(next_logits.argmax(-1))
        if token in stop:
            break
        out.append(token)
        if parse_choice(tokenizer.decode(out, skip_special_tokens=True), letters, final=False):
            break
        ids = torch.tensor([[token]], device=next_logits.device)
        pos = torch.tensor([position + step], device=next_logits.device)
        with torch.inference_mode():
            o = model(input_ids=ids, past_key_values=dynamic, cache_position=pos,
                      position_ids=pos.unsqueeze(0), use_cache=True)
        dynamic, next_logits = o.past_key_values, o.logits[:, -1, :]
    text = tokenizer.decode(out, skip_special_tokens=True)
    letter = parse_choice(text, letters, options)
    pred = letters.index(letter) if letter else None
    return {"generated": text, "predicted": pred, "label": row.label, "correct": pred == row.label,
            "parse_failed": letter is None, "gen_tokens": len(out)}


def _score(model: Any, tokenizer: Any, row: BenchmarkRow, logits: Any, cache: tuple) -> dict[str, Any]:
    if row.generative:  # chat format: generate the reply, parse the chosen option
        return _generate_and_parse(model, tokenizer, row, logits, cache)
    torch = _torch()
    dev = model_device(model)
    choices = [
        torch.tensor([tokenizer.encode(c, add_special_tokens=False)], device=dev, dtype=torch.long)
        for c in row.choices
    ]
    nlls = [score_continuation(model, logits, cache, c) for c in choices]
    pred = int(np.argmin(np.asarray(nlls)))
    out = {"choice_nll": nlls, "predicted": pred, "label": row.label, "correct": pred == row.label}
    if all(c.shape[1] == 1 for c in choices):  # single-token options: how much of the model's
        # next-token probability actually lands on them (reliability of letter scoring; want ~1)
        probs = logits.float().softmax(-1)[0]
        out["option_mass"] = float(sum(probs[int(c[0, 0])] for c in choices))
    return out


def _native_result(
    model: Any, tokenizer: Any, row: BenchmarkRow, prefixes: _PrefixCache, role: str
) -> dict[str, Any]:
    """Native prefill+decode+score on one model (A->A or B->B).

    Split rows reuse the document's context cache (`role` "A"/"B") and decode only the tail.
    """

    torch = _torch()
    if row.context is None:
        res = arm_mod.run_native(model, torch.tensor([_encode(tokenizer, row.prompt)], dtype=torch.long))
        return _score(model, tokenizer, row, res.logits, res.cache)
    ctx_ids, tail_ids = _split_tokens(tokenizer, row)
    ctx_cache = prefixes.get(row.context, role, lambda: _prefill(model, ctx_ids))
    logits, cache = _decode_tail(model, tail_ids, ctx_cache)
    return _score(model, tokenizer, row, logits, cache)


def _transfer_split_result(
    pmodel: Any, dmodel: Any, dtok: Any, artifact: Any, row: BenchmarkRow, prefixes: _PrefixCache,
    *, split: str, bridge: str, srope: Any, trope: Any, sink: int = 0, window: int = 0,
    key_renorm: bool = False,
) -> dict[str, Any]:
    """A->B on a split row with the context prefill amortized across the document's questions.

    "ctx":  A's context cache is bridged into B ONCE per document; B decodes each question's
            tail on that shared bridged cache.
    "full": A's context cache is reused; A extends it with tail[:-1], the whole prefix is
            bridged (per question, since it includes the question), and B decodes the final token.
            Chat format: A extends with the user part of the tail only (up to <|im_end|>); B
            decodes the whole assistant turn (header + prefill) -- A only ever sees user text.
            Identical split to the non-amortized `run_bridged` default (all-but-last on A).

    Optional native anchoring for "ctx" (both cheap, both exact for the tokens they cover):
      sink=S:   B computes the first S context tokens itself and they replace the mapped KV at
                positions [0, S) -- by causality B's KV there depends only on those S tokens.
                Targets attention sinks, which every query attends to heavily in every layer.
      window=W: hand off W tokens earlier -- A prefills context[:-W], and B natively processes
                the last W context tokens + the question on top of the mapped prefix.
    """

    ctx_ids, tail_ids = _split_tokens(dtok, row)
    a_ctx = prefixes.get(row.context, "A", lambda: _prefill(pmodel, ctx_ids))

    def _bridge(source: tuple) -> tuple:
        return arm_mod.bridge_cache(pmodel, dmodel, artifact, source, bridge=bridge,
                                    source_rope=srope, target_rope=trope, key_renorm=key_renorm)

    if split == "ctx":
        w = min(window, len(ctx_ids) - max(sink, 1)) if window else 0
        pre_ids, b_ids = (ctx_ids[:-w], ctx_ids[-w:] + tail_ids) if w else (ctx_ids, tail_ids)
        a_pre = a_ctx if not w else prefixes.get(row.context, f"A:-{w}", lambda: _prefill(pmodel, pre_ids))

        def _anchored() -> tuple:
            bridged = _bridge(a_pre)
            if not sink:
                return bridged
            native = prefixes.get(row.context, f"Bsink:{sink}", lambda: _prefill(dmodel, ctx_ids[:sink]))
            torch = _torch()
            return tuple((torch.cat([nk.to(bk.device), bk[:, :, sink:]], dim=2),
                          torch.cat([nv.to(bv.device), bv[:, :, sink:]], dim=2))
                         for (nk, nv), (bk, bv) in zip(native, bridged))

        bridged = prefixes.get(row.context, f"bridged:{bridge}:s{sink}:w{w}:kn{int(key_renorm)}", _anchored)
        logits, cache = _decode_tail(dmodel, b_ids, bridged)
    else:
        cut = _user_turn_end(dtok, tail_ids)  # chat: A gets the whole user turn, B the assistant turn
        cut = len(tail_ids) - 1 if cut is None else cut
        a_prefix = a_ctx if cut == 0 else _decode_tail(pmodel, tail_ids[:cut], a_ctx)[1]
        logits, cache = _decode_tail(dmodel, tail_ids[cut:], _bridge(a_prefix))
    return _score(dmodel, dtok, row, logits, cache)


def evaluate_benchmark(
    benchmarks: Sequence[str],
    prefill_name: str,
    decode_names: Sequence[str],
    *,
    examples: int | None = None,
    include_direct: bool = False,
    transfer_splits: Sequence[str] = ("ctx", "full"),
    option_format: str = "text",
    native_sink: int = 0,
    native_window: int = 0,
    calibration: str = DEFAULT_CALIBRATION,
    key_renorm: bool = False,
    k: int | None = None,
    device: str = "cuda:0",
    dtype: str = "bfloat16",
    shard: tuple[int, int] | None = None,
) -> dict[str, Any]:
    """`shard=(i, n)` (multi-GPU worker): compute + cache only this shard's rows (`shard_rows`)
    and return no report rows; the parent merges the shards and re-runs fully cached.

    `transfer_splits` picks the A->B hand-off for split (context+tail) benchmarks: "ctx"
    (A prefills context, B runs the question) and/or "full" (A prefills everything, B decodes
    the answer). Non-split benchmarks always run their single (full) A->B arm."""

    unknown = set(transfer_splits) - {"ctx", "full"}
    if unknown or not transfer_splits:
        raise ValueError(f"transfer_splits must be a non-empty subset of ctx/full, got {transfer_splits}")
    torch = _torch()
    if option_format not in ("text", "letters", "chat"):
        raise ValueError(f"option_format must be 'text', 'letters' or 'chat', got {option_format!r}")
    specs = get_specs(benchmarks)
    # Native-anchored ctx variants get their own arm label (and so their own cache entries).
    # Transfer arms from a non-default calibration get an "@name" suffix: own labels, own results.
    at = "" if calibration == DEFAULT_CALIBRATION else f"@{calibration}"
    if k is not None:  # a specific cached k instead of the NRMSE-selected one: own arm labels
        at += f"@k{k}"
    anchors = ([f"sink{native_sink}"] * bool(native_sink) + [f"win{native_window}"] * bool(native_window)
               + ["kn"] * bool(key_renorm))
    ctx_arm = (f"A->B(ctx+{'+'.join(anchors)})" if anchors else "A->B(ctx)") + at
    full_arm = ("A->B(full+kn)" if key_renorm else "A->B") + at
    if option_format == "letters":  # same rows, options listed A-D, cached as <name>_abcd
        specs = [with_letter_options(s) for s in specs]
    elif option_format == "chat":  # same rows, Qwen3 chat template, cached as <name>_chat
        specs = [with_chat_options(s) for s in specs]
    rows_by_bench = {s.name: load_benchmark_rows(s, examples=examples) for s in specs}
    if shard is not None:
        rows_by_bench = {name: shard_rows(rows, *shard) for name, rows in rows_by_bench.items()}
    source_pin = resolve(prefill_name)
    calib = CALIBRATIONS[calibration]
    calib_key = calib.key()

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
        rec = store.find(prefill_name, decode_name, lam=_LAMBDA, stride=calib.capture_stride,
                         standardize=_STANDARDIZE, calib_key=calib_key, k=k)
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
                    lm = learn(prefill_name, decode_name, ridge_lambda=_LAMBDA, calibration=calib,
                               device=device, dtype=dtype, k=k)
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
            correct: dict[str, list[float]] = {"A->A": [], "B->B": []}
            prefixes = _PrefixCache()  # one document's context caches, reused across its questions

            for row in rows:
                base = {"benchmark": spec.name, "exact_id": row.exact_id, "dtype": dtype}
                if row.context is not None:
                    base["prefill"] = _AMORTIZED

                # B->B == native(decode)
                bb_comp = {**base, "arm": "native", "model_id": target_pin.model_id,
                           "model_rev": target_pin.revision}
                bb_key = cache_mod.make_key(bb_comp)
                bb = bb_store.get(bb_key)
                if bb is None:
                    model, tok, _ = get_decode()
                    bb = _native_result(model, tok, row, prefixes, "B")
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
                        aa = _native_result(model, tok, row, prefixes, "A")
                    except Exception as exc:  # noqa: BLE001 - A->A must not sink the eval
                        aa = {"error": str(exc), "correct": None}
                    aa_store.put(aa_key, aa_comp, aa)
                correct["A->A"].append(float("nan") if aa.get("correct") is None else float(aa["correct"]))

                # A->B transfer arms. `split` sets where prefill (A) hands off to decode (B):
                #   "ctx"  -> A prefills the context only; B runs the tail (question) + scores.
                #   "full" -> A prefills the whole prompt (chat: the whole user turn; B gets the
                #             assistant turn); B only decodes the answer (historical
                #             last-token boundary). Non-split benchmarks have only the "full" arm.
                arm_plan: list[tuple[str, str, str]] = []
                if row.context is not None and "ctx" in transfer_splits:
                    arm_plan.append((ctx_arm, "mapped", "ctx"))
                if row.context is None or "full" in transfer_splits:
                    arm_plan.append((full_arm, "mapped", "full"))
                if include_direct:
                    arm_plan.append(("A->B(direct)", "direct", "full"))

                for arm_label, bridge, split in arm_plan:
                    comp = {**base, "arm": arm_label, "prefill_id": source_pin.model_id,
                            "prefill_rev": source_pin.revision, "decode_id": target_pin.model_id,
                            "decode_rev": target_pin.revision, "mapper_digest": digest}
                    key = cache_mod.make_key(comp)
                    val = ab_store.get(key)
                    if val is None:
                        pmodel, _, srope = get_prefill()
                        dmodel, dtok, trope = get_decode()
                        if row.context is not None:
                            val = _transfer_split_result(
                                pmodel, dmodel, dtok, get_mapper(), row, prefixes,
                                split=split, bridge=bridge, srope=srope, trope=trope,
                                sink=native_sink if split == "ctx" else 0,
                                window=native_window if split == "ctx" else 0,
                                key_renorm=key_renorm,
                            )
                        else:
                            ids = _encode(dtok, row.prompt)
                            prompt = torch.tensor([ids], dtype=torch.long)
                            res = arm_mod.run_bridged(pmodel, dmodel, get_mapper(), prompt,
                                                      bridge=bridge, source_rope=srope, target_rope=trope,
                                                      prefix_len=_user_turn_end(dtok, ids), key_renorm=key_renorm)
                            val = _score(dmodel, dtok, row, res.logits, res.cache)
                        ab_store.put(key, comp, val)
                    correct.setdefault(arm_label, []).append(float(val["correct"]))

                # Per-prompt durability -> resumable.
                aa_store.flush()
                bb_store.flush()
                ab_store.flush()
                empty_cuda()
            prefixes.clear()
            if shard is not None:  # partial rows: the parent reports from the merged cache
                continue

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
            row_out: dict[str, Any] = {
                "decode": decode_name, "benchmark": spec.name, "n": len(rows), "chance": chance,
            }
            for arm in ("A->A", "A->B(ctx)", ctx_arm, "A->B", full_arm, "A->B(direct)", "B->B"):
                if arm in acc:
                    row_out[arm] = acc[arm]
                    row_out[f"{arm}_ci"] = _ci(correct[arm])
            for arm, field in ((full_arm, "retention"), (ctx_arm, "retention_ctx")):
                if arm in acc:
                    row_out[field] = compute_task_retention(
                        spec.name, oracle_score=acc["B->B"], candidate_score=acc[arm],
                        chance_floor=chance, min_oracle_margin=0.01,
                    ).floor_normalized_retention
            report_rows.append(row_out)

        # Drop EVERYTHING for this decode model -- the rotary adapter also references the model
        # (a cycle), so leaving it pinned the previous decode model through the next load (OOM
        # in fan-out runs, e.g. 0.6B -> {4B, 8B}).
        _dst.clear()
        empty_cuda()

    return {
        "command": "evaluate-benchmark", "prefill": prefill_name,
        "decode_names": list(decode_names), "benchmarks": [s.name for s in specs],
        "examples": examples, "include_direct": include_direct,
        "transfer_splits": list(transfer_splits), "option_format": option_format,
        "rows": report_rows,
    }
