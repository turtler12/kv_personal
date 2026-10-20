"""The CANONICAL k selection (CLAUDE rule 3; ``~/kvt_ref/kvt/select_k.py``, original ``pipeline.py:657-818``).

Every candidate is already fitted. For each held-out select doc of length L (never an eval benchmark):

* the source prefills the doc; its RoPE-free slots of positions [0, L-2) are mapped by each candidate (in the cache
  dtype) into a receiver cache (``from_slots``, the receiver's RoPE re-applied); the mapping wall time is measured;
* the receiver decodes token L-2 at position L-2 on that cache: NLL of token L-1;
* secondary: cosine between the receiver's last-position o_proj inputs on the mapped cache and on its own native
  forward over tokens [0, L-1), mean over layers.

A non-finite NLL makes the candidate invalid (it is not scored on later docs). Decision: min over valid candidates of
(mean NLL, -mean cosine, mean mapping ms, k). Resumable per (k, doc): every result (floats as ``float.hex``,
the measured time included) is checkpointed, and a re-run with the same candidate digests and docs reuses them, so the
decision equals the uninterrupted one.
"""

from __future__ import annotations

import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import torch
from torch.nn import functional as F

from kvt.maps.artifact import SlotMap
from kvt.methods.base import Record, Stage1Context
from kvt.models.base import Slots
from kvt.models.placement import sync_all
from kvt.stats.capture import doc_slots
from kvt.store.checkpoint import hexf, unhexf

SELECTION_RULE = "lowest prefix NLL, then highest attention cosine, then mapping time, then smaller k"
CKPT_NAME = "select_k"


@dataclass(frozen=True)
class CandidateScore:
    """Mean held-out metrics of one candidate (None when invalid)."""

    k: int
    digest: str
    valid: bool
    invalid_reason: str | None
    mean_nll: float | None
    mean_cosine: float | None
    mean_ms: float | None


def decide(scores: Sequence[CandidateScore]) -> int:
    """The canonical rule: lowest mean NLL, then highest mean cosine, then lowest mean mapping ms, then smaller k."""
    valid = [s for s in scores if s.valid]
    if not valid:
        raise RuntimeError("no valid k candidate")
    return min(valid, key=lambda s: (s.mean_nll, -s.mean_cosine, s.mean_ms, s.k)).k  # type: ignore[operator]


def _prefix(slots: Slots, length: int) -> Slots:
    return {s: [None if t is None else t[:, :length] for t in per] for s, per in slots.items()}


def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs)


def select(candidates: Mapping[int, SlotMap], ctx: Stage1Context) -> tuple[int, Record]:
    """(chosen k, record with every candidate's k, digest, mean NLL, cosine, time, validity and the decision)."""
    if not candidates:
        raise ValueError("select_k needs at least one candidate")
    docs = ctx.docs().select
    if not docs:
        raise ValueError("select_k needs held-out select docs (DocSetConfig.n_select >= 1)")
    for d in docs:
        if len(d.ids) < 3:
            raise ValueError(f"select doc {d.id!r} has {len(d.ids)} tokens; the boundary rule needs >= 3")
    ks = sorted(candidates)
    digests = {k: candidates[k].digest() for k in ks}
    docs_sha = ctx.docs().sha
    results: dict[str, dict[str, object]] = {str(k): {"digest": digests[k], "docs": {}} for k in ks}
    got = ctx.ckpt.load(CKPT_NAME)
    if got is not None and got[1].get("rule") == SELECTION_RULE and got[1].get("docs_sha") == docs_sha:
        prior = got[1]["candidates"]
        assert isinstance(prior, Mapping)
        reused = 0
        for k, entry in prior.items():
            if k in results and entry.get("digest") == digests[int(k)]:
                results[k]["docs"] = dict(entry["docs"])
                reused += len(entry["docs"])
        if reused:
            ctx.log(f"select_k: resuming {reused} finished (k, doc) results")

    nlls: dict[int, list[float]] = {k: [] for k in ks}
    cosines: dict[int, list[float]] = {k: [] for k in ks}
    ms: dict[int, list[float]] = {k: [] for k in ks}
    reasons: dict[int, str | None] = {k: None for k in ks}
    models = None
    on_dev: dict[int, SlotMap] = {}

    def record(k: int, i: int, entry: dict[str, object]) -> None:
        results[str(k)]["docs"][str(i)] = entry  # type: ignore[index]
        ctx.ckpt.save(CKPT_NAME, {}, {"rule": SELECTION_RULE, "docs_sha": docs_sha, "candidates": results})

    for i, doc in enumerate(docs):
        todo = []
        for k in ks:  # restore finished (k, doc) results in doc order
            if reasons[k] is not None:
                continue
            done = results[str(k)]["docs"].get(str(i))  # type: ignore[union-attr]
            if done is None:
                todo.append(k)
                continue
            ms[k].append(unhexf(done["ms"]))
            if done["invalid"] is not None:
                reasons[k] = done["invalid"]
                continue
            nlls[k].append(unhexf(done["nll"]))
            cosines[k].append(unhexf(done["cos"]))
        if not todo:
            continue
        if models is None:
            models = ctx.models()
        src, tgt = models
        L = len(doc.ids)
        ids = torch.tensor([list(doc.ids)], dtype=torch.long, device=tgt.input_device)
        layers = list(range(tgt.cache.n_layers))
        with torch.no_grad():
            native = tgt.o_proj_inputs(ids[:, :-1], tgt.new_cache(1), layers)
            prefix = _prefix(doc_slots(src, ids, stride=1), L - 2)
            first = next(t for per in prefix.values() for t in per if t is not None)
            dtype, dev = first.dtype, first.device
            positions = torch.arange(L - 2, device=tgt.input_device)
            step_pos = torch.tensor([[L - 2]], device=tgt.input_device)
            for k in todo:
                if k not in on_dev:
                    on_dev[k] = candidates[k].to(dev)
                sync_all()
                t0 = time.perf_counter()
                cache = tgt.from_slots(on_dev[k].apply(prefix, dtype=dtype), positions=positions, dtype=dtype,
                                       frozen=False)
                sync_all()
                ms[k].append((time.perf_counter() - t0) * 1000)
                logits = tgt.forward(ids[:, L - 2:L - 1], cache, position_ids=step_pos).logits[:, -1, :]
                nll = float(F.cross_entropy(logits.float(), ids[:, L - 1]).item())
                if not math.isfinite(nll):
                    reasons[k] = f"sample {i}: next-token NLL must be finite"
                    record(k, i, {"ms": hexf(ms[k][-1]), "nll": None, "cos": None, "invalid": reasons[k]})
                    continue
                del cache
                cache = tgt.from_slots(on_dev[k].apply(prefix, dtype=dtype), positions=positions, dtype=dtype,
                                       frozen=False)
                mapped = tgt.o_proj_inputs(ids[:, L - 2:L - 1], cache, layers)
                per_layer = [float(F.cosine_similarity(a.float(), b.float().to(a.device), dim=-1).mean())
                             for a, b in zip(mapped, native, strict=True)]
                nlls[k].append(nll)
                cosines[k].append(sum(per_layer) / len(per_layer))
                record(k, i, {"ms": hexf(ms[k][-1]), "nll": hexf(nll), "cos": hexf(cosines[k][-1]),
                              "invalid": None})
                del cache, mapped
        del native, prefix
        if torch.cuda.is_available():
            sync_all()
            torch.cuda.empty_cache()

    scores = [CandidateScore(k=k, digest=digests[k], valid=reasons[k] is None, invalid_reason=reasons[k],
                             mean_nll=_mean(nlls[k]) if reasons[k] is None else None,
                             mean_cosine=_mean(cosines[k]) if reasons[k] is None else None,
                             mean_ms=_mean(ms[k]) if ms[k] else None) for k in ks]
    for s in scores:
        ctx.log(f"select_k k={s.k}: NLL={s.mean_nll} cos={s.mean_cosine} ms={s.mean_ms} valid={s.valid}")
    chosen = decide(scores)
    ctx.log(f"select_k: SELECTED k={chosen} ({SELECTION_RULE})")
    rec: Record = {
        "rule": SELECTION_RULE, "selection_docs": len(docs), "docs_sha": docs_sha,
        "candidates": [{"k": s.k, "digest": s.digest, "valid": s.valid, "invalid_reason": s.invalid_reason,
                        "mean_selection_nll": s.mean_nll, "mean_attention_output_cosine": s.mean_cosine,
                        "mean_mapping_ms": s.mean_ms} for s in scores],
        "selected_k": chosen, "selected_digest": digests[chosen]}
    return chosen, rec
