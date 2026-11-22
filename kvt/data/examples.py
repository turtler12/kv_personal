"""Stage-2 Example builders (selfstudy, traces, corpus) and the one loss-mask rule; every drop is counted in
``Stage2Data.notes``.

Layout: ``prefix`` = what the source prefills; ``cont = native + tail + turn[:n]`` (receiver-native prompt tokens,
assistant-open ids, the receiver's turn). Row j is the next-token distribution after ``cont[j]`` and carries loss
when the token it predicts lies in the supervised span (:func:`turn_mask`); legacy masks are pinned in
``tests/data``."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING

from kvt.config.keys import canonical_json, h16, plain
from kvt.data.base import Doc, Example, PromptRow, PromptSet, tokens_sha
from kvt.data.prompts import split_rows
from kvt.evals.protocol import native_head
from kvt.models import chat
from kvt.models.thinking import prompt_row_thinking
from kvt.train.base import Stage2Data

if TYPE_CHECKING:
    from collections.abc import Callable

    from transformers import PreTrainedTokenizerBase

    from kvt.config.schema import ContinuationConfig, CorpusData, ModelSpec, SelfStudyData, TraceData, TraceRules
    from kvt.evals.base import BenchItem, ResultRow
    from kvt.evals.protocol import Prompt
    from kvt.gen.base import AnswerRow, AnswerSetHeader

__all__ = ["continue_example", "corpus_examples", "selfstudy_examples", "selfstudy_prompts", "stage2_data",
           "mixed_data", "trace_examples", "turn_mask"]


def stage2_data(kind: str, train: Sequence[Example], heldout: Sequence[Example], inputs: Mapping[str, str | None],
                notes: Mapping[str, object]) -> Stage2Data:
    """Stage2Data with ``sha`` = h16 over every field of every example (held-out, then train)."""
    if not train or not heldout:
        raise ValueError(f"{kind} stage-2 data: {len(train)} train / {len(heldout)} held-out examples")
    sha = h16({"heldout": [plain(e) for e in heldout], "train": [plain(e) for e in train]})
    return Stage2Data(kind=kind, train=tuple(train), heldout=tuple(heldout), inputs_key=canonical_json(inputs), sha=sha,
                      notes=dict(notes))


def mixed_data(components: Sequence[tuple[str, Stage2Data]]) -> Stage2Data:
    """Combine already-split components without crossing train/held-out boundaries.

    IDs are namespaced so public benchmarks may safely reuse identifiers.  The component input keys, content hashes,
    sizes, and builder notes make the exact mixture and its decontaminated split auditable.
    """
    train: list[Example] = []
    heldout: list[Example] = []
    inputs: dict[str, str] = {}
    notes: dict[str, object] = {"split_rule": "component train -> train; component heldout -> heldout",
                                "components": {}}
    for name, data in components:
        if name in inputs:
            raise ValueError(f"mixed stage-2 duplicate component {name!r}")
        inputs[name] = data.inputs_key
        train.extend(replace(e, id=f"{name}:{e.id}") for e in data.train)
        heldout.extend(replace(e, id=f"{name}:{e.id}") for e in data.heldout)
        notes["components"][name] = {"sha": data.sha, "train": len(data.train),  # type: ignore[index]
                                     "heldout": len(data.heldout), "notes": data.notes}
    return stage2_data("mixed", train, heldout, inputs, notes)


# ------------------------------------------------------------------------------------------------- the mask
def turn_mask(cont: ContinuationConfig, fmt: chat.ChatFormat, turn: Sequence[int], *, thinking: bool, native: int,
              tail: int, traces: bool) -> tuple[int, tuple[bool, ...] | None] | str:
    """(n, loss_rows) for ``cont = native + tail + turn[:n]``, or the drop reason ``"unclosed"`` / ``"short"`` /
    ``"unsupervised"``."""
    spans = fmt.split_turn(turn, thinking=thinking)
    if cont.supervise == "answer" and not spans.closed:
        if cont.on_unclosed == "error":
            raise ValueError(f"supervise 'answer': a turn of {len(turn)} tokens never closed its think block")
        return "unclosed"
    sel = {"think": spans.think, "answer": spans.answer, "both": slice(0, len(turn))}[cont.supervise]
    start = sel.start if cont.window == "span" else 0
    # "both" with native rows also supervises the row predicting tail[0] (one turn token less, so <= cont.length rows)
    both_native = cont.supervise == "both" and not traces and native > 0
    budget = cont.length - (tail if cont.window == "turn_prefix" and not traces else 0) - both_native
    n = min(len(turn), start + budget)
    if cont.mode == "fixed" and n - start < budget:
        return "short"
    pre, rows = native + tail, native + tail + n
    lo, hi = (native - 1, rows) if cont.supervise == "both" and not traces else (pre + sel.start - 1,
                                                                                    pre + min(sel.stop, n) - 1)
    mask = [lo <= j < hi or (cont.supervise_question and j < native - 1) for j in range(rows)]
    if not any(mask):
        return "unsupervised"
    return n, None if all(mask) else tuple(mask)


def continue_example(ex: Example, turn: Sequence[int], cont: ContinuationConfig, fmt: chat.ChatFormat,
                     tok: PreTrainedTokenizerBase) -> Example | str:
    """A prompt-only selfstudy example continued by the receiver's ``turn``: ``cont = native + tail + turn[:n]`` with
    its mask, or the drop reason."""
    assert ex.thinking is not None
    tail = chat.tail_ids(fmt, tok, ex.thinking)
    got = turn_mask(cont, fmt, turn, thinking=ex.thinking, native=len(ex.cont), tail=len(tail), traces=False)
    if isinstance(got, str):
        return got
    n, mask = got
    return replace(ex, cont=(*ex.cont, *tail, *turn[:n]), loss_rows=mask)


def _count(notes: dict[str, object], reason: str, rid: str) -> None:
    notes.setdefault(f"dropped_{reason}", []).append(rid)  # type: ignore[union-attr]


def _head(prefix: Sequence[int], head: Sequence[int], notes: dict[str, object], rid: str) -> int | None:
    """``Example.head`` = len(head) when ``prefix`` opens with ``head``; None (dropped as ``head_merge``) otherwise."""
    if tuple(prefix[:len(head)]) != tuple(head):
        _count(notes, "head_merge", rid)
        return None
    return len(head)


# ------------------------------------------------------------------------------------------------- selfstudy
def _prompts(data: SelfStudyData, prompts: PromptSet, receiver: ModelSpec, tok: PreTrainedTokenizerBase
             ) -> tuple[list[tuple[Example, str]], list[tuple[Example, str]], dict[str, object]]:
    """(train, held-out) prompt-only examples with the sha of their generation prompt (over-cap rows skipped), and
    the notes."""
    if prompts.name != data.prompts:
        raise ValueError(f"recipe names prompt set {data.prompts!r}, got {prompts.name!r}")
    fmt = chat.for_spec(receiver)
    train_rows, held_rows = split_rows(prompts, n_train=data.n_train, n_heldout=data.n_heldout)
    notes: dict[str, object] = {"prompt_set": prompts.name, "prompt_sha": prompts.sha, "prompt_cap": data.prompt_cap,
                                "rows_heldout": len(held_rows), "rows_train": len(train_rows), "dropped_over_cap": []}

    def ex(r: PromptRow) -> tuple[Example, str] | None:
        flag = prompt_row_thinking(r.thinking, receiver, None, None)
        chat.check_plain(tok, [r.context, r.instruction, *chat.message_texts(r.history)],
                         f"prompt row {r.id} ({fmt.name} tokenizer)")
        if r.history:
            return _history_example(r, flag)
        one = tuple(chat.user_ids(fmt, tok, r.context + r.instruction, thinking=flag))
        if len(one) > data.prompt_cap:
            _count(notes, "over_cap", r.id)
            return None
        gen_sha = h16([*one, *chat.tail_ids(fmt, tok, flag)])
        if data.mapped == "context+instruction":
            return Example(id=r.id, prefix=one, cont=(), thinking=flag, group=r.id), gen_sha
        prefix = tuple(chat.user_ids(fmt, tok, r.context, thinking=flag))
        cont = tuple(chat.encode(tok, r.instruction))
        if (n_head := head(r, prefix, flag)) is None:
            return None
        if prefix + cont != one:   # kept, counted: the piecewise ids are not the prompt the answer was generated from
            notes.setdefault("kept_boundary_mismatch", []).append(r.id)  # type: ignore[union-attr]
        return Example(id=r.id, prefix=prefix, cont=cont, thinking=flag, group=r.id, head=n_head), gen_sha

    def head(r: PromptRow, prefix: Sequence[int], flag: bool) -> int | None:
        """``Example.head`` (the receiver's own chat-head rows); None (row dropped and counted) when the prefix does
        not open with the whole head."""
        if data.mapped != "context_only":
            return 0
        return _head(prefix, native_head(receiver, tok, flag), notes, r.id)

    def _history_example(r: PromptRow, flag: bool) -> tuple[Example, str] | None:
        ids, split = chat.conversation_ids(fmt, tok, r.history, r.instruction, thinking=flag)
        tail = chat.tail_ids(fmt, tok, flag)
        if tuple(ids[len(ids) - len(tail):]) != tuple(tail):
            raise ValueError(f"prompt row {r.id}: the assistant opening is not a token boundary of its chat prompt")
        if len(ids) - len(tail) > data.prompt_cap:
            _count(notes, "over_cap", r.id)
            return None
        if (n_head := head(r, ids[:split], flag)) is None:
            return None
        return Example(id=r.id, prefix=tuple(ids[:split]), cont=tuple(ids[split: len(ids) - len(tail)]), thinking=flag,
                       group=r.id, head=n_head), h16(ids)

    def keep(rows: Sequence[PromptRow]) -> list[tuple[Example, str]]:
        return [x for x in (ex(r) for r in rows) if x is not None]

    held = keep(held_rows)
    return keep(train_rows), held, notes


def selfstudy_prompts(data: SelfStudyData, prompts: PromptSet, receiver: ModelSpec, tok: PreTrainedTokenizerBase
                      ) -> Stage2Data:
    """Prompt-only examples for student rollouts, each continued with :func:`continue_example`."""
    train, held, notes = _prompts(data, prompts, receiver, tok)
    return stage2_data("selfstudy", [e for e, _ in train], [e for e, _ in held],
                       {"answers": None, "prompts": prompts.sha}, notes)


def selfstudy_examples(data: SelfStudyData, cont: ContinuationConfig, prompts: PromptSet, header: AnswerSetHeader,
                       answers: Mapping[str, AnswerRow], receiver: ModelSpec, tok: PreTrainedTokenizerBase
                       ) -> Stage2Data:
    """Self-study examples on a stored answer set; each stored turn is checked against the prompt it was generated
    from."""
    if cont.source != "stored":
        raise ValueError(f"selfstudy_examples trains on the stored answer set; cont.source {cont.source!r} uses "
                         "selfstudy_prompts + student rollouts")
    want = {"prompt_sha": prompts.sha, "chat": receiver.chat, "chat_options": dict(receiver.chat_options),
            "thinking_rule": receiver.thinking, "receiver_identity": plain(receiver.identity())}
    got = {"prompt_sha": header.prompt_sha, "chat": header.chat, "chat_options": dict(header.chat_options),
           "thinking_rule": header.thinking_rule, "receiver_identity": plain(dict(header.receiver_identity))}
    bad = sorted(k for k in want if want[k] != got[k])
    if bad or cont.length > header.cap:
        raise ValueError(f"answer set {header.answers_key} does not match the recipe / receiver in {bad} or its cap "
                         f"{header.cap} < cont.length {cont.length}")
    train, held, notes = _prompts(data, prompts, receiver, tok)
    fmt = chat.for_spec(receiver, tok)

    def build(rows: list[tuple[Example, str]]) -> list[Example]:
        out = []
        for e, gen_sha in rows:
            a = answers.get(e.id)
            if a is None:
                raise ValueError(f"answer set {header.answers_key}: no turn for prompt row {e.id}")
            if a.thinking != e.thinking or a.prompt_sha != gen_sha:
                raise ValueError(f"answer set {header.answers_key}: row {e.id} was generated from another prompt or "
                                 "flag")
            got = continue_example(e, a.ids, cont, fmt, tok)
            if isinstance(got, str):
                _count(notes, got, e.id)
            else:
                out.append(got)
        return out

    held_ex, train_ex = build(held), build(train)
    notes.update(answers_key=header.answers_key, heldout=len(held_ex), train=len(train_ex))
    return stage2_data("selfstudy", train_ex, held_ex, {"answers": header.answers_key, "prompts": prompts.sha}, notes)


# ------------------------------------------------------------------------------------------------- traces
def trace_examples(data: TraceData, cont: ContinuationConfig, rules: TraceRules, prompt: Callable[[BenchItem], Prompt],
                   train_items: Sequence[BenchItem], val_items: Sequence[BenchItem], train_rows: Sequence[ResultRow],
                   val_rows: Sequence[ResultRow], receiver: ModelSpec, tok: PreTrainedTokenizerBase, *,
                   train_key: str, val_key: str) -> Stage2Data:
    """Task-trace examples of the first ``n_train`` train / ``n_heldout`` val items and their first-pass traces rows;
    an item without a row is dropped and counted."""
    fmt = chat.for_spec(receiver, tok)
    stops = chat.stop_ids(fmt, tok)
    notes: dict[str, object] = {"train_key": train_key, "val_key": val_key}

    def build(items: Sequence[BenchItem], rows: Sequence[ResultRow], n: int, part: str) -> list[Example]:
        if len(items) < n:
            raise ValueError(f"{data.traces_eval} {part}: {len(items)} items < {n}")
        by_id = {r.id: r for r in rows if r.pass_ == "first"}
        out: list[Example] = []
        drop: dict[str, object] = {}
        oob: list[str] = []
        for it in items[:n]:
            row = by_id.get(it.id)
            if row is None or (row.looped and rules.drop_looped):
                _count(drop, "missing" if row is None else "looped", it.id)
                continue
            if row.gen_ids is None:
                raise ValueError(f"{data.traces_eval} {part} row {it.id}: no gen_ids (traces train on token ids)")
            p = prompt(it)
            ids = list(row.gen_ids)
            while not p.thinking and rules.strip_stop == "thinking_off" and ids and ids[-1] in stops:
                ids.pop()
            if not ids and rules.drop_empty:
                _count(drop, "empty", it.id)
                continue
            if row.finish == "length":
                if not rules.keep_out_of_budget:
                    _count(drop, "out_of_budget", it.id)
                    continue
                oob.append(it.id)
            split, rest, tail = p.context_len, p.ids[p.context_len:], chat.tail_ids(fmt, tok, p.thinking)
            ok = tuple(rest[len(rest) - len(tail):]) == tuple(tail)
            if cont.supervise_question and not ok:
                raise ValueError(f"{data.traces_eval}: the assistant-open tail is not a token boundary of item {it.id}")
            native = len(rest) - len(tail) if ok else len(rest)
            got = turn_mask(cont, fmt, ids, thinking=p.thinking, native=native, tail=len(rest) - native, traces=True)
            if isinstance(got, str):
                _count(drop, got, it.id)
                continue
            k, mask = got
            if (n_head := _head(p.ids[:split], native_head(receiver, tok, p.thinking), drop, it.id)) is None:
                continue
            if split + len(rest) + k > data.context_len:
                raise ValueError(f"{data.traces_eval} {part} item {it.id}: {split + len(rest) + k} tokens > "
                                 f"context_len {data.context_len}")
            out.append(Example(id=it.id, prefix=tuple(p.ids[:split]), cont=(*rest, *ids[:k]), thinking=p.thinking,
                               group=it.doc, loss_rows=mask, head=n_head))
        notes[part] = {"items": n, "used": len(out), "out_of_budget": oob, **drop}
        return out

    train = build(train_items, train_rows, data.n_train, "train")
    held = build(val_items, val_rows, data.n_heldout, "val")
    return stage2_data("traces", train, held, {"train": train_key, "val": val_key}, notes)


# ------------------------------------------------------------------------------------------------- corpus
def _corpus_block(docs: Sequence[Doc], data: CorpusData, length: int, head: Sequence[int],
                  notes: dict[str, object]) -> list[Example]:
    mix = list(data.prefix_mix)
    seqs = [d.ids[: mix[i % len(mix)] + length] if mix else d.ids for i, d in enumerate(docs)]
    for d, s in zip(docs, seqs, strict=True):
        if not 1 <= length < len(s):
            raise ValueError(f"corpus doc {d.id}: continuation {length} needs a longer doc than {len(s)} tokens")
    if data.pair_shuffle == "cross_doc" and len(docs) < 2:
        raise ValueError("pair_shuffle needs at least 2 documents per block")
    out: list[Example] = []
    for i, (d, s) in enumerate(zip(docs, seqs, strict=True)):
        prefix = tuple(s[:-length])
        other = seqs[(i + 1) % len(seqs)] if data.pair_shuffle == "cross_doc" else None
        if other is not None and len(other) < len(s):
            raise ValueError("pair_shuffle: a partner doc is shorter than its doc (needs equal-length docs)")
        if (n_head := _head(prefix, head, notes, d.id)) is None:
            continue
        out.append(Example(id=d.id, prefix=prefix, cont=tuple(s[-length:]), thinking=None, group=d.id,
                           source_prefix=None if other is None else tuple(other[: len(prefix)]), head=n_head))
    return out


def corpus_examples(data: CorpusData, cont: ContinuationConfig, train: Sequence[Doc], heldout: Sequence[Doc],
                    receiver: ModelSpec, tok: PreTrainedTokenizerBase) -> Stage2Data:
    """Corpus examples: ``prefix`` = the doc minus its last ``cont.length`` tokens, every ``cont`` row supervised."""
    if len(train) != data.n_train or len(heldout) != data.n_heldout:
        raise ValueError(f"corpus: {len(train)} / {len(heldout)} docs for n_train {data.n_train} / n_heldout "
                         f"{data.n_heldout}")
    head, notes = native_head(receiver, tok, None), {}
    tr, he = _corpus_block(train, data, cont.length, head, notes), _corpus_block(heldout, data, cont.length, head, notes)
    notes.update(train=len(tr), heldout=len(he), prefix_mix=list(data.prefix_mix), pair_shuffle=data.pair_shuffle)
    return stage2_data("corpus", tr, he, {"docs": tokens_sha((*train, *heldout))}, notes)
