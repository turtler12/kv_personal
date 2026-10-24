"""Stage-2 Example builders and the ONE loss-mask rule (DECISIONS #15 / #19 / #39 / #44); every drop is counted in
``Stage2Data.notes``.

**Layout.** ``prefix`` = what the source prefills; ``cont`` = ``native + tail + turn[:n]``: ``native`` = receiver-native
prompt tokens (traces: the question; selfstudy under ``mapped = "context"``: the instruction), ``tail`` = the
assistant-open ids of the row's thinking flag, ``turn`` = the receiver's turn (stored answer, rollout or trace ids).

**Mask** (:func:`turn_mask`; ``Example.loss_rows``, None = every row). Row j is the next-token distribution after
``cont[j]`` (``globals [stage2] rows``); it carries loss when the token it predicts lies in the supervised span.
``ChatFormat.split_turn`` gives the turn's think / answer spans; ``cont.supervise`` picks ``think``, ``answer`` or
``both`` (the whole turn); under ``answer`` an unclosed turn is dropped and counted (``on_unclosed = "drop"``) or
refused. ``cont.window``: ``turn_prefix`` = the first ``n`` turn tokens are teacher-forced (selfstudy: ``n = length -
len(tail)``, the tail counts toward ``length``; traces: ``n = length = trace_tokens``) and the span is supervised
inside them; ``span`` = teacher-force up to the span and keep its first ``length`` tokens. ``supervise_question`` also
supervises the rows predicting ``native[1:]``.
The two legacy rules this reproduces (pinned in ``tests/data``):

* selfstudy ``both`` = EVERY row from the one predicting ``tail[0]`` on, the last row (predicting past the window)
  included: the old ``reasoning_corpus.distill_docs`` docs with the KL at ``logits[-cont_len:]``;
* traces = the rows predicting the first ``trace_tokens`` trace tokens: rows ``q_len - 1 .. q_len - 2 + T`` (the last
  prompt row predicts trace[0]; the row after the last kept trace token is not supervised): old ``TraceItem.rows``.

**Kinds.**

* selfstudy (``glm5_map.stage2_docs`` layout): ``prefix`` = the decoding model's chat head + the user text in one
  piece (``mapped = "context+instruction"``), or ``head + PromptRow.context`` with ``native`` = the instruction encoded
  on its own (``mapped = "context"``); ``mapped = "context_only"`` (the mapping protocol D27) = ``"context"`` with
  ``Example.head`` = the chat head's length (its cache rows the receiver's own, ``kvt.maps.bridge.HeadRows``; the
  prefix must open with the whole head). A chat row (``PromptRow.history``, decision 6b) is
  ``kvt.models.chat.conversation_ids``: ``prefix`` = the opener + every prior turn in the receiver's format, ``native``
  = the self-study question as a new final user turn under EVERY ``mapped`` value (F3 / D17; D28: the prior turns'
  markers stay mapped, only the head is native under ``context_only``). Rows whose prompt
  exceeds ``prompt_cap`` are skipped and counted (DECISIONS #35); ``mode = "fixed"`` skips (counts) turns shorter
  than the window. Every stored turn is checked against the prompt it was generated from (``AnswerRow.prompt_sha`` =
  h16 of the prompt ids + tail). Message / context text never holds special tokens (``chat.check_plain``).
* traces (old ``task_stage2.build_trace_items``): ``prefix`` / ``native + tail`` = the two pieces of the traces eval's
  prompt; trace = the row's ``gen_ids``, trailing stop ids removed on thinking-off benches; the ``globals [traces]``
  filters drop looped / empty rows and keep or drop out-of-budget rows (all counted).
* corpus (old ``distill.prepare_distill_data``): ``prefix`` = the doc minus its last ``cont.length`` tokens, ``cont`` =
  those tokens, every row supervised; ``prefix_mix`` = doc i cut to ``P[i % len(P)] + length`` tokens first;
  ``pair_shuffle = "cross_doc"`` = the SOURCE prefills doc ``(i + 1) mod n`` of the same block (``source_prefix``).

``Stage2Data.inputs_key`` = canonical JSON of the kind's ``run_key`` ``stage2_inputs`` (``kvt/data/kinds.py``).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING

from kvt.config.keys import canonical_json, h16, plain
from kvt.data.base import Doc, Example, PromptRow, PromptSet, tokens_sha
from kvt.data.prompts import split_rows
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
           "trace_examples", "turn_mask"]


def stage2_data(kind: str, train: Sequence[Example], heldout: Sequence[Example], inputs: Mapping[str, str | None],
                notes: Mapping[str, object]) -> Stage2Data:
    """Stage2Data with ``sha`` = h16 over every field of every example (held-out, then train)."""
    if not train or not heldout:
        raise ValueError(f"{kind} stage-2 data: {len(train)} train / {len(heldout)} held-out examples")
    sha = h16({"heldout": [plain(e) for e in heldout], "train": [plain(e) for e in train]})
    return Stage2Data(kind=kind, train=tuple(train), heldout=tuple(heldout), inputs_key=canonical_json(inputs), sha=sha,
                      notes=dict(notes))


# ------------------------------------------------------------------------------------------------- the mask
def turn_mask(cont: ContinuationConfig, fmt: chat.ChatFormat, turn: Sequence[int], *, thinking: bool, native: int,
              tail: int, traces: bool) -> tuple[int, tuple[bool, ...] | None] | str:
    """(n, loss_rows) for ``cont = native + tail + turn[:n]`` (module docstring; ``fmt`` bound), or the drop reason
    ``"unclosed"`` / ``"short"`` / ``"unsupervised"`` (no supervised row inside the window)."""
    spans = fmt.split_turn(turn, thinking=thinking)
    if cont.supervise == "answer" and not spans.closed:
        if cont.on_unclosed == "error":
            raise ValueError(f"supervise 'answer': a turn of {len(turn)} tokens never closed its think block")
        return "unclosed"
    sel = {"think": spans.think, "answer": spans.answer, "both": slice(0, len(turn))}[cont.supervise]
    start = sel.start if cont.window == "span" else 0
    # "both" with native rows also supervises the row predicting tail[0] (computed natively; under a fully mapped
    # prefix that row has no logits): one turn token less, so at most cont.length rows are supervised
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
    """A prompt-only selfstudy example (``cont`` = its native tokens) continued by the receiver's ``turn`` (stored
    answer or student rollout): ``cont = native + tail + turn[:n]`` with its mask, or the drop reason."""
    assert ex.thinking is not None
    tail = chat.tail_ids(fmt, tok, ex.thinking)
    got = turn_mask(cont, fmt, turn, thinking=ex.thinking, native=len(ex.cont), tail=len(tail), traces=False)
    if isinstance(got, str):
        return got
    n, mask = got
    return replace(ex, cont=(*ex.cont, *tail, *turn[:n]), loss_rows=mask)


def _count(notes: dict[str, object], reason: str, rid: str) -> None:
    notes.setdefault(f"dropped_{reason}", []).append(rid)  # type: ignore[union-attr]


# ------------------------------------------------------------------------------------------------- selfstudy
def _prompts(data: SelfStudyData, prompts: PromptSet, receiver: ModelSpec, tok: PreTrainedTokenizerBase
             ) -> tuple[list[tuple[Example, str]], list[tuple[Example, str]], dict[str, object]]:
    """(train, held-out) prompt-only examples with the sha of their generation prompt (one-piece user turn + tail),
    over-cap rows skipped; and the notes."""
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
        if (n_head := head(r, prefix, flag)) is None:
            return None
        return Example(id=r.id, prefix=prefix, cont=tuple(chat.encode(tok, r.instruction)), thinking=flag,
                       group=r.id, head=n_head), gen_sha

    def head(r: PromptRow, prefix: Sequence[int], flag: bool) -> int | None:
        """``Example.head`` (D27 under ``mapped = "context_only"``: the receiver's own chat-head rows); None (the row
        is dropped and counted in ``dropped_head_merge``, D46) when the prefix does not open with the whole head, i.e.
        the first message's leading whitespace tokenizes together with the head's last token."""
        if data.mapped != "context_only":
            return 0
        h = chat.encode(tok, fmt.head_for(flag))
        if tuple(prefix[:len(h)]) != tuple(h):
            _count(notes, "head_merge", r.id)
            return None
        return len(h)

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
    """Prompt-only examples (``cont`` = native tokens) for student rollouts (``cont.source = "student"``): the rollout
    continues each with :func:`continue_example`; ``inputs`` = ``{"answers": None, "prompts": prompt_sha}``."""
    train, held, notes = _prompts(data, prompts, receiver, tok)
    return stage2_data("selfstudy", [e for e, _ in train], [e for e, _ in held],
                       {"answers": None, "prompts": prompts.sha}, notes)


def selfstudy_examples(data: SelfStudyData, cont: ContinuationConfig, prompts: PromptSet, header: AnswerSetHeader,
                       answers: Mapping[str, AnswerRow], receiver: ModelSpec, tok: PreTrainedTokenizerBase
                       ) -> Stage2Data:
    """Self-study examples on a stored answer set (module docstring)."""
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
    """Task-trace examples (module docstring) of the first ``n_train`` train / ``n_heldout`` val items (split order)
    and their first-pass rows of the traces eval; ``prompt`` = that eval's prompt of an item for the receiver
    (``kvt.evals.protocol.build_prompt``); ``train_key`` / ``val_key`` = the rows' result keys. An item without a row
    is dropped and counted."""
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
            if split + len(rest) + k > data.context_len:
                raise ValueError(f"{data.traces_eval} {part} item {it.id}: {split + len(rest) + k} tokens > "
                                 f"context_len {data.context_len}")
            out.append(Example(id=it.id, prefix=tuple(p.ids[:split]), cont=(*rest, *ids[:k]), thinking=p.thinking,
                               group=it.doc, loss_rows=mask))
        notes[part] = {"items": n, "used": len(out), "out_of_budget": oob, **drop}
        return out

    train = build(train_items, train_rows, data.n_train, "train")
    held = build(val_items, val_rows, data.n_heldout, "val")
    return stage2_data("traces", train, held, {"train": train_key, "val": val_key}, notes)


# ------------------------------------------------------------------------------------------------- corpus
def _corpus_block(docs: Sequence[Doc], data: CorpusData, length: int) -> list[Example]:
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
        out.append(Example(id=d.id, prefix=prefix, cont=tuple(s[-length:]), thinking=None, group=d.id,
                           source_prefix=None if other is None else tuple(other[: len(prefix)])))
    return out


def corpus_examples(data: CorpusData, cont: ContinuationConfig, train: Sequence[Doc],
                    heldout: Sequence[Doc]) -> Stage2Data:
    """Corpus examples (module docstring); ``inputs`` = ``{"docs": tokens_sha(train + held-out docs)}``."""
    if len(train) != data.n_train or len(heldout) != data.n_heldout:
        raise ValueError(f"corpus: {len(train)} / {len(heldout)} docs for n_train {data.n_train} / n_heldout "
                         f"{data.n_heldout}")
    tr, he = _corpus_block(train, data, cont.length), _corpus_block(heldout, data, cont.length)
    notes = {"train": len(tr), "heldout": len(he), "prefix_mix": list(data.prefix_mix),
             "pair_shuffle": data.pair_shuffle}
    return stage2_data("corpus", tr, he, {"docs": tokens_sha((*train, *heldout))}, notes)
