"""Stage-2 Example builders: the old layouts by token id, every drop counted in a report.

* **selfstudy** (old ``reasoning_corpus.distill_docs`` prompt layout + the policy turn, ``glm5_map.stage2_docs``):
  ``prefix`` = the prompt row's user turn after the decoding model's chat head, encoded in one piece
  (``chat.user_ids(head + context + "\\n\\n" + instruction)``); ``cont`` = the assistant-open tail of the row's thinking
  flag (under the receiver's thinking rule) + the stored turn, truncated to ``cont.length`` tokens (tail included; the
  answer set's ``cap`` is separate). Held-out = the first ``n_heldout`` prompt rows, train = the next ``n_train``.
  Rows whose prompt exceeds ``context_len - cont.length`` tokens are skipped and counted (DECISIONS #35, one rule
  for every receiver). ``mode = "fixed"`` keeps exactly ``length`` tokens and skips (counts) shorter turns. Every
  stored turn is checked against the prompt it was generated from (``AnswerRow.prompt_sha``) and its flag.
* **traces** (old ``task_stage2.build_trace_items``): ``prefix`` = the context piece of the traces eval's prompt (the
  first piece of ``chat.prompt_ids``: chat head + context + blank line), ``cont`` = question + assistant opening +
  the first ``trace_tokens`` trace tokens; the loss covers only the rows that predict the kept trace tokens
  (``loss_rows = (q_len - 1, q_len - 1 + t_len)``, old ``TraceItem.rows``). Trace tokens = the row's generated ids;
  on a thinking-off bench its trailing stop ids are removed first (old ``response_text``); looped rows and empty
  traces are dropped, out-of-budget rows kept (all counted).
* **corpus** (old ``distill.prepare_distill_data`` on documents): ``prefix`` = the doc minus its last ``cont.length``
  tokens, ``cont`` = those tokens; ``prefix_mix`` = doc i cut to ``P[i % len(P)] + length`` tokens first (train and
  held-out each in their own order); ``pair_shuffle = "cross_doc"`` (the null-map control) = the SOURCE prefills the
  first ``len(prefix)`` tokens of doc ``(i + 1) mod n`` of the same block (old ``pair_partner``).

What stage 2 supervises is the legacy rule of each kind (the whole continuation; trace rows only). The
``ContinuationConfig.supervise`` / ``window`` / ``supervise_question`` fields of DECISIONS #15 do not exist in the
schema yet (``scratchpads/cleanup/ifc_G-data.md``); the mask will be built here once they do.

``Example`` lacks the ``loss_rows`` / ``source_prefix`` fields requested in ``ifc_D-stage2.md``; :class:`TraceExample`
and :class:`CrossDocExample` carry them until the base type does (``kvt.train.batching`` reads both by name).
"""

from __future__ import annotations

import collections
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, NamedTuple

from kvt.config.keys import canonical_json, h16, plain
from kvt.data.base import Doc, Example, PromptRow, PromptSet, tokens_sha
from kvt.data.prompts import split_rows
from kvt.gen.answers import flag_key, thinking_of, user_content
from kvt.models import chat
from kvt.train.base import Stage2Data

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

    from kvt.config.schema import ContinuationConfig, CorpusData, EvalSpec, ModelSpec, SelfStudyData, TraceData
    from kvt.evals.base import BenchItem, ResultRow
    from kvt.gen.base import AnswerRow, AnswerSetHeader

__all__ = ["Built", "CrossDocExample", "TraceExample", "corpus_examples", "selfstudy_examples", "selfstudy_prompts",
           "stage2_data", "trace_examples"]


@dataclass(frozen=True)
class TraceExample(Example):
    """A task-trace example: ``loss_rows`` = [r0, r1) continuation rows whose next-token distribution is supervised
    (row j = the distribution after ``cont[j]``)."""

    loss_rows: tuple[int, int]


@dataclass(frozen=True)
class CrossDocExample(Example):
    """A null-map control example: ``source_prefix`` = what the SOURCE prefills (another doc's tokens, same length
    as ``prefix``)."""

    source_prefix: tuple[int, ...]


class Built(NamedTuple):
    """Resolved examples + the build report (counts and dropped ids, for the map / control record)."""

    data: Stage2Data
    report: dict[str, object]


def stage2_data(kind: str, train: Sequence[Example], heldout: Sequence[Example], inputs_key: str) -> Stage2Data:
    """Stage2Data with ``sha`` = h16 over every field of every example (held-out, then train)."""
    if not train or not heldout:
        raise ValueError(f"{kind} stage-2 data: {len(train)} train / {len(heldout)} held-out examples")
    sha = h16({"heldout": [plain(e) for e in heldout], "train": [plain(e) for e in train]})
    return Stage2Data(kind=kind, train=tuple(train), heldout=tuple(heldout), inputs_key=inputs_key,  # type: ignore[arg-type]
                      sha=sha)


# ------------------------------------------------------------------------------------------------- selfstudy
def _special_ids(tok: PreTrainedTokenizerBase) -> frozenset[int]:
    return frozenset(int(i) for i in getattr(tok, "all_special_ids", ()) or ())


def _prompt_prefix(fmt: chat.ChatFormat, tok: PreTrainedTokenizerBase, row: PromptRow,
                   special: frozenset[int], head_specials: collections.Counter[int]) -> tuple[int, ...]:
    """The row's prompt ids (chat head + user turn); refuses content that encodes to special tokens (chat markup in
    the data would forge turns)."""
    ids = chat.user_ids(fmt, tok, user_content(row))
    if collections.Counter(i for i in ids if i in special) != head_specials:
        raise ValueError(f"prompt row {row.id}: its text encodes to special tokens of the {fmt.name} tokenizer")
    return tuple(ids)


def _prompt_rows(data: SelfStudyData, cont: ContinuationConfig, prompts: PromptSet, receiver: ModelSpec,
                 tok: PreTrainedTokenizerBase) -> tuple[list[tuple[PromptRow, tuple[int, ...]]],
                                                        list[tuple[PromptRow, tuple[int, ...]]], dict[str, object]]:
    """(train, held-out) rows with their prompt ids, over-cap rows skipped; and the report."""
    if prompts.name != data.prompts:
        raise ValueError(f"recipe names prompt set {data.prompts!r}, got {prompts.name!r}")
    cap = data.context_len - cont.length
    if cap < 1:
        raise ValueError(f"selfstudy: context_len {data.context_len} leaves no prompt room after cont.length "
                         f"{cont.length}")
    if cont.length > data.answers_cap:
        raise ValueError(f"cont.length {cont.length} > answers_cap {data.answers_cap}")
    fmt = chat.for_spec(receiver)
    special = _special_ids(tok)
    head_specials = collections.Counter(i for i in chat.encode(tok, fmt.head) if i in special)
    train_rows, held_rows = split_rows(prompts, n_train=data.n_train, n_heldout=data.n_heldout)
    over: list[str] = []

    def keep(rows: Sequence[PromptRow]) -> list[tuple[PromptRow, tuple[int, ...]]]:
        out = []
        for r in rows:
            ids = _prompt_prefix(fmt, tok, r, special, head_specials)
            if len(ids) > cap:
                over.append(r.id)
                continue
            out.append((r, ids))
        return out

    held, train = keep(held_rows), keep(train_rows)
    report: dict[str, object] = {"prompt_set": prompts.name, "prompt_sha": prompts.sha, "prompt_cap": cap,
                                 "rows_heldout": len(held_rows), "rows_train": len(train_rows),
                                 "skipped_over_cap": over}
    return train, held, report


def selfstudy_prompts(data: SelfStudyData, cont: ContinuationConfig, prompts: PromptSet, receiver: ModelSpec,
                      tok: PreTrainedTokenizerBase) -> tuple[tuple[Example, ...], tuple[Example, ...], dict[str, object]]:
    """(train, held-out, report): prompt-only examples (``cont`` empty) of the recipe's rows, what a student rollout
    continues (``Stage2Context.rollout`` adds the tail + rollout); over-cap rows skipped as in
    :func:`selfstudy_examples`."""
    train, held, report = _prompt_rows(data, cont, prompts, receiver, tok)

    def ex(r: PromptRow, ids: tuple[int, ...]) -> Example:
        return Example(id=r.id, prefix=ids, cont=(), thinking=thinking_of(receiver.thinking, r.thinking), group=r.id)

    return tuple(ex(*x) for x in train), tuple(ex(*x) for x in held), report


def _check_header(data: SelfStudyData, cont: ContinuationConfig, prompts: PromptSet, header: AnswerSetHeader,
                  receiver: ModelSpec) -> None:
    want = {"prompt_set": data.prompts, "prompt_sha": prompts.sha, "cap": data.answers_cap,
            "sampling": plain(dict(data.answers_sampling)), "chat": receiver.chat,
            "chat_options": dict(receiver.chat_options), "thinking_rule": receiver.thinking,
            "receiver_identity": plain(receiver.identity())}
    got = {"prompt_set": header.prompt_set, "prompt_sha": header.prompt_sha, "cap": header.cap,
           "sampling": plain(dict(header.sampling)), "chat": header.chat, "chat_options": dict(header.chat_options),
           "thinking_rule": header.thinking_rule, "receiver_identity": plain(dict(header.receiver_identity))}
    bad = sorted(k for k in want if want[k] != got[k])
    if bad:
        raise ValueError(f"answer set {header.answers_key} does not match the recipe / receiver in {bad}")
    if cont.length > header.cap:
        raise ValueError(f"cont.length {cont.length} > the answer set's cap {header.cap}")


def selfstudy_examples(data: SelfStudyData, cont: ContinuationConfig, prompts: PromptSet,
                       header: AnswerSetHeader, answers: Mapping[str, AnswerRow], receiver: ModelSpec,
                       tok: PreTrainedTokenizerBase) -> Built:
    """Self-study examples on a stored answer set (module docstring); ``inputs_key`` = the set's answers_key."""
    if cont.source != "stored":
        raise ValueError(f"selfstudy_examples trains on the stored answer set; cont.source {cont.source!r} uses "
                         "selfstudy_prompts + student rollouts")
    _check_header(data, cont, prompts, header, receiver)
    train, held, report = _prompt_rows(data, cont, prompts, receiver, tok)
    short: list[str] = []
    truncated = 0

    def ex(r: PromptRow, prefix: tuple[int, ...]) -> Example | None:
        nonlocal truncated
        flag = thinking_of(header.thinking_rule, r.thinking)
        tail = tuple(header.tail_ids[flag_key(flag)])
        a = answers.get(r.id)
        if a is None:
            raise ValueError(f"answer set {header.answers_key}: no turn for prompt row {r.id}")
        if a.thinking != flag or a.prompt_sha != h16([*prefix, *tail]):
            raise ValueError(f"answer set {header.answers_key}: row {r.id} was generated from another prompt / flag")
        full = (*tail, *a.ids)
        if cont.mode == "fixed" and len(full) < cont.length:
            short.append(r.id)
            return None
        truncated += len(full) > cont.length
        return Example(id=r.id, prefix=prefix, cont=tuple(full[: cont.length]), thinking=flag, group=r.id)

    held_ex = [e for e in (ex(*x) for x in held) if e is not None]
    train_ex = [e for e in (ex(*x) for x in train) if e is not None]
    report.update(answers_key=header.answers_key, skipped_short=short, truncated_to_length=truncated,
                  heldout=len(held_ex), train=len(train_ex))
    return Built(stage2_data("selfstudy", train_ex, held_ex, header.answers_key), report)


# ------------------------------------------------------------------------------------------------- traces
def _strip_stops(ids: Sequence[int], stops: frozenset[int]) -> list[int]:
    out = list(ids)
    while out and out[-1] in stops:
        out.pop()
    return out


def trace_examples(data: TraceData, cont: ContinuationConfig, spec: EvalSpec, train_items: Sequence[BenchItem],
                   val_items: Sequence[BenchItem], train_rows: Sequence[ResultRow], val_rows: Sequence[ResultRow],
                   receiver: ModelSpec, tok: PreTrainedTokenizerBase, *, train_key: str, val_key: str) -> Built:
    """Task-trace examples (module docstring) of the first ``n_train`` train / ``n_heldout`` val items (in split
    order) and their first-pass traces rows (``kvt.evals.traces.load_traces``: looped rows already dropped and
    missing rows already refused; an item without a row here is counted as dropped). ``train_key`` / ``val_key`` =
    the rows' result keys (``inputs_key``)."""
    from kvt.evals.protocol import build_prompt

    if spec.mode != "traces" or spec.id != data.traces_eval:
        raise ValueError(f"trace data names traces eval {data.traces_eval!r}, got {spec.id!r} ({spec.mode})")
    if cont.source != "stored" or cont.length != data.trace_tokens:
        raise ValueError(f"traces: cont.source must be 'stored' and cont.length == trace_tokens {data.trace_tokens}")
    fmt = chat.for_spec(receiver)
    stops = chat.stop_ids(fmt, tok)
    report: dict[str, object] = {"traces_eval": spec.id, "train_key": train_key, "val_key": val_key}

    def build(items: Sequence[BenchItem], rows: Sequence[ResultRow], n: int, part: str) -> list[Example]:
        if len(items) < n:
            raise ValueError(f"{spec.id} {part}: {len(items)} items < {n}")
        by_id = {r.id: r for r in rows if r.pass_ == "first"}
        out: list[Example] = []
        dropped: list[str] = []
        looped: list[str] = []
        empty: list[str] = []
        oob: list[str] = []
        for it in items[:n]:
            row = by_id.get(it.id)
            if row is None:
                dropped.append(it.id)
                continue
            if row.looped:
                looped.append(it.id)
                continue
            if row.gen_ids is None:
                raise ValueError(f"{spec.id} {part} row {it.id}: no gen_ids (traces are trained on token ids)")
            prompt = build_prompt(spec, it, receiver, tok, qonly=False)
            ids = list(row.gen_ids) if prompt.thinking else _strip_stops(row.gen_ids, stops)
            trace = ids[: data.trace_tokens]
            if not trace:
                empty.append(it.id)
                continue
            if row.finish == "length":
                oob.append(it.id)
            split = prompt.context_len
            q_len = len(prompt.ids) - split
            if split + q_len + len(trace) > data.context_len:
                raise ValueError(f"{spec.id} {part} item {it.id}: {split + q_len + len(trace)} tokens > context_len "
                                 f"{data.context_len}")
            out.append(TraceExample(id=it.id, prefix=tuple(prompt.ids[:split]),
                                    cont=(*prompt.ids[split:], *trace), thinking=prompt.thinking, group=it.doc,
                                    loss_rows=(q_len - 1, q_len - 1 + len(trace))))
        report[part] = {"items": n, "used": len(out), "dropped": dropped, "looped": looped, "empty": empty,
                        "out_of_budget": oob}
        return out

    train = build(train_items, train_rows, data.n_train, "train")
    held = build(val_items, val_rows, data.n_heldout, "val")
    return Built(stage2_data("traces", train, held, canonical_json({"train": train_key, "val": val_key})), report)


# ------------------------------------------------------------------------------------------------- corpus
def _pair_partner(n: int) -> list[int]:
    """The null-map pairing: doc i with doc (i + 1) mod n (a derangement for n >= 2)."""
    if n < 2:
        raise ValueError("pair_shuffle needs at least 2 documents per block")
    return [(i + 1) % n for i in range(n)]


def _corpus_block(docs: Sequence[Doc], data: CorpusData, length: int) -> list[Example]:
    mix = list(data.prefix_mix)
    seqs = [d.ids[: mix[i % len(mix)] + length] if mix else d.ids for i, d in enumerate(docs)]
    for d, s in zip(docs, seqs, strict=True):
        if not 1 <= length < len(s):
            raise ValueError(f"corpus doc {d.id}: continuation {length} needs a longer doc than {len(s)} tokens")
    partner = _pair_partner(len(docs)) if data.pair_shuffle == "cross_doc" else None
    out: list[Example] = []
    for i, (d, s) in enumerate(zip(docs, seqs, strict=True)):
        prefix, rest = tuple(s[:-length]), tuple(s[-length:])
        if partner is None:
            out.append(Example(id=d.id, prefix=prefix, cont=rest, thinking=None, group=d.id))
            continue
        other = seqs[partner[i]]
        if len(other) < len(s):
            raise ValueError("pair_shuffle: a partner doc is shorter than its doc (needs equal-length docs)")
        out.append(CrossDocExample(id=d.id, prefix=prefix, cont=rest, thinking=None, group=d.id,
                                   source_prefix=tuple(other[: len(prefix)])))
    return out


def corpus_examples(data: CorpusData, cont: ContinuationConfig, train: Sequence[Doc],
                    heldout: Sequence[Doc]) -> Built:
    """Corpus examples (module docstring); ``inputs_key`` = ``tokens_sha(train + held-out docs)``."""
    if cont.source != "document" or cont.heldout_source != "same":
        raise ValueError("corpus stage 2 supervises the documents' own tokens (cont.source 'document', "
                         "heldout_source 'same')")
    if len(train) != data.n_train or len(heldout) != data.n_heldout:
        raise ValueError(f"corpus: {len(train)} / {len(heldout)} docs for n_train {data.n_train} / n_heldout "
                         f"{data.n_heldout}")
    tr, he = _corpus_block(train, data, cont.length), _corpus_block(heldout, data, cont.length)
    report: dict[str, object] = {"train": len(tr), "heldout": len(he), "prefix_mix": list(data.prefix_mix),
                                 "pair_shuffle": data.pair_shuffle}
    return Built(stage2_data("corpus", tr, he, tokens_sha((*train, *heldout))), report)
