"""Benchmark spec + deterministic row loader for QA tasks (PIQA, HellaSwag)."""

from __future__ import annotations

import dataclasses
import hashlib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from ..data import select_deterministic_samples


@dataclass(frozen=True, slots=True)
class BenchmarkRow:
    exact_id: str
    prompt: str  # full prompt == context + tail when split; native prefills this whole
    choices: list[str]  # leading-space prefixed, as the research pipeline does
    label: int
    # Optional context/tail split for the A->B transfer arm. `context` is the leading span
    # (e.g. a QuALITY article) and `tail` the trailing span (e.g. the question); together they
    # equal `prompt`. They let the transfer arm vary WHERE prefill (model A) hands off to the
    # decode model B: prefill context-only (B sees the tail) or prefill the whole prompt (B only
    # decodes the answer). Both None -> no split; the bridge uses its last-token boundary.
    context: str | None = None
    tail: str | None = None
    # Chat format: score by GENERATING the reply and parsing which option it picks (no prefill,
    # no assumption that the first token is the letter). See evaluate_benchmark._generate_and_parse.
    generative: bool = False
    # Raw-text prompt with the tokenizer's BOS prepended (``with_bos``): evaluate_benchmark puts
    # ``tokenizer.bos_token_id`` before the prompt ids (unsplit rows) or the CONTEXT ids (split rows), for every arm.
    bos: bool = False


@dataclass(frozen=True, slots=True)
class BenchmarkSpec:
    name: str
    dataset_id: str
    revision: str
    split: str
    text_key: str  # becomes the prompt
    id_key: str | None
    hf_name: str | None  # dataset config name
    metadata_keys: tuple[str, ...]
    label_key: str
    num_choices: int  # nominal option count (informational); true chance is computed per-row
    default_examples: int
    build_choices: Callable[[Mapping[str, Any]], list[str]]
    namespace: str
    prompt_template: str = "{text}"  # e.g. "Question: {text}\nAnswer:" for QA datasets
    build_label: Callable[[Mapping[str, Any]], int] | None = None  # for non-int labels (ARC answerKey)
    # Context/tail builders for reading-comprehension tasks whose prompt spans >1 dynamic field
    # (e.g. article + question). When `build_context` is set, the prompt is `context + tail`
    # and the two spans are carried on the row so the transfer arm can split prefill there.
    build_context: Callable[[Mapping[str, Any]], str] | None = None
    build_tail: Callable[[Mapping[str, Any]], str] | None = None
    # Custom record source (replaces `datasets.load_dataset`) for data not loadable as a
    # plain HF dataset -- e.g. raw GitHub JSONL or an HF parquet-convert branch.
    load_records: Callable[[], Sequence[Mapping[str, Any]]] | None = None
    # Metadata field identifying the shared document. When set, selection takes WHOLE
    # documents (all their questions, deterministic doc order) so the context prefill can be
    # amortized across questions; `--examples N` is still N questions (last doc truncated).
    group_key: str | None = None
    # Lettered MC format: list the options as "A. ... B. ..." before the answer cue and score
    # the letters (" A", " B", ...) instead of each option's text. Set via
    # `with_letter_options`, which also renames the spec so results cache separately.
    lettered: bool = False
    # Chat format (Qwen3 chat template, thinking off): question/options as a user turn, score the
    # bare answer letter after the assistant header. Set via `with_chat_options`.
    chat: bool = False
    # Document-sampled eval (set via `with_doc_sampling`, requires `group_key`): the first `n_docs` documents in
    # the hash order that have >= `questions_per_doc` questions, and exactly the first `questions_per_doc` questions
    # of each (selection-key order) -- instead of "whole documents until N questions". `base` = the benchmark it
    # was derived from (same data, same selection namespace).
    n_docs: int | None = None
    questions_per_doc: int | None = None
    base: str = ""
    # BOS variant (set via `with_bos`): same rows and text; every arm tokenises [BOS] + the raw ids. For families
    # whose models use position 0 (<s>) as the attention sink (Mistral 3); Qwen3 has no BOS token (refused at eval).
    bos: bool = False


# ---- registry: benchmark modules self-register; the package auto-imports them ----
BENCHMARKS: dict[str, "BenchmarkSpec"] = {}


def register(spec: BenchmarkSpec) -> BenchmarkSpec:
    """Register a benchmark so `--benchmarks <name>` and the heatmaps can use it."""
    BENCHMARKS[spec.name] = spec
    return spec


def mc_benchmark(
    name: str,
    dataset_id: str,
    revision: str,
    *,
    question_key: str,
    choices: Callable[[Mapping[str, Any]], list[str]],
    label: Callable[[Mapping[str, Any]], int] | str = "label",
    metadata_keys: Sequence[str],
    split: str = "validation",
    hf_name: str | None = None,
    id_key: str | None = None,
    num_choices: int = 4,
    examples: int = 500,
    prompt_template: str = "{text}",
    context: Callable[[Mapping[str, Any]], str] | None = None,
    tail: Callable[[Mapping[str, Any]], str] | None = None,
    load_records: Callable[[], Sequence[Mapping[str, Any]]] | None = None,
    group_key: str | None = None,
) -> BenchmarkSpec:
    """Concise constructor for a multiple-choice benchmark (auto namespace + defaults).

    `choices` maps a row's metadata -> list of option strings (prefix each with a space).
    `label` is either the int-label metadata key (str) or a function -> correct option index.
    `context`/`tail` (optional, together) build a split prompt whose leading span (context,
    e.g. an article) can be prefilled on model A while the trailing span (tail, e.g. the
    question) runs on model B. Set both or neither; fields they read must be in `metadata_keys`.
    When set they replace `prompt_template` (the prompt becomes `context + tail`).
    """
    if (context is None) != (tail is None):
        raise ValueError("pass both `context` and `tail` for a split prompt, or neither")
    if group_key is not None and group_key not in metadata_keys:
        raise ValueError(f"group_key {group_key!r} must be listed in metadata_keys")
    return BenchmarkSpec(
        name=name, dataset_id=dataset_id, revision=revision, split=split,
        text_key=question_key, id_key=id_key, hf_name=hf_name,
        metadata_keys=tuple(metadata_keys),
        label_key=label if isinstance(label, str) else "label",
        num_choices=num_choices, default_examples=examples, build_choices=choices,
        namespace=f"qwen3-kv-transfer-{name}-v1", prompt_template=prompt_template,
        build_label=None if isinstance(label, str) else label,
        build_context=context, build_tail=tail,
        load_records=load_records, group_key=group_key,
    )


def load_benchmark_rows(spec: BenchmarkSpec, *, examples: int | None = None) -> list[BenchmarkRow]:
    """Deterministically select rows for one benchmark (identical to the research selection)."""

    if spec.load_records is not None:
        dataset: Sequence[Mapping[str, Any]] = spec.load_records()
    else:
        from datasets import load_dataset  # lazy

        dataset = load_dataset(
            spec.dataset_id, name=spec.hf_name, split=spec.split, revision=spec.revision
        )
    eligible = sum(
        1 for r in dataset if isinstance(r.get(spec.text_key), str) and r[spec.text_key].strip()
    )
    count = examples or spec.default_examples
    if count > eligible:  # small benchmarks (e.g. BAMBOO ~85 rows): use them all
        print(f"[{spec.name}] requested {count} examples but only {eligible} exist; using {eligible}")
        count = eligible
    if spec.n_docs is not None and spec.questions_per_doc is not None:
        full = spec.n_docs * spec.questions_per_doc
        if count > full:
            print(f"[{spec.name}] requested {count} examples; the design is {spec.n_docs} docs x "
                  f"{spec.questions_per_doc} questions = {full}; using {full}")
            count = full
    manifest = select_deterministic_samples(
        dataset,
        dataset_name=spec.dataset_id,
        split=spec.split,
        count=eligible if spec.group_key else count,
        text_key=spec.text_key,
        id_key=spec.id_key,
        namespace=spec.namespace,
        metadata_keys=spec.metadata_keys,
    )
    if spec.n_docs is not None:
        samples = _sampled_documents(manifest.samples, spec, count)
    elif spec.group_key:
        samples = _whole_documents(manifest.samples, spec.group_key, spec.namespace, count)
    else:
        samples = manifest.samples
    return [build_row(spec, sample.metadata, sample.exact_id, sample.text) for sample in samples]


def build_row(spec: BenchmarkSpec, metadata: Mapping[str, Any], exact_id: str, text: str | None = None) -> BenchmarkRow:
    """One BenchmarkRow from a record's metadata, exactly as ``load_benchmark_rows`` builds it (no selection). Also
    used for task-specific TRAINING items (kvt/taskdata.py), so their prompts match the eval's byte for byte. ``text``
    (the selection text field) is only needed for specs without a context/tail split."""
    label = spec.build_label(metadata) if spec.build_label is not None else int(metadata[spec.label_key])
    choices = spec.build_choices(metadata)
    if spec.build_context is not None:
        assert spec.build_tail is not None  # mc_benchmark enforces both-or-neither
        context = spec.build_context(metadata)
        tail = spec.build_tail(metadata)
        if spec.chat:  # user-turn header opens the context; options + assistant header end the tail
            context = CHAT_OPEN + context
            tail, choices = _chat_options(tail, choices)
        elif spec.lettered:  # options go in the tail, so a ctx-split still shares the context
            tail, choices = _letter_options(tail, choices)
        prompt = context + tail
    else:
        context = tail = None
        prompt = spec.prompt_template.format(text=text)
        if spec.chat:
            body, choices = _chat_options(prompt, choices)
            prompt = CHAT_OPEN + body
        elif spec.lettered:
            prompt, choices = _letter_options(prompt, choices)
    return BenchmarkRow(exact_id=exact_id, prompt=prompt, choices=choices, label=label, context=context, tail=tail,
                        generative=spec.chat, bos=spec.bos)


_ANSWER_CUE = "\nAnswer:"
_LETTERS = "ABCDEFGHIJ"


def _letter_options(text: str, choices: list[str]) -> tuple[str, list[str]]:
    """List `choices` as "A. ..." lines before the trailing answer cue; score letters instead.

    Scoring a single letter avoids continuation-NLL's weakness on long option sentences and
    its length bias between multi-token options.
    """

    if len(choices) > len(_LETTERS):
        raise ValueError(f"too many options to letter: {len(choices)}")
    letters = _LETTERS[: len(choices)]
    listing = "".join(f"\n{letter}. {choice.strip()}" for letter, choice in zip(letters, choices))
    body = text[: -len(_ANSWER_CUE)] if text.endswith(_ANSWER_CUE) else text
    return f"{body}{listing}{_ANSWER_CUE}", [f" {letter}" for letter in letters]


# Qwen3 chat template (identical across 0.6B-32B), generation prompt with thinking disabled.
CHAT_OPEN = "<|im_start|>user\n"
CHAT_CLOSE = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
CHAT_INSTRUCTION = "\n\nAnswer with the letter of the correct option."



def _chat_options(text: str, choices: list[str]) -> tuple[str, list[str]]:
    """Question text (answer cue dropped) + lettered options + instruction + assistant header (no
    prefill). The model then generates its reply; the option it picks is parsed from the text."""

    if len(choices) > len(_LETTERS):
        raise ValueError(f"too many options to letter: {len(choices)}")
    letters = _LETTERS[: len(choices)]
    listing = "".join(f"\n{letter}. {choice.strip()}" for letter, choice in zip(letters, choices))
    body = text[: -len(_ANSWER_CUE)] if text.endswith(_ANSWER_CUE) else text.rstrip()
    return f"{body}{listing}{CHAT_INSTRUCTION}{CHAT_CLOSE}", list(letters)


def with_chat_options(spec: BenchmarkSpec) -> BenchmarkSpec:
    """Chat-template variant of `spec` (same rows), cached under `<name>_chat`."""

    return dataclasses.replace(spec, name=f"{spec.name}_chat", lettered=True, chat=True)


def with_bos(spec: BenchmarkSpec) -> BenchmarkSpec:
    """The BOS variant of a raw-text spec (text or letters options; apply after `with_letter_options`): same rows and
    prompt text, every arm prepends the tokenizer's BOS id (evaluate_benchmark), cached under `<name>_bos` (e.g.
    `quality_d50q10_abcd_bos`, `hellaswag_bos`). Chat specs carry their family's turn markup and are refused."""

    if spec.chat:
        raise ValueError(f"{spec.name}: the BOS variant is for raw-text prompts, not chat-format specs")
    if spec.bos:
        raise ValueError(f"{spec.name}: already a BOS variant")
    return dataclasses.replace(spec, name=f"{spec.name}_bos", bos=True)


def with_doc_sampling(spec: BenchmarkSpec, n_docs: int, questions_per_doc: int) -> BenchmarkSpec:
    """Document-sampled variant of a grouped benchmark: `n_docs` documents x `questions_per_doc` questions each
    (`_sampled_documents`), registered/cached as `<name>_d<n_docs>q<questions_per_doc>`. Same selection namespace,
    so its documents are a superset-prefix of the base eval's document order."""

    if spec.group_key is None:
        raise ValueError(f"{spec.name}: document sampling needs a group_key")
    return dataclasses.replace(spec, name=f"{spec.name}_d{n_docs}q{questions_per_doc}", n_docs=n_docs,
                               questions_per_doc=questions_per_doc, default_examples=n_docs * questions_per_doc,
                               base=spec.base or spec.name)


def with_letter_options(spec: BenchmarkSpec) -> BenchmarkSpec:
    """The lettered-MC variant of `spec`: same rows (same selection namespace), options listed
    A-D in the prompt and scored by letter, cached under `<name>_abcd`."""

    return dataclasses.replace(spec, name=f"{spec.name}_abcd", lettered=True)


def _whole_documents(samples: Sequence[Any], group_key: str, namespace: str, count: int) -> list[Any]:
    """Order eligible samples document-by-document and keep the first `count` questions.

    Documents are ordered by a stable hash of (namespace, document key); questions within a
    document by their selection key. Taking a prefix keeps `--examples N` composable (N=500
    extends N=100) while consecutive rows share a context, so its prefill is amortized.
    """

    by_doc: dict[str, list[Any]] = {}
    for sample in samples:
        by_doc.setdefault(str(sample.metadata[group_key]), []).append(sample)

    def doc_order(doc: str) -> str:
        return hashlib.sha256(f"{namespace}\0{doc}".encode()).hexdigest()

    ordered = [
        sample
        for doc in sorted(by_doc, key=doc_order)
        for sample in sorted(by_doc[doc], key=lambda s: s.selection_key)
    ]
    return ordered[:count]


def _sampled_documents(samples: Sequence[Any], spec: BenchmarkSpec, count: int) -> list[Any]:
    """`spec.n_docs` documents x `spec.questions_per_doc` questions, document by document.

    Documents: the same stable hash order as `_whole_documents` (so the base eval's documents come first), skipping
    documents with fewer than `questions_per_doc` questions; questions: the first `questions_per_doc` of each document
    by selection key. Returns the first `count` rows (a prefix covers whole documents first)."""

    assert spec.group_key is not None and spec.n_docs is not None and spec.questions_per_doc is not None
    by_doc: dict[str, list[Any]] = {}
    for sample in samples:
        by_doc.setdefault(str(sample.metadata[spec.group_key]), []).append(sample)
    q = spec.questions_per_doc
    docs = [d for d in sorted(by_doc, key=lambda d: hashlib.sha256(f"{spec.namespace}\0{d}".encode()).hexdigest())
            if len(by_doc[d]) >= q][: spec.n_docs]
    if len(docs) < spec.n_docs:
        raise ValueError(f"[{spec.name}] only {len(docs)} documents have >= {q} questions; need {spec.n_docs}")
    rows = [s for d in docs for s in sorted(by_doc[d], key=lambda s: s.selection_key)[:q]]
    return rows[:count]
