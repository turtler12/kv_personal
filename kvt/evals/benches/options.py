"""Option (multiple-choice) benches: short QA scored by option-text NLL (HellaSwag, PIQA, ARC-Challenge) and the long-QA
benches scored by letter (QuALITY d50q10, ContractNLI d50q10, BAMBOO PaperQA 16k, LongHealth test patients, LongBench
v2 28k), whose chat format is the old ``<bench>_think`` protocol.

Each bench reproduces its old ``kvt/benchmarks/*.py`` spec: dataset pin, selection field, id field, metadata, the
selection namespace (``qwen3-kv-transfer-<old spec name>-v1``), document grouping / sampling and the record fields the
templates read (``configs/evals/prompts/templates.toml``). Item ids = the old ``exact_id``; ``doc`` = the old
bootstrap cluster (``doc:`` + sha1 of the context span, 12 hex); ``gold`` = the correct option's letter.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from typing import TYPE_CHECKING, Any

from kvt.evals.base import BenchItem
from kvt.evals.benches import sources
from kvt.evals.benches.core import BenchBase
from kvt.evals.benches.select import Sample, sampled_documents, select, whole_documents

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

__all__ = ["OptionBench", "option_benches"]

Records = Callable[["PreTrainedTokenizerBase | None"], Sequence[Mapping[str, Any]]]


@dataclass
class OptionBench(BenchBase):
    """One option bench (module doc). ``fields(metadata, text)`` -> the template fields; ``options(metadata)`` -> the
    option texts as the prompts use them; ``label(metadata)`` -> the correct option index."""

    records: Records = field(default=lambda tok: [], repr=False)
    dataset: str = ""
    split: str = ""
    text_key: str = ""
    id_key: str | None = None
    namespace: str = ""
    metadata_keys: tuple[str, ...] = ()
    group_key: str | None = None
    doc_sampling: tuple[int, int] | None = None      # (n_docs, questions_per_doc)
    fields: Callable[[Mapping[str, Any], str], dict[str, Any]] = field(default=lambda m, t: {}, repr=False)
    options: Callable[[Mapping[str, Any]], list[str]] = field(default=lambda m: [], repr=False)
    label: Callable[[Mapping[str, Any]], int] = field(default=lambda m: 0, repr=False)

    def _load_eval(self, filter_tok: PreTrainedTokenizerBase | None) -> list[BenchItem]:
        samples = select(self.records(filter_tok), dataset=self.dataset, split=self.split, text_key=self.text_key,
                         id_key=self.id_key, namespace=self.namespace, metadata_keys=self.metadata_keys)
        if self.doc_sampling is not None:
            assert self.group_key is not None
            samples = sampled_documents(samples, group_key=self.group_key, namespace=self.namespace,
                                        n_docs=self.doc_sampling[0], questions_per_doc=self.doc_sampling[1])
        elif self.group_key is not None:
            samples = whole_documents(samples, group_key=self.group_key, namespace=self.namespace)
        return [self._item(s) for s in samples]

    def _item(self, s: Sample) -> BenchItem:
        t, rec = self.templates, self.fields(s.metadata, s.text)
        context, question = t.render(t.context, rec), t.render(t.question, rec)
        opts = tuple(self.options(s.metadata))
        span = context or question
        return BenchItem(id=s.exact_id, doc="doc:" + hashlib.sha1(span.encode()).hexdigest()[:12], context=context,
                         question=question, options=opts, gold=t.letters[self.label(s.metadata)])


# ------------------------------------------------------------------------------------------------- record sources
def _hub(dataset: str, rev: str, split: str, name: str | None = None) -> Records:
    return lambda tok: sources.hf_dataset(dataset, name=name, split=split, revision=rev)


# QuALITY ----------------------------------------------------------------------------------------
QUALITY_REV = "4892b065e6a40f44fa61bc406df4c35fe91e9290"
MAX_ARTICLE_CHARS = 100_000      # old benchmarks/quality._MAX_ARTICLE_CHARS (keeps the head; no eval article is cut)

# ContractNLI ------------------------------------------------------------------------------------
CONTRACTNLI_REV = "8fe14d1a5dc3f17a6dcf0d6320137965890a555f"   # kiddothe2b/contract-nli refs/convert/parquet
CONTRACTNLI_URL = ("https://huggingface.co/datasets/kiddothe2b/contract-nli/resolve/"
                   f"{CONTRACTNLI_REV}/contractnli_b/test/0000.parquet")
CONTRACTNLI_OPTIONS = ("No", "Yes", "Not mentioned")          # ClassLabel 0 / 1 / 2

# BAMBOO -----------------------------------------------------------------------------------------
BAMBOO_REV = "f230f206148396c12774ef3a632df291d96dc6ab"
_BAMBOO_LETTER = re.compile(r"^\s*[A-D]\s*[.)]\s*")


def bamboo_records(text: str) -> list[dict[str, Any]]:
    """Lenient JSONL parse, clean 4-option single-answer rows only (old ``bamboo.parse_records``)."""
    rows: list[dict[str, Any]] = []
    for line in text.splitlines():
        if not line.strip():
            continue
        try:
            raw = json.loads(line, strict=False)
        except json.JSONDecodeError:
            continue
        answer = str(raw.get("answer", "")).strip()
        options = raw.get("options") or []
        if len(answer) != 1 or answer not in "ABCD" or len(options) != 4:
            continue
        rows.append({"content": raw["content"], "question": raw["question"],
                     "options": [_BAMBOO_LETTER.sub("", str(o)).strip() for o in options],
                     "label": "ABCD".index(answer)})
    return rows


def bamboo_file(name: str) -> str:
    return f"bamboo/{BAMBOO_REV}/{name}"


# LongHealth -------------------------------------------------------------------------------------
LONGHEALTH_REV = "87527ac6372ddb8b83df4b6bd697bc3fee406ee8"
LONGHEALTH_URL = (f"https://huggingface.co/datasets/HaimingW/ptb-longhealth/resolve/{LONGHEALTH_REV}/data/"
                  "test-00000-of-00001.parquet")
LONGHEALTH_SPLIT_SALT = "longhealth-split-v1"
LONGHEALTH_SPLIT = (8, 2, 10)    # train / val / test patients (old longhealth.N_TRAIN, N_VAL, N_TEST)
_LH_LETTERS = "ABCDE"


def longhealth_split_prompt(prompt: str) -> tuple[str, str]:
    """(patient-record span incl. "\\n\\n", question text) at the prompt's LAST "\\n\\nQuestion: "."""
    head, sep, question = prompt.rpartition("\n\nQuestion: ")
    if not sep or not head:
        raise ValueError("LongHealth prompt without a final 'Question:' line")
    return head + "\n\n", question.strip()


def longhealth_patient_split(patient_ids: Sequence[str]) -> dict[str, list[str]]:
    """Patients in sha256(salt NUL id) order: first 8 train, next 2 val, last 10 test (old ``patient_split``)."""
    order = sorted(set(patient_ids), key=lambda p: hashlib.sha256(f"{LONGHEALTH_SPLIT_SALT}\0{p}".encode()).hexdigest())
    n_tr, n_va, n_te = LONGHEALTH_SPLIT
    if len(order) != n_tr + n_va + n_te:
        raise ValueError(f"LongHealth split expects {n_tr + n_va + n_te} patients, got {len(order)}")
    return {"train": order[:n_tr], "val": order[n_tr:n_tr + n_va], "test": order[n_tr + n_va:]}


def longhealth_records(part: str) -> list[dict[str, Any]]:
    """Every question of the patients of ``part`` (old ``split_records``), with the prompt split into
    ``context_text`` / ``question_text`` and ``uid`` = ``<patient>-q<nn>``."""
    out, ctx_of = [], {}
    for r in sources.parquet_url(LONGHEALTH_URL, split="test"):
        context, question = longhealth_split_prompt(str(r["question"]))
        pid = str(r["patient_id"])
        if ctx_of.setdefault(pid, context) != context:
            raise ValueError(f"LongHealth {pid}: questions do not share one patient record")
        out.append({**r, "context_text": context, "question_text": question,
                    "uid": f"{pid}-q{int(r['question_no']):02d}"})
    keep = set(longhealth_patient_split([str(r["patient_id"]) for r in out])[part])
    return [r for r in out if str(r["patient_id"]) in keep]


# LongBench v2 -----------------------------------------------------------------------------------
LONGBENCH2_REV = "2b48e494f2c7a2f0af81aae178e05c7e1dde0fe9"
LONGBENCH2_MAX_TOKENS = 28_000                   # prefill span limit, filter-tokenizer tokens (no context truncated)
_LB2_MAX_CHARS = LONGBENCH2_MAX_TOKENS * 8        # longer contexts cannot fit: never tokenized (count -1)


@lru_cache(maxsize=1)
def longbench2_raw() -> tuple[dict[str, Any], ...]:
    return tuple(sources.raw_json(f"longbench2/{LONGBENCH2_REV}/data.json"))


def longbench2_prefill(x: Mapping[str, Any]) -> str:
    """The prefill span the 28k rule counts (old ``longbench2._context``)."""
    return f"Document:\n{x['context'].strip()}\n\n"


def longbench2_records(tok: PreTrainedTokenizerBase | None) -> list[dict[str, Any]]:
    """Items whose prefill span is <= 28,000 filter-tokenizer tokens, sorted by ``_id`` (old ``_records``)."""
    if tok is None:
        raise ValueError("longbench2_28k: the 28k length rule needs the filter tokenizer")
    raw = longbench2_raw()
    toks = sources.count_tokens("longbench2_28k-prefill", tok, {
        x["_id"]: longbench2_prefill(x) if len(x["context"]) <= _LB2_MAX_CHARS else None for x in raw})
    out = []
    for x in sorted(raw, key=lambda x: x["_id"]):
        if 0 <= toks[x["_id"]] <= LONGBENCH2_MAX_TOKENS:
            out.append({"id": x["_id"], "question": x["question"], "context": x["context"],
                        "doc": hashlib.sha256(x["context"].encode()).hexdigest()[:16], "domain": x["domain"],
                        "sub_domain": x["sub_domain"], "difficulty": x["difficulty"],
                        "options": [x[f"choice_{c}"] for c in "ABCD"], "label": "ABCD".index(x["answer"])})
    return out


def _ns(old_spec: str) -> str:
    return f"qwen3-kv-transfer-{old_spec}-v1"


def option_benches() -> list[OptionBench]:
    """Every kept option bench (module doc)."""
    return [
        OptionBench(
            name="hellaswag", kind="letter",
            records=_hub("Rowan/hellaswag", "218ec52e09a7e7462a5400043bb9a69a41d06b76", "validation"),
            dataset="Rowan/hellaswag", split="validation", text_key="ctx", id_key="ind", namespace=_ns("hellaswag"),
            metadata_keys=("endings", "label"), fields=lambda m, t: {"text": t},
            options=lambda m: [str(e) for e in m["endings"]], label=lambda m: int(m["label"])),
        OptionBench(
            name="piqa", kind="letter",
            records=_hub("nthngdy/piqa", "467437b6dc793b01c07946dd3e800b9bd3199993", "validation"),
            dataset="nthngdy/piqa", split="validation", text_key="goal", namespace=_ns("piqa"),
            metadata_keys=("sol1", "sol2", "label"), fields=lambda m, t: {"text": t},
            options=lambda m: [str(m["sol1"]), str(m["sol2"])], label=lambda m: int(m["label"])),
        OptionBench(
            name="arc_challenge", kind="letter",
            records=_hub("allenai/ai2_arc", "210d026faf9955653af8916fad021475a3f00453", "test", name="ARC-Challenge"),
            dataset="allenai/ai2_arc", split="test", text_key="question", id_key="id", namespace=_ns("arc_challenge"),
            metadata_keys=("choices", "answerKey"), fields=lambda m, t: {"text": t},
            options=lambda m: [str(x) for x in m["choices"]["text"]],
            label=lambda m: list(m["choices"]["label"]).index(m["answerKey"])),
        OptionBench(
            name="quality_d50q10", kind="letter", task="quality", round_robin_chat=True,
            records=_hub("tasksource/QuALITY", QUALITY_REV, "validation"),
            dataset="tasksource/QuALITY", split="validation", text_key="question", id_key="question_unique_id",
            namespace=_ns("quality"), group_key="article_id", doc_sampling=(50, 10),
            metadata_keys=("article", "article_id", "question", "options", "gold_label", "difficult"),
            fields=lambda m, t: {"article": str(m["article"])[:MAX_ARTICLE_CHARS], "question": m["question"]},
            options=lambda m: [str(o).strip() for o in m["options"]], label=lambda m: int(m["gold_label"]) - 1),
        OptionBench(
            name="contractnli_d50q10", kind="letter", task="contractnli", round_robin_chat=True,
            records=lambda tok: sources.parquet_url(CONTRACTNLI_URL, split="test"),
            dataset="kiddothe2b/contract-nli", split="test", text_key="hypothesis", namespace=_ns("contractnli"),
            group_key="premise", doc_sampling=(50, 10), metadata_keys=("premise", "hypothesis", "label"),
            fields=lambda m, t: {"premise": m["premise"], "hypothesis": m["hypothesis"]},
            options=lambda m: list(CONTRACTNLI_OPTIONS), label=lambda m: int(m["label"])),
        OptionBench(
            name="bamboo_paperqa_16k", kind="letter", task="bamboo", round_robin_chat=True,
            records=lambda tok: bamboo_records(sources.raw_text(bamboo_file("paperqa_16k.jsonl"))),
            dataset="RUCAIBox/BAMBOO", split="paperqa_16k", text_key="question", namespace=_ns("bamboo_paperqa_16k"),
            group_key="content", metadata_keys=("content", "question", "options", "label"),
            fields=lambda m, t: {"paper": m["content"].strip(), "question": m["question"]},
            options=lambda m: [str(o).strip() for o in m["options"]], label=lambda m: int(m["label"])),
        OptionBench(
            name="longhealth_test", kind="letter", task="longhealth", round_robin_chat=True,
            records=lambda tok: longhealth_records("test"),
            dataset="HaimingW/ptb-longhealth", split="test", text_key="question_text", id_key="uid",
            namespace=_ns("longhealth"), group_key="patient_id",
            metadata_keys=("context_text", "question_text", "patient_id", "question_no", "answer", *_LH_LETTERS),
            fields=lambda m, t: {"record": m["context_text"], "question": m["question_text"]},
            options=lambda m: [str(m[c]).strip() for c in _LH_LETTERS],
            label=lambda m: _LH_LETTERS.index(str(m["answer"]).strip())),
        OptionBench(
            name="longbench2_28k", kind="letter", task="longbench2", round_robin_chat=True, uses_filter=True,
            records=longbench2_records,
            dataset="THUDM/LongBench-v2", split="train", text_key="question", id_key="id",
            namespace=_ns("longbench2_28k"), group_key="doc",
            metadata_keys=("id", "question", "context", "doc", "domain", "sub_domain", "difficulty", "options", "label"),
            fields=lambda m, t: {"document": m["context"].strip(), "question": m["question"].strip()},
            options=lambda m: [str(o).strip() for o in m["options"]], label=lambda m: int(m["label"])),
    ]
