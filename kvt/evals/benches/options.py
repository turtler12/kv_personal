"""Option (multiple-choice) benches: short QA scored by option-text NLL (HellaSwag, PIQA, ARC-Challenge) and the long-QA
benches scored by letter (QuALITY d50q10, ContractNLI d50q10, BAMBOO PaperQA 16k, LongHealth test patients, LongBench
v2 28k), whose chat format is the old ``<bench>_think`` protocol.

Each bench reproduces its old ``kvt/benchmarks/*.py`` spec: dataset pin, selection field, id field, metadata, the
selection namespace (``globals [items].namespace`` over the old spec name), document grouping / sampling and the
record fields the eval's templates read. Item ids = the old ``exact_id``; ``doc`` = the old bootstrap cluster
(``doc:`` + sha1 of the context span, 12 hex); ``gold`` = the correct option's index. Limits (QuALITY article cut,
LongHealth patient split, LongBench v2 28k rule): ``globals [benches.<name>]``.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from typing import TYPE_CHECKING, Any

from kvt.evals.benches import sources
from kvt.evals.benches.core import BenchBase, Record, salted_sha
from kvt.evals.benches.select import sampled_documents, select, whole_documents

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

    from kvt.config.schema import GlobalsConfig

__all__ = ["OptionBench", "option_benches"]

# records(filter tokenizer, the bench's globals limits) -> the dataset rows
Records = Callable[["PreTrainedTokenizerBase | None", Mapping[str, Any]], Sequence[Mapping[str, Any]]]


@dataclass
class OptionBench(BenchBase):
    """One option bench (module doc). ``spec`` = the old spec name (selection namespace); ``fields(metadata, text)``
    -> the template fields; ``options(metadata)`` -> the option texts as the prompts use them; ``label(metadata)`` ->
    the correct option index."""

    records: Records = field(default=lambda tok, lim: [], repr=False)
    spec: str = ""
    dataset: str = ""
    split: str = ""
    text_key: str = ""
    id_key: str | None = None
    metadata_keys: tuple[str, ...] = ()
    group_key: str | None = None
    doc_sampling: tuple[int, int] | None = None      # (n_docs, questions_per_doc)
    fields: Callable[[Mapping[str, Any], str], dict[str, Any]] = field(default=lambda m, t: {}, repr=False)
    options: Callable[[Mapping[str, Any]], list[str]] = field(default=lambda m: [], repr=False)
    label: Callable[[Mapping[str, Any]], int] = field(default=lambda m: 0, repr=False)

    def _load_eval(self, rules: GlobalsConfig, filter_tok: PreTrainedTokenizerBase | None) -> list[Record]:
        ns = self.namespace(rules, self.spec)
        samples = select(self.records(filter_tok, self.limits(rules)), dataset=self.dataset, split=self.split,
                         text_key=self.text_key, id_key=self.id_key, namespace=ns, metadata_keys=self.metadata_keys)
        if self.doc_sampling is not None:
            assert self.group_key is not None
            samples = sampled_documents(samples, group_key=self.group_key, namespace=ns, n_docs=self.doc_sampling[0],
                                        questions_per_doc=self.doc_sampling[1])
        elif self.group_key is not None:
            samples = whole_documents(samples, group_key=self.group_key, namespace=ns)
        return [Record(id=s.exact_id, fields=self.fields(s.metadata, s.text), options=tuple(self.options(s.metadata)),
                       gold=self.label(s.metadata)) for s in samples]


# ------------------------------------------------------------------------------------------------- record sources
def _hub(dataset: str, rev: str, split: str, name: str | None = None) -> Records:
    return lambda tok, lim: sources.hf_dataset(dataset, name=name, split=split, revision=rev)


# QuALITY ----------------------------------------------------------------------------------------
QUALITY_REV = "4892b065e6a40f44fa61bc406df4c35fe91e9290"


def quality_records(tok: PreTrainedTokenizerBase | None, lim: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The validation rows, each article cut to its first ``max_article_chars`` (old ``_MAX_ARTICLE_CHARS``; no eval
    article is cut)."""
    rows = sources.hf_dataset("tasksource/QuALITY", name=None, split="validation", revision=QUALITY_REV)
    return [{**r, "article": str(r["article"])[:lim["max_article_chars"]]} for r in rows]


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
_LH_LETTERS = "ABCDE"


def longhealth_split_prompt(prompt: str) -> tuple[str, str]:
    """(patient-record span incl. "\\n\\n", question text) at the prompt's LAST "\\n\\nQuestion: "."""
    head, sep, question = prompt.rpartition("\n\nQuestion: ")
    if not sep or not head:
        raise ValueError("LongHealth prompt without a final 'Question:' line")
    return head + "\n\n", question.strip()


def longhealth_patient_split(patient_ids: Sequence[str], lim: Mapping[str, Any]) -> dict[str, list[str]]:
    """Patients in sha256(``split_salt`` NUL id) order, cut by ``split`` = (train, val, test) counts (old
    ``patient_split``)."""
    order = sorted(set(patient_ids), key=lambda p: salted_sha(lim["split_salt"], p))
    n_tr, n_va, n_te = lim["split"]
    if len(order) != n_tr + n_va + n_te:
        raise ValueError(f"LongHealth split expects {n_tr + n_va + n_te} patients, got {len(order)}")
    return {"train": order[:n_tr], "val": order[n_tr:n_tr + n_va], "test": order[n_tr + n_va:]}


def longhealth_records(part: str, lim: Mapping[str, Any]) -> list[dict[str, Any]]:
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
    keep = set(longhealth_patient_split([str(r["patient_id"]) for r in out], lim)[part])
    return [r for r in out if str(r["patient_id"]) in keep]


# LongBench v2 -----------------------------------------------------------------------------------
LONGBENCH2_REV = "2b48e494f2c7a2f0af81aae178e05c7e1dde0fe9"


@lru_cache(maxsize=1)
def longbench2_raw() -> tuple[dict[str, Any], ...]:
    return tuple(sources.raw_json(f"longbench2/{LONGBENCH2_REV}/data.json"))


def longbench2_prefill(x: Mapping[str, Any]) -> str:
    """The prefill span the 28k rule counts (old ``longbench2._context``)."""
    return f"Document:\n{x['context'].strip()}\n\n"


def longbench2_records(tok: PreTrainedTokenizerBase | None, lim: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Items whose prefill span is <= ``max_tokens`` filter-tokenizer tokens, sorted by ``_id`` (old ``_records``);
    contexts over ``max_chars`` cannot fit and are never tokenized (count -1)."""
    if tok is None:
        raise ValueError("longbench2_28k: the 28k length rule needs the filter tokenizer")
    raw = longbench2_raw()
    toks = sources.count_tokens("longbench2_28k-prefill", tok, {
        x["_id"]: longbench2_prefill(x) if len(x["context"]) <= lim["max_chars"] else None for x in raw})
    out = []
    for x in sorted(raw, key=lambda x: x["_id"]):
        if 0 <= toks[x["_id"]] <= lim["max_tokens"]:
            out.append({"id": x["_id"], "question": x["question"], "context": x["context"],
                        "doc": hashlib.sha256(x["context"].encode()).hexdigest()[:16], "domain": x["domain"],
                        "sub_domain": x["sub_domain"], "difficulty": x["difficulty"],
                        "options": [x[f"choice_{c}"] for c in "ABCD"], "label": "ABCD".index(x["answer"])})
    return out


def option_benches() -> list[OptionBench]:
    """Every kept option bench (module doc)."""
    return [
        OptionBench(
            name="hellaswag", spec="hellaswag",
            records=_hub("Rowan/hellaswag", "218ec52e09a7e7462a5400043bb9a69a41d06b76", "validation"),
            dataset="Rowan/hellaswag", split="validation", text_key="ctx", id_key="ind",
            metadata_keys=("endings", "label"), fields=lambda m, t: {"text": t},
            options=lambda m: [str(e) for e in m["endings"]], label=lambda m: int(m["label"])),
        OptionBench(
            name="piqa", spec="piqa",
            records=_hub("nthngdy/piqa", "467437b6dc793b01c07946dd3e800b9bd3199993", "validation"),
            dataset="nthngdy/piqa", split="validation", text_key="goal",
            metadata_keys=("sol1", "sol2", "label"), fields=lambda m, t: {"text": t},
            options=lambda m: [str(m["sol1"]), str(m["sol2"])], label=lambda m: int(m["label"])),
        OptionBench(
            name="arc_challenge", spec="arc_challenge",
            records=_hub("allenai/ai2_arc", "210d026faf9955653af8916fad021475a3f00453", "test", name="ARC-Challenge"),
            dataset="allenai/ai2_arc", split="test", text_key="question", id_key="id",
            metadata_keys=("choices", "answerKey"), fields=lambda m, t: {"text": t},
            options=lambda m: [str(x) for x in m["choices"]["text"]],
            label=lambda m: list(m["choices"]["label"]).index(m["answerKey"])),
        OptionBench(
            name="quality_d50q10", task="quality", spec="quality", records=quality_records,
            dataset="tasksource/QuALITY", split="validation", text_key="question", id_key="question_unique_id",
            group_key="article_id", doc_sampling=(50, 10),
            metadata_keys=("article", "article_id", "question", "options", "gold_label", "difficult"),
            fields=lambda m, t: {"article": m["article"], "question": m["question"]},
            options=lambda m: [str(o).strip() for o in m["options"]], label=lambda m: int(m["gold_label"]) - 1),
        OptionBench(
            name="contractnli_d50q10", task="contractnli", spec="contractnli",
            records=lambda tok, lim: sources.parquet_url(CONTRACTNLI_URL, split="test"),
            dataset="kiddothe2b/contract-nli", split="test", text_key="hypothesis",
            group_key="premise", doc_sampling=(50, 10), metadata_keys=("premise", "hypothesis", "label"),
            fields=lambda m, t: {"premise": m["premise"], "hypothesis": m["hypothesis"]},
            options=lambda m: list(CONTRACTNLI_OPTIONS), label=lambda m: int(m["label"])),
        OptionBench(
            name="bamboo_paperqa_16k", task="bamboo", spec="bamboo_paperqa_16k",
            records=lambda tok, lim: bamboo_records(sources.raw_text(bamboo_file("paperqa_16k.jsonl"))),
            dataset="RUCAIBox/BAMBOO", split="paperqa_16k", text_key="question",
            group_key="content", metadata_keys=("content", "question", "options", "label"),
            fields=lambda m, t: {"paper": m["content"].strip(), "question": m["question"]},
            options=lambda m: [str(o).strip() for o in m["options"]], label=lambda m: int(m["label"])),
        OptionBench(
            name="longhealth_test", task="longhealth", spec="longhealth",
            records=lambda tok, lim: longhealth_records("test", lim),
            dataset="HaimingW/ptb-longhealth", split="test", text_key="question_text", id_key="uid",
            group_key="patient_id",
            metadata_keys=("context_text", "question_text", "patient_id", "question_no", "answer", *_LH_LETTERS),
            fields=lambda m, t: {"record": m["context_text"], "question": m["question_text"]},
            options=lambda m: [str(m[c]).strip() for c in _LH_LETTERS],
            label=lambda m: _LH_LETTERS.index(str(m["answer"]).strip())),
        OptionBench(
            name="longbench2_28k", task="longbench2", uses_filter=True, spec="longbench2_28k",
            records=longbench2_records,
            dataset="THUDM/LongBench-v2", split="train", text_key="question", id_key="id", group_key="doc",
            metadata_keys=("id", "question", "context", "doc", "domain", "sub_domain", "difficulty", "options", "label"),
            fields=lambda m, t: {"document": m["context"].strip(), "question": m["question"].strip()},
            options=lambda m: [str(o).strip() for o in m["options"]], label=lambda m: int(m["label"])),
    ]
