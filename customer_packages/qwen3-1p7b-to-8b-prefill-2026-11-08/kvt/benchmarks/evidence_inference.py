"""Evidence Inference 2.0 (DeYoung et al., 2020): does an intervention significantly increase / not change /
decrease an outcome vs a comparator, according to a full-text randomized controlled trial article (PubMed Central)?

Natively 3-option; the shipped ``choices`` are always [significantly increased, no significant difference,
significantly decreased] (label = their index). Prefill span = the article; tail = the shipped question.
Eval = the TEST split (1,216 usable questions over 332 articles; 6 rows have an empty article -> each article's
text is taken from any row of the same pmcid that carries it). Articles: median ~6.1k Qwen3 tokens, max ~19.5k
(all fit the 32k window). Train + dev articles (disjoint from test by pmcid) are the own-docs pool
(kvt/evalmatched.py ``evidence_inference``): 773 reach 8k tokens but only ~26 reach 16k, so the large own-docs shape
is 8k for this benchmark. Caveat: the abstract (near the start) often states the result.

Source: ``araag2/Evidence_Inference_v2`` config ``source`` (CC-BY-SA-4.0 re-upload of jayded/evidence-inference),
parquet files pinned by commit, cached under ``$HF_HOME/kvt-raw/evidence_inference/``.
"""

from __future__ import annotations

import ast
import os
import urllib.request
from collections.abc import Mapping
from functools import lru_cache
from pathlib import Path
from typing import Any

from .spec import mc_benchmark, register

_REV = "4ac560c30c0aa441e584ed01771060ad4c8d67c4"
_URL = "https://huggingface.co/datasets/araag2/Evidence_Inference_v2/resolve/{rev}/source/{split}-00000-of-00001.parquet"
SPLITS = ("train", "dev", "test")
CHOICES = ("significantly increased", "no significant difference", "significantly decreased")


def _download(split: str) -> Path:
    root = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
    path = root / "kvt-raw" / "evidence_inference" / _REV / f"source-{split}.parquet"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(_URL.format(rev=_REV, split=split), timeout=600) as resp:
            data = resp.read()
        tmp = path.with_name(path.name + ".part")
        tmp.write_bytes(data)
        os.replace(tmp, path)
    return path


@lru_cache(maxsize=1)
def _rows() -> dict[str, list[dict[str, Any]]]:
    import pyarrow.parquet as pq

    return {s: pq.read_table(_download(s), columns=["pmcid", "id", "question", "choices", "label", "Article_Content"])
            .to_pylist() for s in SPLITS}


@lru_cache(maxsize=1)
def articles() -> dict[str, str]:
    """pmcid -> the longest non-empty article text over all rows / splits."""
    out: dict[str, str] = {}
    for rows in _rows().values():
        for r in rows:
            t = (r["Article_Content"] or "").strip()
            if len(t) > len(out.get(str(r["pmcid"]), "")):
                out[str(r["pmcid"])] = t
    return out


def split_pmcids(split: str) -> set[str]:
    return {str(r["pmcid"]) for r in _rows()[split]}


def _context(m: Mapping[str, Any]) -> str:
    return f"Article:\n{m['document']}\n\n"


def _tail(m: Mapping[str, Any]) -> str:
    return f"Question: {m['question']}\nAnswer:"


def _records() -> list[dict[str, Any]]:
    docs = articles()
    out = []
    for r in _rows()["test"]:
        pid = str(r["pmcid"])
        choices = ast.literal_eval(r["choices"]) if isinstance(r["choices"], str) else list(r["choices"])
        if not docs.get(pid) or tuple(choices) != CHOICES or r["label"] not in CHOICES:
            continue
        out.append({"id": str(r["id"]), "pmcid": pid, "question": r["question"].strip(), "document": docs[pid],
                    "label": CHOICES.index(r["label"])})
    return out


register(mc_benchmark(
    "evidence_inference",
    dataset_id="araag2/Evidence_Inference_v2",
    revision=_REV,
    split="test",
    question_key="question",
    id_key="id",
    choices=lambda m: [" " + c for c in CHOICES],
    label="label",
    context=_context,
    tail=_tail,
    load_records=_records,
    group_key="pmcid",
    metadata_keys=("id", "pmcid", "question", "document", "label"),
    num_choices=3,
    examples=500,
))
