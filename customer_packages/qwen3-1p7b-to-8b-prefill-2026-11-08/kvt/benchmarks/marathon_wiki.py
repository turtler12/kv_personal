"""Marathon (Zhang et al., ACL 2024) multiple-choice questions over LooGLE's long WIKIPEDIA articles.

Marathon turned LooGLE's long-dependency QA into 4-option questions (GPT-4 distractors, human-checked) but ships NO
answers (online leaderboard). Every Marathon item's context string IS a LooGLE document, and LooGLE ships the gold
answers, so labels are recovered deterministically:
  1. match the item to its LooGLE document (exact context; key = normalised 2000-char prefix);
  2. within that document take the LooGLE question whose first line has the highest token-F1 with the Marathon
     question; require F1 >= 0.8;
  3. a single-digit LooGLE answer indexes the numbered option lines inside the LooGLE question (use that line);
  4. label = the UNIQUE option whose normalised text (lowercase, non-alphanumerics -> space) equals the normalised
     gold; otherwise the item is dropped.
Only the extraction-style types are kept (``TYPES``; computation / timeline reordering are dropped). Wikipedia vs
film scripts: a document is a script if it has >= 5 ``INT.``/``EXT.`` markers (scripts are excluded: fiction).

Eval / own-docs split (fixed, documented): the own-docs pool must hold OWN_DOCS_16K articles >= 16,384 Qwen3 tokens
(50 train + 6 selection for the 50 x 16k shape). Eval = every article < 16k tokens + the (n_16k - OWN_DOCS_16K)
articles of 16k-28k tokens with the most kept questions (ties by key); own docs = every other article (all >= 16k,
incl. those > 28k, which can never be eval documents in the 32k window). kvt/evalmatched.py ``marathon_wiki``.

Sources (not gated): ``Hambaobao/Marathon`` (MIT) and ``bigai-nlco/LooGLE`` (CC-BY-SA-4.0), raw files pinned by
commit and cached under ``$HF_HOME/kvt-raw/marathon_wiki/``.
"""

from __future__ import annotations

import ast
import collections
import hashlib
import json
import os
import re
import urllib.request
from collections.abc import Mapping
from functools import lru_cache
from pathlib import Path
from typing import Any

from ..artifacts import read_text_robust
from .spec import mc_benchmark, register

_MREV = "ac8db02bf897d51110a668f591fc1ff5be272a71"
_LREV = "4b50b4cb9333b48b3f7ddfd307c1d13369be5d1e"
_URLS = {
    "marathon.json": f"https://huggingface.co/datasets/Hambaobao/Marathon/resolve/{_MREV}/marathon.json",
    "shortdep_qa.jsonl": f"https://huggingface.co/datasets/bigai-nlco/LooGLE/resolve/{_LREV}/data/shortdep_qa.jsonl",
    "longdep_qa.jsonl": f"https://huggingface.co/datasets/bigai-nlco/LooGLE/resolve/{_LREV}/data/longdep_qa.jsonl",
}
TYPES = ("shortdep_qa", "multiple_information_retrieval", "comprehension_and_reasoning")
MAX_CONTEXT_TOKENS = 28_000
OWN_DOCS_16K = 56
F1_MIN = 0.8


def raw_dir() -> Path:
    root = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
    return root / "kvt-raw" / "marathon_wiki" / f"{_MREV[:12]}-{_LREV[:12]}"


def _download(fname: str) -> Path:
    path = raw_dir() / fname
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(_URLS[fname], timeout=600) as resp:
            data = resp.read()
        tmp = path.with_name(path.name + ".part")
        tmp.write_bytes(data)
        os.replace(tmp, path)
    return path


def doc_key(text: str) -> str:
    return hashlib.sha256(re.sub(r"\s+", "", text)[:2000].lower().encode()).hexdigest()[:16]


def _words(s: str) -> list[str]:
    return re.sub(r"[^a-z0-9 ]", " ", s.lower()).split()


def _f1(a: str, b: str) -> float:
    a_, b_ = _words(a), _words(b)
    common = sum((collections.Counter(a_) & collections.Counter(b_)).values())
    if not a_ or not b_ or not common:
        return 0.0
    p, r = common / len(b_), common / len(a_)
    return 2 * p * r / (p + r)


@lru_cache(maxsize=1)
def _loogle() -> tuple[dict[str, str], dict[str, list[tuple[str, str]]]]:
    """(Wikipedia article text by key, LooGLE (question, answer) pairs by key); film scripts excluded."""
    docs: dict[str, str] = {}
    qa: dict[str, list[tuple[str, str]]] = collections.defaultdict(list)
    for f in ("shortdep_qa.jsonl", "longdep_qa.jsonl"):
        for line in read_text_robust(_download(f)).splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if len(re.findall(r"\b(?:INT\.|EXT\.)", r["context"])) >= 5:
                continue
            k = doc_key(r["context"])
            docs.setdefault(k, r["context"])
            qa[k].append((r["question"], r["answer"]))
    return docs, dict(qa)


def articles() -> dict[str, str]:
    return _loogle()[0]


@lru_cache(maxsize=1)
def labelled() -> list[dict[str, Any]]:
    """Marathon items on Wikipedia articles of the kept TYPES whose label is recovered (see module doc)."""
    docs, qa = _loogle()
    out = []
    for r in json.loads(read_text_robust(_download("marathon.json"))):
        k = doc_key(r["context"])
        if k not in docs or r["type"] not in TYPES:
            continue
        best_q, gold = max(qa[k], key=lambda x: _f1(x[0].split("\n")[0], r["question"]))
        if _f1(best_q.split("\n")[0], r["question"]) < F1_MIN:
            continue
        if re.fullmatch(r"\d", gold.strip()):
            lines = [x for x in best_q.split("\n")[1:] if re.match(r"\d\.", x.strip())]
            i = int(gold.strip()) - 1
            if 0 <= i < len(lines):
                gold = lines[i].split(".", 1)[1]
        opts = ast.literal_eval(r["options"]) if isinstance(r["options"], str) else r["options"]
        letters = sorted(opts)
        hit = [L for L in letters if _words(str(opts[L])) == _words(gold)]
        if len(hit) != 1 or letters != ["A", "B", "C", "D"]:
            continue
        out.append({"id": str(r["id"]), "type": r["type"], "doc": k, "question": r["question"],
                    "options": [str(opts[L]).strip() for L in letters], "label": letters.index(hit[0])})
    return out


@lru_cache(maxsize=1)
def article_tokens() -> dict[str, int]:
    """Qwen3 (1.7B tokenizer) token count of every article's prefill span; cached next to the raw files."""
    from ..registry import load_tokenizer, resolve

    cache = raw_dir() / f"prefill_tokens-{resolve('1.7B').revision[:12]}.json"
    if cache.exists():
        return json.loads(cache.read_text())
    tok = load_tokenizer("1.7B")
    out = {k: len(tok.encode(_context({"document": t}), add_special_tokens=False)) for k, t in articles().items()}
    tmp = cache.with_name(cache.name + ".part")
    tmp.write_text(json.dumps(out, sort_keys=True))
    os.replace(tmp, cache)
    return out


def split() -> tuple[set[str], set[str]]:
    """(eval article keys, own-docs article keys); see the module doc for the rule."""
    toks = article_tokens()
    nq = collections.Counter(r["doc"] for r in labelled())
    n16 = sum(t >= 16_384 for t in toks.values())
    take = n16 - OWN_DOCS_16K
    mid = sorted((k for k, t in toks.items() if 16_384 <= t <= MAX_CONTEXT_TOKENS), key=lambda k: (-nq[k], k))
    if take < 0 or take > len(mid):
        raise ValueError(f"cannot leave {OWN_DOCS_16K} own docs >= 16k: {n16} articles >= 16k, {len(mid)} of 16k-28k")
    ev = {k for k, t in toks.items() if t < 16_384} | set(mid[:take])
    return ev, set(toks) - ev


def _context(m: Mapping[str, Any]) -> str:
    return f"Article:\n{m['document'].strip()}\n\n"


def _tail(m: Mapping[str, Any]) -> str:
    return f"Question: {m['question']}\nAnswer:"


def _records() -> list[dict[str, Any]]:
    ev, docs = split()[0], articles()
    return [{**r, "document": docs[r["doc"]]} for r in labelled() if r["doc"] in ev]


register(mc_benchmark(
    "marathon_wiki",
    dataset_id="Hambaobao/Marathon+bigai-nlco/LooGLE",
    revision=f"{_MREV}+{_LREV}",
    split="wikipedia",
    question_key="question",
    id_key="id",
    choices=lambda m: [" " + o for o in m["options"]],
    label="label",
    context=_context,
    tail=_tail,
    load_records=_records,
    group_key="doc",
    metadata_keys=("id", "type", "doc", "question", "options", "label", "document"),
    num_choices=4,
    examples=500,
))
