"""FinDVer (Zhao et al., EMNLP 2024): claim verification over long real financial filings (10-K / 10-Q, Jan-Apr 2024).

Each example is one expert-written claim about one filing, labelled true / false (subsets: information extraction,
numeric reasoning, knowledge-intensive reasoning). Framed like ContractNLI: the filing is the prefill span, the
claim + "is the claim true? Answer Yes or No." the per-question tail, options " No" / " Yes".

Why it is here: the only long-QA benchmark found (2026-10-09 survey) that is neither legal nor fiction AND has
enough of its OWN non-eval documents for the large own-docs shape (200 + 6 docs >= 16k tokens) as well as the
small one (50 + 6 x 2k): 600 filings, median ~52k Qwen3 tokens.

Eval set (fixed, documented): every claim (test + testmini, 2,400 claims over 539 filings) whose filing's prefill
span is <= MAX_CONTEXT_TOKENS Qwen3 tokens, so no context is ever truncated inside the 32k window: 111 filings /
485 claims (55% true -> majority baseline ~0.55). The remaining 489 filings (incl. the 61 without claims) are the
own-docs corpus (kvt/evalmatched.py ``findver``). Length-filtering favours 10-Qs and smaller filers (caveat).

Source: not on the HF Hub -- the GitHub repo tarball at a pinned commit (MIT), extracted once to
``$HF_HOME/kvt-raw/findver/<rev>/{data,financial_reports}/``. Each filing is a list of paragraphs (tables already in
markdown); the prefill span joins them with blank lines. Labels are balanced overall (851 true / 849 false).
"""

from __future__ import annotations

import io
import json
import os
import tarfile
import urllib.request
from collections.abc import Mapping
from functools import lru_cache
from pathlib import Path
from typing import Any

from ..artifacts import read_text_robust
from .spec import mc_benchmark, register

_REV = "e8bb237def4ce555a606a45edba22666e31df248"
_TARBALL = f"https://codeload.github.com/yilunzhao/FinDVer/tar.gz/{_REV}"
MAX_CONTEXT_TOKENS = 28_000
_CHOICES = (" No", " Yes")  # label = int(entailment_label)


def raw_dir() -> Path:
    root = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
    return root / "kvt-raw" / "findver" / _REV


def _download() -> Path:
    """Extract data/*.json + financial_reports/*.json from the pinned tarball (once; marker file = complete)."""
    d = raw_dir()
    if (d / "COMPLETE").exists():
        return d
    d.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(_TARBALL, timeout=600) as resp:
        blob = resp.read()
    n = 0
    with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as tar:
        for m in tar:
            parts = m.name.split("/", 1)
            if not m.isfile() or len(parts) < 2:
                continue
            rel = parts[1]
            if (rel.startswith("data/") or rel.startswith("financial_reports/")) and rel.endswith(".json"):
                out = d / rel
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_bytes(tar.extractfile(m).read())
                n += 1
    (d / "COMPLETE").write_text(f"{n} files from {_TARBALL}\n")
    return d


def report_names() -> list[str]:
    return sorted(p.name for p in (_download() / "financial_reports").glob("*.json"))


def report_text(name: str) -> str:
    rep = json.loads(read_text_robust((_download() / "financial_reports" / name)))
    return "\n\n".join(str(p["context"]).strip() for p in rep["context"] if str(p["context"]).strip())


def _context(m: Mapping[str, Any]) -> str:
    """Prefill span: the whole filing."""
    return f"Report:\n{m['document']}\n\n"


def _tail(m: Mapping[str, Any]) -> str:
    return (f"Claim: {m['statement']}\n"
            "Question: According to the report, is the claim true? Answer Yes or No.\nAnswer:")


def claims() -> list[dict[str, Any]]:
    d = _download() / "data"
    return [c for f in ("test.json", "testmini.json") for c in json.loads(read_text_robust((d / f)))]


@lru_cache(maxsize=1)
def report_tokens() -> dict[str, int]:
    """Qwen3 (1.7B tokenizer) token count of every filing's prefill span; cached next to the raw files."""
    from ..registry import load_tokenizer, resolve

    p = resolve("1.7B")
    cache = raw_dir() / f"prefill_tokens-{p.revision[:12]}.json"
    if cache.exists():
        return json.loads(cache.read_text())
    tok = load_tokenizer("1.7B")
    out = {n: len(tok.encode(_context({"document": report_text(n)}), add_special_tokens=False))
           for n in report_names()}
    tmp = cache.with_name(cache.name + ".part")
    tmp.write_text(json.dumps(out, sort_keys=True))
    os.replace(tmp, cache)
    return out


def eval_reports() -> set[str]:
    """Filings the eval scores: those with >= 1 claim whose prefill span fits MAX_CONTEXT_TOKENS."""
    toks = report_tokens()
    return {c["report"] for c in claims() if toks[c["report"]] <= MAX_CONTEXT_TOKENS}


def _records() -> list[dict[str, Any]]:
    keep, texts = eval_reports(), {}
    rows = []
    for c in sorted(claims(), key=lambda c: c["example_id"]):
        if c["report"] in keep:
            if c["report"] not in texts:
                texts[c["report"]] = report_text(c["report"])
            rows.append({"example_id": c["example_id"], "report": c["report"], "subset": c["subset"],
                         "statement": c["statement"], "document": texts[c["report"]],
                         "label": int(bool(c["entailment_label"]))})
    return rows


register(mc_benchmark(
    "findver",
    dataset_id="yilunzhao/FinDVer",
    revision=_REV,
    split="test+testmini",
    question_key="statement",
    id_key="example_id",
    choices=lambda m: list(_CHOICES),
    label="label",
    context=_context,
    tail=_tail,
    load_records=_records,
    group_key="report",               # one filing prefill serves all its claims (~4.4 per filing)
    metadata_keys=("report", "statement", "document", "subset", "label", "example_id"),
    num_choices=2,
    examples=500,
))
