"""QMSum key-fact recall (old ``tools/qmsum_score.py judge``): the share of the reference's frozen key facts that the
pinned judge (endpoint ``qmsum-judge-gemini-2.5-flash`` of ``configs/openrouter.toml``, called through
``kvt.gen.openrouter.OpenRouterClient``: provider pinned, no fallbacks, the shared rate limiter) finds stated in or
clearly implied by the answer; plus ROUGE-L (stemmed) and the answer length in words, recorded in ``detail``.

* The answer = :meth:`Reply.text` with surrounding whitespace stripped (old ``answer_text``).
* ``looped`` / ``out_of_budget`` rows, rows with no answer (an unclosed think block under ``score_after_think``) and
  empty answers score 0 without a judge call (``zero_reason``).
* Key facts: the frozen extraction ``keyfacts_gemini-2.5-flash.json`` of the ``qmsum-keyfacts`` data pin (2-8 facts per
  eval reference; built once by the old ``facts`` command and never rebuilt here).
* A judge reply counts only with finish ``stop`` and exactly one JSON list of fact numbers in 1..n (a ```json fence
  is allowed); otherwise it is re-asked (up to ``attempts``, exponential backoff + jitter). A row whose judgment
  is still missing is NOT written: it stays pending (the plot shows the arm as pending) and the next run re-asks.
* Paid calls: the runner's ``--plan`` refuses this scorer unless ``PipelineConfig.allow_paid``. The served dated slug /
  provider is recorded per row (``detail.served``) and must stay equal to the first one recorded in the file
  (``ServedDrift`` otherwise).
* Settings (``[scorers.qmsum_judge]``, recorded in the score header): ``max_tokens`` judge tokens (reasoning
  included; old 4096), ``attempts`` (old 6), ``sampling = "provider_default"`` (the only rule: no sampling parameters
  and no seed are sent, as the old judge did). Constant (a change is a new scorer version): :data:`SUPPORT_PROMPT`
  (verbatim; its sha is recorded on every judged row as ``detail.prompt_sha``). Parallel requests = the endpoint's
  ``workers`` (rate mechanics).
"""

from __future__ import annotations

import hashlib
import json
import logging
import random
import re
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path
from typing import Any

from kvt import paths
from kvt.evals.base import BenchItem, ResultRow, ScoreRow
from kvt.scoring.base import SCORERS, register_scorer, score_file_name
from kvt.scoring.common import Reply, gen_outcome, score_row

NAME = "qmsum_judge"
VERSION = SCORERS[NAME].version
ENDPOINT = SCORERS[NAME].endpoint
KEYFACTS_PIN = "qmsum-keyfacts"
KEYFACTS_FILE = "keyfacts_gemini-2.5-flash.json"
# the pilot's judge prompt (old tools/gen_pilot.py JUDGE_API_SUPPORT), verbatim
SUPPORT_PROMPT = ("Below are numbered facts and a summary. For each fact, decide whether it is stated in, or clearly "
                  "implied by, the summary. Reply with JSON only: a list of the numbers of the supported facts, e.g. "
                  "[1, 3]. Reply [] if none.\n\nFacts:\n{facts}\n\nSummary:\n{summary}")

log = logging.getLogger(__name__)


def harness_lock(harness: Path | None) -> None:
    return None


# ------------------------------------------------------------------------------------------------- pure parts
def parse_support(text: str | None, n_facts: int) -> list[int] | None:
    """Supported fact numbers of a judge reply: exactly one JSON list of integers in 1..n_facts (a ```json fence is
    allowed). None = missing (empty, no list, several lists, numbers out of range)."""
    if text is None:
        return None
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip()).strip()
    lists = re.findall(r"\[[^\[\]]*\]", t)
    if len(lists) != 1:
        return None
    try:
        vals = json.loads(lists[0])
    except json.JSONDecodeError:
        return None
    if not isinstance(vals, list) or not all(isinstance(v, int) and not isinstance(v, bool) for v in vals):
        return None
    if any(v < 1 or v > n_facts for v in vals):
        return None
    return sorted(set(vals))


def words(text: str) -> int:
    return len(text.split())


@lru_cache(maxsize=1)
def _rouge() -> Any:
    from rouge_score import rouge_scorer

    return rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)


def rouge_l(reference: str, text: str) -> float:
    """ROUGE-L F-measure, stemmed (rouge-score; the pilot's setting)."""
    return float(_rouge().score(reference, text)["rougeL"].fmeasure)


def support_prompt(facts: Sequence[str], summary: str) -> str:
    return SUPPORT_PROMPT.format(facts="\n".join(f"{n + 1}. {x}" for n, x in enumerate(facts)), summary=summary)


PROMPT_SHA = hashlib.sha256(SUPPORT_PROMPT.encode("utf-8")).hexdigest()[:16]


@lru_cache(maxsize=4)
def _load_keyfacts(path: str) -> tuple[dict[str, list[str]], str]:
    data = Path(path).read_bytes()
    return json.loads(data)["facts"], hashlib.sha256(data).hexdigest()


def keyfacts(path: Path | None = None) -> tuple[dict[str, list[str]], str]:
    """(item id -> key facts, sha256 of the file) of the frozen key-fact file."""
    p = path or paths.hot(paths.data_rel(KEYFACTS_PIN)) / KEYFACTS_FILE
    if not p.exists():
        raise FileNotFoundError(f"{p} missing: data pin {KEYFACTS_PIN!r} lacks {KEYFACTS_FILE}")
    return _load_keyfacts(str(p))


# ------------------------------------------------------------------------------------------------- judge
class Judge:
    """The pinned judge endpoint: ``ask(prompt) -> (supported numbers | None, info)``. ``client`` = an
    ``OpenRouterClient`` of the endpoint (built from ``configs/openrouter.toml`` when None)."""

    def __init__(self, client: Any = None, *, max_tokens: int, attempts: int,
                 sleep: Callable[[float], None] = time.sleep, probe: bool = True) -> None:
        if client is None:
            from kvt.config.load import load_endpoints
            from kvt.gen.openrouter import OpenRouterClient

            client = OpenRouterClient(load_endpoints()[str(ENDPOINT)])
            if probe:                 # skipped once the file pins the served endpoint (every row checks drift)
                client.probe()
        self.client = client
        self.max_tokens, self.attempts, self.sleep = max_tokens, attempts, sleep
        self.served: dict[str, str] | None = None

    def body(self, prompt: str) -> dict[str, Any]:
        b = self.client.body([{"role": "user", "content": prompt}], max_tokens=self.max_tokens, sampling=None, seed=0,
                             thinking=True)
        b.pop("seed", None)           # provider_default: the judge never sent a seed
        return b

    def ask(self, prompt: str, n_facts: int) -> tuple[list[int] | None, dict[str, Any]]:
        info: dict[str, Any] = {"attempts": 0, "finish_reason": None, "error": None}
        body = self.body(prompt)
        for a in range(self.attempts):
            info["attempts"] = a + 1
            reply = self.client.ask(body, attempts=1)
            info.update(finish_reason=reply.finish, error=reply.error,
                        served={"slug": reply.model, "provider": reply.provider,
                                "quantization": self.client.endpoint.quantization})
            if reply.error is None and reply.finish == "stop" and reply.content.strip():
                sup = parse_support(reply.content, n_facts)
                if sup is not None:
                    info["error"] = None
                    return sup, info
                info["error"] = "unparsable reply"
            elif info["error"] is None:
                info["error"] = f"finish_reason {reply.finish!r}, content {'empty' if not reply.content else 'set'}"
            if a + 1 < self.attempts:
                self.sleep(min(60.0, 2.0 ** a) * (1 + 0.25 * random.random()))
        return None, info


def _check_served(pin: dict[str, str] | None, served: Mapping[str, str]) -> dict[str, str]:
    from kvt.gen.openrouter import check_served

    if pin is None:
        return {k: str(served[k]) for k in ("slug", "provider", "quantization")}
    check_served(pin, served)
    return pin


# ------------------------------------------------------------------------------------------------- scorer
@register_scorer(NAME)
def score(rows: Sequence[ResultRow], items: Mapping[str, BenchItem], *, harness: Path | None, reply: Reply,
          max_tokens: int, attempts: int, sampling: str, client: Any = None, keyfacts_path: Path | None = None,
          served_pin: Mapping[str, str] | None = None, sleep: Callable[[float], None] = time.sleep
          ) -> Iterator[ScoreRow]:
    """``max_tokens`` / ``attempts`` / ``sampling`` = the settings (module doc); ``client`` = the judge's
    ``OpenRouterClient`` (tests: a fake with ``body`` / ``ask`` / ``endpoint``); ``served_pin`` = the served endpoint
    recorded by the file's first judged row (None: pinned by this run's first); ``sleep`` = the retry backoff's
    sleep."""
    if sampling != "provider_default":
        raise ValueError(f"qmsum judge: sampling {sampling!r} is not implemented (provider_default only)")
    facts, kf_sha = keyfacts(keyfacts_path)
    name = score_file_name(NAME)
    base = {"judge": ENDPOINT, "keyfacts_sha256": kf_sha, "prompt_sha": PROMPT_SHA}
    judged: list[tuple[ResultRow, str, dict[str, Any]]] = []
    for r in rows:
        item = items[r.id]
        if r.id not in facts:
            raise KeyError(f"{r.id}: no frozen key facts")
        kind = gen_outcome(r)
        cut = reply.text(r)
        if kind is None and cut is None:
            kind = "no_answer"
        text = (cut or "").strip()
        detail = {**base, "words": words(text), "rougeL": rouge_l(item.gold, text) if text else 0.0,
                  "n_facts": len(facts[r.id])}
        if kind is not None or not text:
            yield score_row(r, name, correct=None, score=0.0, harness_lock=None,
                            detail={**detail, "supported": [], "judged": False, "zero_reason": kind or "empty"})
            continue
        judged.append((r, text, detail))
    if not judged:
        return
    judge = Judge(client, max_tokens=max_tokens, attempts=attempts, sleep=sleep, probe=not served_pin)
    pin = dict(served_pin) if served_pin else None
    with ThreadPoolExecutor(max_workers=judge.client.endpoint.workers) as pool:
        futs = {pool.submit(judge.ask, support_prompt(facts[r.id], text), len(facts[r.id])): (r, detail)
                for r, text, detail in judged}
        try:
            for fut in as_completed(futs):
                r, detail = futs[fut]
                sup, info = fut.result()
                if sup is None:
                    log.warning("qmsum judge: %s missing (%s); left pending", r.id, info.get("error"))
                    continue
                pin = _check_served(pin, info["served"])
                n = len(facts[r.id])
                yield score_row(r, name, correct=None, score=len(sup) / n, harness_lock=None,
                                detail={**detail, "supported": sup, "judged": True, "served": info["served"],
                                        "finish_reason": info["finish_reason"], "attempts": info["attempts"]})
        except BaseException:
            for f in futs:
                f.cancel()
            raise
