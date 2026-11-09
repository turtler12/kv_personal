"""Gemini rubric scorer for CowText, a text proxy and not official generated-media CoW-Bench.

The judge compares a concise predicted visual state with the frozen expected text and returns exactly one fixed
rubric score: 0 (wrong/contradictory), 0.5 (partially correct), or 1 (substantively correct). Paid endpoint calls use
the same pinned Gemini 2.5 Flash OpenRouter endpoint and served-endpoint checks as ``qmsum_judge``.
"""

from __future__ import annotations

import hashlib
import logging
import random
import re
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from kvt.evals.base import BenchItem, ResultRow, ScoreRow
from kvt.scoring.base import SCORERS, register_scorer, score_file_name
from kvt.scoring.common import Reply, gen_outcome, score_row
from kvt.scoring.qmsum_judge import _check_served

NAME = "cowtext_judge"
VERSION = SCORERS[NAME].version
ENDPOINT = SCORERS[NAME].endpoint
RUBRIC_PROMPT = """You are grading CowText, a text-only proxy task, not official media CoW-Bench.
Compare the candidate final visual-state description with the expected description. Judge semantic content, not exact wording.
Use exactly this rubric:
- 1: substantively correct; all important final-state changes and relations match.
- 0.5: partially correct; the main outcome is present but an important detail is missing, vague, or mildly wrong.
- 0: wrong, contradictory, unrelated, or missing the main outcome.
Reply with only one token: 0, 0.5, or 1.

Task context:
{context}

Expected final visual state:
{expected}

Candidate final visual state:
{candidate}"""
PROMPT_SHA = hashlib.sha256(RUBRIC_PROMPT.encode()).hexdigest()[:16]

log = logging.getLogger(__name__)


def harness_lock(harness: Path | None) -> None:
    return None


def parse_grade(text: str | None) -> float | None:
    """Parse exactly one fixed-rubric grade, allowing only surrounding whitespace or a markdown fence."""
    if text is None:
        return None
    value = re.sub(r"^```(?:text)?\s*|\s*```$", "", text.strip()).strip()
    return {"0": 0.0, "0.5": 0.5, "1": 1.0}.get(value)


def judge_prompt(item: BenchItem, candidate: str) -> str:
    context = f"{item.context}\n{item.question}".strip()
    return RUBRIC_PROMPT.format(context=context, expected=item.gold, candidate=candidate)


class Judge:
    def __init__(self, client: Any = None, *, max_tokens: int, attempts: int,
                 sleep: Callable[[float], None] = time.sleep, probe: bool = True) -> None:
        if client is None:
            from kvt.config.load import load_endpoints
            from kvt.gen.openrouter import OpenRouterClient

            client = OpenRouterClient(load_endpoints()[str(ENDPOINT)])
            if probe:
                client.probe()
        self.client = client
        self.max_tokens, self.attempts, self.sleep = max_tokens, attempts, sleep

    def body(self, prompt: str) -> dict[str, Any]:
        body = self.client.body([{"role": "user", "content": prompt}], max_tokens=self.max_tokens, sampling=None,
                                seed=0, thinking=True)
        body.pop("seed", None)
        return body

    def ask(self, prompt: str) -> tuple[float | None, dict[str, Any]]:
        info: dict[str, Any] = {"attempts": 0, "finish_reason": None, "error": None}
        body = self.body(prompt)
        for attempt in range(self.attempts):
            info["attempts"] = attempt + 1
            reply = self.client.ask(body, attempts=1)
            info.update(finish_reason=reply.finish, error=reply.error,
                        served={"slug": reply.model, "provider": reply.provider,
                                "quantization": self.client.endpoint.quantization})
            if reply.error is None and reply.finish == "stop":
                grade = parse_grade(reply.content)
                if grade is not None:
                    info["error"] = None
                    return grade, info
                info["error"] = "unparsable reply"
            elif info["error"] is None:
                info["error"] = f"finish_reason {reply.finish!r}, content {'empty' if not reply.content else 'set'}"
            if attempt + 1 < self.attempts:
                self.sleep(min(60.0, 2.0 ** attempt) * (1 + 0.25 * random.random()))
        return None, info


@register_scorer(NAME)
def score(rows: Sequence[ResultRow], items: Mapping[str, BenchItem], *, harness: Path | None, reply: Reply,
          max_tokens: int, attempts: int, sampling: str, client: Any = None,
          served_pin: Mapping[str, str] | None = None, sleep: Callable[[float], None] = time.sleep
          ) -> Iterator[ScoreRow]:
    """Score CowText proxy answers. Missing judge replies remain pending for a later scoring run."""
    if sampling != "provider_default":
        raise ValueError(f"cowtext judge: sampling {sampling!r} is not implemented (provider_default only)")
    name = score_file_name(NAME)
    base = {"judge": ENDPOINT, "prompt_sha": PROMPT_SHA, "rubric": [0, 0.5, 1],
            "proxy": "text-not-official-media-cow-bench"}
    judged: list[tuple[ResultRow, BenchItem, str]] = []
    for row in rows:
        item = items[row.id]
        kind = gen_outcome(row)
        cut = reply.text(row)
        if kind is None and cut is None:
            kind = "no_answer"
        text = (cut or "").strip()
        if kind is not None or not text:
            yield score_row(row, name, correct=None, score=0.0, harness_lock=None,
                            detail={**base, "judged": False, "zero_reason": kind or "empty"})
            continue
        judged.append((row, item, text))
    if not judged:
        return

    judge = Judge(client, max_tokens=max_tokens, attempts=attempts, sleep=sleep, probe=not served_pin)
    pin = dict(served_pin) if served_pin else None
    with ThreadPoolExecutor(max_workers=judge.client.endpoint.workers) as pool:
        futures = {pool.submit(judge.ask, judge_prompt(item, text)): row for row, item, text in judged}
        try:
            for future in as_completed(futures):
                row = futures[future]
                grade, info = future.result()
                if grade is None:
                    log.warning("cowtext judge: %s missing (%s); left pending", row.id, info.get("error"))
                    continue
                pin = _check_served(pin, info["served"])
                yield score_row(row, name, correct=None, score=grade, harness_lock=None,
                                detail={**base, "judged": True, "served": info["served"],
                                        "finish_reason": info["finish_reason"], "attempts": info["attempts"]})
        except BaseException:
            for future in futures:
                future.cancel()
            raise
