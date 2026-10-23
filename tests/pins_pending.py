"""Plans the data-tokenizer guard refuses until track C of lily-merge builds the per-pair pins (2026-10-23).

The Mistral, GLM and Qwen3.5 / Qwen3.8 pairs' ``[data].prompts`` is still the Qwen-counted ``generic-selfstudy-v1``
(decision 4: ``kvt.config.validate.check_data_tokenizers`` refuses it), so every repo pipeline with one of those jobs
(mistral*, glm, smoke: its Mistral smoke job, example: its GLM job) plans with an error. Each test that plans one is
marked :data:`PINS_PENDING` (strict: it fails as soon as the pins land, so track C removes the marks and this file)."""

from __future__ import annotations

import pytest

PINS_PENDING = pytest.mark.xfail(strict=True, reason="pins: track C (the data-tokenizer guard refuses the pair's "
                                                     "Qwen-counted generic-selfstudy-v1 until its own v2 set exists)")
PENDING_PIPELINES = frozenset({"mistral", "mistral-longctx", "glm", "smoke", "example"})


def pipeline_param(name: str, *rest: object):  # noqa: ANN201 - a pytest param
    """``name`` (+ the other parametrize values) as a param, xfail-marked when its plan waits for track C."""
    marks = [PINS_PENDING] if name in PENDING_PIPELINES else []
    return pytest.param(name, *rest, marks=marks)
