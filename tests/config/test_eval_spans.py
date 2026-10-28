"""Every multiple-choice eval of the registry (``configs/evals``) keeps its options and chat instruction outside the
mapped span: built from a toy item, the prompt's first ``context_len`` tokens hold neither. An eval that maps its
options on purpose says so (``mapped_options = true``) and is listed here."""

from __future__ import annotations

import pytest

from kvt.config.load import load_evals
from kvt.config.schema import EvalSpec
from kvt.evals.base import BenchItem
from kvt.evals.protocol import build_prompt
from kvt.models.chat import encode
from tests.evals.h_evals_util import ChatTok
from tests.fakes.fake_adapter import FakeConfig, fake_spec

REGISTRY = load_evals()
MODEL = fake_spec(FakeConfig())
TOK = ChatTok(300)   # char-level, no two ASCII characters share an id
OPTIONS = ("Quokka juniper", "Wombat saffron", "Platypus nutmeg", "Echidna sorrel")
MAPS_OPTIONS = {"arc_chat@off", "arc_chat@on"}
"""Question + lettered options mapped (split question; docs/CANONICAL_RECIPE.md decision log)."""


def _choice_benches() -> set[str]:
    """Benches with answer options: any eval of theirs is a choice eval or letter-scored."""
    return {e.bench for e in REGISTRY.evals.values() if e.mode == "choice" or e.scorer == "letter"}


def _contains(seq: tuple[int, ...], part: list[int]) -> bool:
    return any(list(seq[i:i + len(part)]) == part for i in range(len(seq) - len(part) + 1))


def _mapped_parts(spec: EvalSpec) -> list[str]:
    """What of the options and the chat instruction lies inside ``spec``'s mapped span on a toy item."""
    item = BenchItem(id="x0", doc="doc:x", context="Some document about burrows.\n\n" if spec.split == "ctx" else "",
                     question="Question: which animal digs?", options=OPTIONS, gold="B")
    p = build_prompt(spec, item, MODEL, TOK, qonly=False)
    mapped = p.ids[:p.context_len]
    out = [o for o in OPTIONS if _contains(mapped, encode(TOK, o))]
    instruction = spec.prompt.chat_instruction.strip()
    if spec.format == "chat" and instruction and _contains(mapped, encode(TOK, instruction)):
        out.append("instruction")
    return out


CHOICE = sorted(e.id for e in REGISTRY.evals.values() if e.bench in _choice_benches())


def test_registry_has_choice_evals_and_the_listed_exceptions() -> None:
    assert len(CHOICE) > 10 and MAPS_OPTIONS <= set(CHOICE)
    assert {e.id for e in REGISTRY.evals.values() if e.mapped_options} == MAPS_OPTIONS


@pytest.mark.parametrize("eid", CHOICE)
def test_options_and_instruction_stay_outside_the_mapped_span(eid: str) -> None:
    spec = REGISTRY.evals[eid]
    inside = _mapped_parts(spec)
    if spec.mapped_options:
        assert set(OPTIONS) <= set(inside), f"{eid}: mapped_options = true, but its options are not mapped"
        assert "instruction" not in inside, f"{eid}: the chat instruction is mapped"
    else:
        assert not inside, (f"{eid} (split {spec.split}, format {spec.format}) maps {inside}; keep options and "
                            f"instruction native or mark the eval mapped_options = true (and log the decision)")


def test_the_check_sees_mapped_options() -> None:
    """The check itself: split question maps the options, split full maps a lettered prompt."""
    arc = REGISTRY.evals["arc_chat@off"]
    assert set(OPTIONS) <= set(_mapped_parts(arc)) and "instruction" not in _mapped_parts(arc)
    from dataclasses import replace

    letters = next(e for e in REGISTRY.evals.values() if e.mode == "choice" and e.format == "letters")
    assert not _mapped_parts(letters)
    assert set(OPTIONS) <= set(_mapped_parts(replace(letters, split="full", input="short")))
