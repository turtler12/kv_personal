"""Prompt templates of the kept benches, read from ``configs/evals/prompts/templates.toml`` (DECISIONS #16: every
instruction an eval shows the model is visible in config). A bench renders its items' context / question bodies with
:meth:`Templates.render`; ``kvt/evals/protocol.py`` assembles the eval format (letters, option text, chat) from the
same object. The resolved table is hashed into the bench version (:func:`version`), so a template edit re-keys the
bench's results instead of silently mixing prompts.
"""

from __future__ import annotations

import tomllib
from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields
from functools import lru_cache
from pathlib import Path

from kvt import paths
from kvt.config.keys import h16

__all__ = ["Templates", "load_templates", "templates_path", "version"]

BASE_VERSION = "v1"   # bumped by hand when a loader's item set / record fields change


@dataclass(frozen=True)
class Templates:
    """One bench's resolved templates (field meanings: the TOML file's header)."""

    context: str
    question: str
    answer_cue: str
    option_line: str
    letters: str
    continuation: str
    chat_instruction: str
    strip_before_instruction: bool
    qonly_context: str

    def render(self, template: str, record: Mapping[str, object]) -> str:
        """``template`` filled from ``record`` (a missing field raises KeyError: templates and loaders must agree)."""
        return template.format_map(record)

    def option_list(self, options: tuple[str, ...]) -> str:
        """The lettered option lines (``option_line`` per option, letters in order)."""
        if len(options) > len(self.letters):
            raise ValueError(f"too many options to letter: {len(options)}")
        pairs = zip(self.letters, options, strict=False)
        return "".join(self.option_line.format(letter=letter, option=opt) for letter, opt in pairs)


def templates_path() -> Path:
    return paths.configs_dir() / "evals" / "prompts" / "templates.toml"


@lru_cache(maxsize=4)
def _table(path: Path) -> dict[str, dict[str, object]]:
    with open(path, "rb") as f:
        data = tomllib.load(f)
    if "defaults" not in data:
        raise ValueError(f"{path}: missing [defaults]")
    return data


def load_templates(bench: str, *, path: Path | None = None) -> Templates:
    """The resolved templates of ``bench`` ([defaults] overridden by the bench table; unknown keys refused)."""
    table = _table(path or templates_path())
    if bench not in table:
        raise KeyError(f"no prompt templates for bench {bench!r} in {path or templates_path()}")
    merged = {**table["defaults"], **table[bench]}
    names = {f.name for f in fields(Templates)}
    unknown = set(merged) - names
    missing = names - set(merged)
    if unknown or missing:
        raise ValueError(f"templates of {bench!r}: unknown {sorted(unknown)}, missing {sorted(missing)}")
    t = Templates(**merged)  # type: ignore[arg-type]
    for f in fields(Templates):
        want = bool if f.name == "strip_before_instruction" else str
        if not isinstance(getattr(t, f.name), want):
            raise ValueError(f"templates of {bench!r}: {f.name} must be {want.__name__}")
    return t


def version(t: Templates) -> str:
    """``v1+<8 hex>``: the loader version plus a digest of the resolved templates (enters ``result_key``)."""
    return f"{BASE_VERSION}+{h16(asdict(t))[:8]}"
