"""Prompt building per (EvalSpec, item, decoding model): the decoding model's chat format (``seq_prefix`` for raw
choice prompts), ctx / question split, thinking flag, ``filter_tokenizer`` length rules. Owner: agent H. STUB."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from kvt.config.schema import EvalSpec, ModelSpec
from kvt.evals.base import BenchItem

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

_OWNER = "agent H: kvt/evals/protocol.py"


@dataclass(frozen=True)
class Prompt:
    """``ids`` = the whole prompt; ``context_len`` = leading tokens of the context piece (the mapped prefix of ``ctx``
    arms; 0 without context); ``options`` = per-option continuation ids (choice ``option_nll``)."""

    ids: tuple[int, ...]
    context_len: int
    options: tuple[tuple[int, ...], ...]


def build_prompt(spec: EvalSpec, item: BenchItem, model: ModelSpec, tok: PreTrainedTokenizerBase, *,
                 qonly: bool) -> Prompt:
    raise NotImplementedError(_OWNER)
