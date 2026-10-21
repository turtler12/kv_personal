"""Helpers shared by tests/evals (a uniquely named module: test dirs share sys.path)."""

from __future__ import annotations

import pytest


def tokenizer(name: str):
    from huggingface_hub import constants

    from kvt.config.load import load_model
    from kvt.models import registry

    try:
        return registry.load_tokenizer(load_model(name), cache_dir=constants.HF_HUB_CACHE, local_files_only=True)
    except OSError:
        pytest.skip(f"tokenizer files of {name} are not in the local HF cache")


# ------------------------------------------------------------------------------------------------- toy pieces
import re  # noqa: E402
from collections.abc import Callable, Iterable, Mapping, Sequence  # noqa: E402
from dataclasses import dataclass, field, replace  # noqa: E402

import torch  # noqa: E402

from kvt.config.load import load_globals  # noqa: E402
from kvt.config.schema import EvalSpec, PromptTemplate  # noqa: E402
from kvt.evals.base import BenchItem  # noqa: E402
from kvt.evals.benches.core import BenchBase  # noqa: E402
from kvt.gen.base import GenRequest, GenResult  # noqa: E402
from kvt.maps.artifact import SlotLayerMap, SlotMap  # noqa: E402
from tests.fakes.fake_adapter import FakeTokenizer  # noqa: E402

TEMPLATES = PromptTemplate(context="", question="Q: {q}", answer_cue="\nAnswer:", option_line="\n{letter}. {option}",
                           letters="ABCDEFGHIJ", continuation=" {option}",
                           chat_instruction='\n\nThink it through, then answer "Answer: X".',
                           strip_before_instruction=True, qonly_context="(document omitted)\n\n", chat_joiner="\n\n",
                           short_fallback="Question: ", answer_pattern=r"Answer:\s*\**\s*\(?([A-J])\b",
                           boxed_fallback=True)
RULES = load_globals()


def rules_with(**evals):  # noqa: ANN003, ANN201
    """The real globals with ``[evals]`` fields replaced (e.g. a small context cap)."""
    return replace(RULES, evals=replace(RULES.evals, **evals))


class ChatTok(FakeTokenizer):
    """FakeTokenizer that also knows the Qwen3 stop tokens and the reasoning markers (single added ids) so chat stop
    ids resolve and ``ChatFormat.bind`` / ``think_stats`` work."""

    extra = {"<|im_end|>": 2, "<|endoftext|>": 0, "<s>": 1, "<think>": 59, "</think>": 60}
    added_tokens_decoder = {59: "<think>", 60: "</think>"}

    def encode(self, text, add_special_tokens=False):  # noqa: ANN001, ANN201
        out: list[int] = []
        for piece in re.split("(</?think>)", text):
            out += [self.extra[piece]] if piece in ("<think>", "</think>") else super().encode(piece, add_special_tokens)
        return out

    def convert_tokens_to_ids(self, tokens):  # noqa: ANN001, ANN201
        if isinstance(tokens, str) and tokens in self.extra:
            return self.extra[tokens]
        return super().convert_tokens_to_ids(tokens)


@dataclass
class FakeBench(BenchBase):
    """An in-memory bench: ``eval_items`` / ``tasks`` given as rendered items (no loader, no templates)."""

    eval_items: list[BenchItem] = field(default_factory=list)
    tasks: dict[str, list[BenchItem]] = field(default_factory=dict)

    def items(self, which, *, prompt, rules, filter_tok=None):  # noqa: ANN001, ANN201
        return list(self.eval_items) if which == "eval" else list(self.tasks[which])


def item(i: int, doc: str = "d0", gold: str = "B", context: str | None = None, n_opts: int = 3) -> BenchItem:
    return BenchItem(id=f"it{i}", doc=f"doc:{doc}", context=f"Document {doc} text.\n\n" if context is None else context,
                     question=f"Q: what is {i}?", options=tuple(f"option {k}" for k in range(n_opts)), gold=gold)


def make_spec(**kw) -> EvalSpec:  # noqa: ANN003
    """A fake eval: ``dataset`` (default ``fake_gen``) under ``thinking`` (bool, default True); its id is derived
    (``<dataset>@<on|off>``, ``<dataset>@traces`` for ``mode="traces"``)."""
    base = dict(dataset="fake_gen", bench="fakebench", mode="generate", format="chat", split="ctx",
                budget_first=16, budget_retry=48, sampling="think", order="bench", prompt=TEMPLATES, n=10,
                scorer="letter", score_after_think=False, input="short", label="Fake", chance=None, map_dtype="fp32",
                seed=0, task_splits=True, data=(), output="short")
    thinking = kw.pop("thinking", True)
    base.update(kw)
    base["think"] = "on" if thinking else "off"
    base["id"] = f"{base['dataset']}@{'traces' if base['mode'] == 'traces' else base['think']}"
    return EvalSpec(**base)


@dataclass
class Scripted:
    """A Generator returning scripted rows: ``script(req) -> (ids, text, finish)``; records every request and runs the
    follow-ups the sink returns (after the requests already queued)."""

    script: Callable[[GenRequest], tuple[Sequence[int], str, str]]
    served: Mapping[str, str] = field(default_factory=lambda: {"revision": "r", "gpu": "cpu", "tf": "5", "torch": "2"})
    calls: list[GenRequest] = field(default_factory=list)
    backend: object = None

    def run(self, reqs: Iterable[GenRequest], sink, *, done):  # noqa: ANN001, ANN201
        queue = [r for r in reqs if r.row_id not in done]
        while queue:
            r = queue.pop(0)
            self.calls.append(r)
            ids, text, finish = self.script(r)
            more = sink(GenResult(row_id=r.row_id, ids=tuple(ids), text=text, finish=finish,  # type: ignore[arg-type]
                                  prompt_tokens=len(r.prompt_ids), prompt_tokens_local=len(r.prompt_ids),
                                  gen_tokens=len(ids), served=dict(self.served)))
            queue += [m for m in more or () if m.row_id not in done]

    def close(self) -> None:
        pass


def identity_map(a) -> SlotMap:
    layers = [SlotLayerMap(target_layer=t, target_slot=s.name, inputs=((t, s.name),), heads=s.heads,
                           W=torch.eye(s.width), x_mean=None, y_mean=None)
              for s in a.cache.slots for t in s.layers]
    ident = a.spec.identity()
    return SlotMap(source=ident, receiver=ident, n_target_layers=a.cache.n_layers, layers=tuple(layers), meta={})


__all__ = ["RULES", "TEMPLATES", "ChatTok", "FakeBench", "Scripted", "identity_map", "item", "make_spec", "replace",
           "rules_with", "tokenizer"]
