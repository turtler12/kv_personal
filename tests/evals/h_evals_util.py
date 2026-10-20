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
from collections.abc import Callable, Iterable, Mapping, Sequence  # noqa: E402
from dataclasses import dataclass, field, replace  # noqa: E402

import torch  # noqa: E402

from kvt.config.schema import EvalSpec, Sampling  # noqa: E402
from kvt.evals.base import BenchItem  # noqa: E402
from kvt.evals.benches.core import BenchBase  # noqa: E402
from kvt.evals.benches.templates import Templates, version  # noqa: E402
from kvt.gen.base import GenRequest, GenResult  # noqa: E402
from kvt.maps.artifact import SlotLayerMap, SlotMap  # noqa: E402
from tests.fakes.fake_adapter import FakeTokenizer  # noqa: E402

TEMPLATES = Templates(context="", question="Q: {q}", answer_cue="\nAnswer:", option_line="\n{letter}. {option}",
                      letters="ABCDEFGHIJ", continuation=" {option}",
                      chat_instruction='\n\nThink it through, then answer "Answer: X".', strip_before_instruction=True,
                      qonly_context="(document omitted)\n\n")


class ChatTok(FakeTokenizer):
    """FakeTokenizer that also knows the Qwen3 stop tokens (single ids) so chat stop ids resolve."""

    extra = {"<|im_end|>": 2, "<|endoftext|>": 0, "<s>": 1}

    def convert_tokens_to_ids(self, tokens):  # noqa: ANN001, ANN201
        if isinstance(tokens, str) and tokens in self.extra:
            return self.extra[tokens]
        return super().convert_tokens_to_ids(tokens)


@dataclass
class FakeBench(BenchBase):
    """An in-memory bench: ``eval_items`` / ``tasks`` given, templates fixed (no TOML entry)."""

    eval_items: list[BenchItem] = field(default_factory=list)
    tasks: dict[str, list[BenchItem]] = field(default_factory=dict)
    fixed: Templates = TEMPLATES

    def __post_init__(self) -> None:
        self.templates = self.fixed
        self.version = version(self.fixed)

    def _load_eval(self, filter_tok):  # noqa: ANN001, ANN202
        return list(self.eval_items)

    def items(self, which, filter_tok=None):  # noqa: ANN001, ANN201
        if which == "eval":
            return super().items(which, filter_tok)
        return list(self.tasks[which])


def item(i: int, doc: str = "d0", gold: str = "B", context: str | None = None, n_opts: int = 3) -> BenchItem:
    return BenchItem(id=f"it{i}", doc=f"doc:{doc}", context=f"Document {doc} text.\n\n" if context is None else context,
                     question=f"Q: what is {i}?", options=tuple(f"option {k}" for k in range(n_opts)), gold=gold)


def make_spec(**kw) -> EvalSpec:  # noqa: ANN003
    base = dict(id="fake_gen", bench="fakebench", mode="generate", format="chat", split="ctx", thinking=True,
                budget_first=16, budget_retry=48, sampling=Sampling(temperature=0.6, top_p=0.95, top_k=20), n=10,
                screen_n=2, scorer="letter", score_after_think=False, group="g", label="Fake", chance=None,
                context_cap=200, map_dtype="fp32", seed=0, task_splits=True, filter_tokenizer="qwen3-1.7b")
    base.update(kw)
    return EvalSpec(**base)


@dataclass
class Scripted:
    """A Generator returning scripted rows: ``script(req) -> (ids, text, finish)``; records every request."""

    script: Callable[[GenRequest], tuple[Sequence[int], str, str]]
    served: Mapping[str, str] = field(default_factory=lambda: {"revision": "r", "gpu": "cpu", "tf": "5", "torch": "2"})
    calls: list[GenRequest] = field(default_factory=list)
    backend: object = None

    def run(self, reqs: Iterable[GenRequest], sink, *, done):  # noqa: ANN001, ANN201
        for r in reqs:
            if r.row_id in done:
                continue
            self.calls.append(r)
            ids, text, finish = self.script(r)
            sink(GenResult(row_id=r.row_id, ids=tuple(ids), text=text, finish=finish,  # type: ignore[arg-type]
                           prompt_tokens=len(r.prompt_ids), prompt_tokens_local=len(r.prompt_ids),
                           gen_tokens=len(ids), served=dict(self.served)))

    def close(self) -> None:
        pass


def identity_map(a) -> SlotMap:
    layers = [SlotLayerMap(target_layer=t, target_slot=s.name, inputs=((t, s.name),), heads=s.heads,
                           W=torch.eye(s.width), x_mean=None, y_mean=None)
              for s in a.cache.slots for t in s.layers]
    ident = a.spec.identity()
    return SlotMap(source=ident, receiver=ident, n_target_layers=a.cache.n_layers, layers=tuple(layers), meta={})


__all__ = ["TEMPLATES", "ChatTok", "FakeBench", "Scripted", "identity_map", "item", "make_spec", "replace",
           "tokenizer"]
