"""Stage-2 Example builders reproducing the old layouts by token id: selfstudy (``reasoning_corpus.distill_docs``
chat prompt layout + the stored receiver turn), traces (``reason_distill.build_docs`` context / question split, KL over
question + first trace_tokens of the trace; looped rows dropped, a missing trace is an error), corpus (doc prefix +
own continuation, prefix_mix, pair_shuffle). Owner: agent G (phase 2). STUB."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

from kvt.data.base import Doc, Example, PromptSet
from kvt.train.base import Stage2Data

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

    from kvt.config.schema import ContinuationConfig, CorpusData, EvalSpec, ModelSpec, SelfStudyData, TraceData
    from kvt.evals.base import BenchItem, ResultRow
    from kvt.gen.base import AnswerRow, AnswerSetHeader

_OWNER = "agent G: kvt/data/examples.py"


def selfstudy_examples(data: SelfStudyData, cont: ContinuationConfig, prompts: PromptSet,
                       header: AnswerSetHeader, answers: Mapping[str, AnswerRow], receiver: ModelSpec,
                       tok: PreTrainedTokenizerBase) -> Stage2Data:
    raise NotImplementedError(_OWNER)


def selfstudy_prompts(data: SelfStudyData, cont: ContinuationConfig, prompts: PromptSet, receiver: ModelSpec,
                      tok: PreTrainedTokenizerBase) -> tuple[tuple[Example, ...], tuple[Example, ...]]:
    """(train, held-out) prompt-only examples (``cont`` empty): what an answer set or a student rollout continues."""
    raise NotImplementedError(_OWNER)


def trace_examples(data: TraceData, spec: EvalSpec, items: Mapping[str, BenchItem], train_rows: Sequence[ResultRow],
                   val_rows: Sequence[ResultRow], receiver: ModelSpec, tok: PreTrainedTokenizerBase) -> Stage2Data:
    raise NotImplementedError(_OWNER)


def corpus_examples(data: CorpusData, cont: ContinuationConfig, train: Sequence[Doc],
                    heldout: Sequence[Doc]) -> Stage2Data:
    raise NotImplementedError(_OWNER)
