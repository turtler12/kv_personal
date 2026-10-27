"""Task-specific STAGE-1 corpus (1013 sweep §3.2, §4.3 item 1): ``BaseFit.corpus = "task:<bench>"``.

Documents = the benchmark's task-training documents (``kvt.taskdata.task_documents(bench, "train")``: the prefill span
A prefills for a thinking-on item -- chat header + context + blank line), at their NATURAL length: no length filter,
no truncation (every document is <= 32,768 tokens by construction; a longer one is refused, never cut). They are taken
in doc_id order while the running token total stays within ``token_cap`` (the generic stage-1 token count, 200 x
32,768 = 6,553,600; no benchmark reaches it, so all training documents are used). The canonical k-selection /
held-out NRMSE documents are the benchmark's VAL documents (``task_documents(bench, "val")``) instead of FineWeb
docs. ``n_train`` / ``n_select`` must equal those counts (explicit: a changed task file is refused, not absorbed).

The DatasetPin's revision is the sha256 of the task file (``kvt.taskdata.task_digest``), so the store key (calib_key)
changes whenever the task data does.
"""

from __future__ import annotations

from typing import Any

from .registry import DatasetPin

PREFIX = "kvt-task/"
VERSION = "v1"


def is_task_corpus(corpus: str) -> bool:
    return corpus.startswith("task:")


def bench_of_corpus(corpus: str) -> str:
    return corpus.split(":", 1)[1]


def pin(bench: str) -> DatasetPin:
    from .taskdata import TASK_BENCHES, task_digest, task_file

    is_user = bench.startswith("user_") and task_file(bench).exists()
    if bench not in TASK_BENCHES and not is_user:
        raise ValueError(f"unknown task bench {bench!r}; one of {TASK_BENCHES}")
    return DatasetPin(dataset_id=f"{PREFIX}{bench}-{VERSION}", name=None, split="train", revision=task_digest(bench),
                      text_key="text", id_key="doc_id")


def is_task(dataset: DatasetPin) -> bool:
    return dataset.dataset_id.startswith(PREFIX)


def bench_of(dataset: DatasetPin) -> str:
    return dataset.dataset_id[len(PREFIX):].rsplit("-", 1)[0]


def documents(bench: str, split: str, tokenizer: Any, *, max_tokens: int, token_cap: int = 0
              ) -> tuple[list[list[int]], list[str], int]:
    """(token ids, doc ids, total tokens) of the split's documents in doc_id order: natural length, never truncated
    (a document over ``max_tokens`` is refused); with ``token_cap`` > 0, documents are taken while the running total
    stays <= token_cap."""
    from .taskdata import task_documents

    out, ids, total = [], [], 0
    for doc_id, text in task_documents(bench, split):
        toks = tokenizer.encode(text, add_special_tokens=False)
        if len(toks) > max_tokens:
            raise ValueError(f"task:{bench} {split} document {doc_id} has {len(toks)} tokens > {max_tokens} "
                             "(task documents are never truncated)")
        if token_cap and total + len(toks) > token_cap:
            break
        out.append(toks)
        ids.append(doc_id)
        total += len(toks)
    return out, ids, total


def select_tokens(spec: Any, tokenizer: Any) -> tuple[list[list[int]], list[list[int]]]:
    """kvt.calibration.select_calibration_tokens for a task pin: (train docs, val docs) -- see the module doc."""
    bench = bench_of(spec.dataset)
    if spec.chat_wrap or spec.draw_length or spec.extra_pool or spec.dedupe:
        raise ValueError(f"task:{bench}: chat_wrap / draw_length / extra_pool / dedupe do not apply to a task corpus")
    if spec.token_cap <= 0:
        raise ValueError(f"task:{bench}: an explicit token_cap is required")
    train, _ids, _tot = documents(bench, "train", tokenizer, max_tokens=spec.sequence_length,
                                  token_cap=spec.token_cap)
    val, _vids, _vt = documents(bench, "val", tokenizer, max_tokens=spec.sequence_length)
    if len(train) != spec.train_sequences or len(val) != spec.selection_prompts:
        raise ValueError(f"task:{bench}: the task file gives {len(train)} train docs (within the {spec.token_cap}-token "
                         f"cap) / {len(val)} val docs; the run config says {spec.train_sequences} / "
                         f"{spec.selection_prompts} (regenerate the config: python -m kvt.task_configs task {bench})")
    return train, val
