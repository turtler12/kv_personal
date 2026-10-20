"""Pinned prompt sets (``generic-selfstudy-v1``): the stage-2 self-study prompts with their per-row thinking flags.

A prompt set is the data pin ``data/<name>/`` (hot disk): ``MANIFEST.json`` listing exactly one ``.jsonl`` file (size +
sha256 checked on load) whose rows are ``{"id", "context", "instruction", "thinking", "family"}`` in canonical order
(SCHEMAS.md section 13; the old ``generic-selfstudy-v1.jsonl`` rows re-expressed: ``context`` = the chunk, right-stripped,
``instruction`` = the filled template, "" for the chat family). A row's user turn is ``context + "\\n\\n" +
instruction`` (the context alone without an instruction; ``kvt.gen.answers.user_content``), encoded in one piece after
the decoding model's chat head (``kvt.models.chat.user_ids``), which reproduces the old Qwen3 ``prefix`` ids.

``PromptSet.sha`` is the CONTENT hash ``h16([[id, context, instruction, thinking, family], ...])`` in row order, so a
re-serialised file with the same rows keeps every answers_key; the file sha256 is checked against the manifest.
Split rule of a ``SelfStudyData`` recipe: held-out = the first ``n_heldout`` rows, train = the next ``n_train``.
"""

from __future__ import annotations

import json

from kvt import paths
from kvt.config.keys import h16
from kvt.data.base import PromptRow, PromptSet
from kvt.store.atomic import read_bytes, read_json, sha256_file

__all__ = ["load_prompt_set", "prompt_sha", "split_rows"]

_FIELDS = frozenset({"id", "context", "instruction", "thinking", "family"})


def prompt_sha(rows: tuple[PromptRow, ...]) -> str:
    """The content hash of a prompt set (module docstring)."""
    return h16([[r.id, r.context, r.instruction, r.thinking, r.family] for r in rows])


def _row(d: object, where: str) -> PromptRow:
    if not isinstance(d, dict) or not _FIELDS <= set(d):
        raise ValueError(f"{where}: a prompt row needs {sorted(_FIELDS)}")
    if not isinstance(d["thinking"], bool):
        raise ValueError(f"{where}: thinking must be a bool, got {d['thinking']!r}")
    for k in ("id", "context", "instruction", "family"):
        if not isinstance(d[k], str):
            raise ValueError(f"{where}: {k} must be a string")
    if not d["context"]:
        raise ValueError(f"{where}: empty context")
    return PromptRow(id=d["id"], context=d["context"], instruction=d["instruction"], thinking=d["thinking"],
                     family=d["family"])


def load_prompt_set(name: str) -> PromptSet:
    """The pinned prompt set ``name`` (module docstring): manifest sha / size checked, rows validated, ids unique."""
    man = read_json(paths.hot(paths.data_manifest_rel(name)))
    if not isinstance(man, dict) or man.get("pin") != name:
        raise ValueError(f"data/{name}/MANIFEST.json: not the manifest of prompt set {name!r}")
    files = [f for f in man.get("files", []) if str(f.get("path", "")).endswith(".jsonl")]
    if len(files) != 1:
        raise ValueError(f"prompt set {name!r}: the manifest must list exactly one .jsonl file, got {files}")
    path = paths.hot(paths.data_rel(name)) / files[0]["path"]
    if sha256_file(path) != files[0]["sha256"] or path.stat().st_size != int(files[0]["size"]):
        raise ValueError(f"{path}: sha256 / size do not match the pin manifest")
    lines = [x for x in bytes(read_bytes(path)).split(b"\n") if x.strip()]
    rows = tuple(_row(json.loads(x), f"{path}:{i + 1}") for i, x in enumerate(lines))
    ids = [r.id for r in rows]
    if len(set(ids)) != len(ids):
        raise ValueError(f"prompt set {name!r}: duplicate row ids")
    return PromptSet(name=name, sha=prompt_sha(rows), rows=rows)


def split_rows(prompts: PromptSet, *, n_train: int, n_heldout: int) -> tuple[tuple[PromptRow, ...],
                                                                             tuple[PromptRow, ...]]:
    """(train rows, held-out rows): held-out = the first ``n_heldout`` rows, train = the next ``n_train``."""
    if n_heldout + n_train > len(prompts.rows):
        raise ValueError(f"prompt set {prompts.name}: {len(prompts.rows)} rows < {n_heldout} held-out + {n_train} train")
    return prompts.rows[n_heldout: n_heldout + n_train], prompts.rows[:n_heldout]
