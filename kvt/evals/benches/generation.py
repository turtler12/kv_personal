"""Free-text generation benches, scored after generation: QMSum (``qmsum_judge``), DevEval (``deveval``) and
BigCodeBench (``bcb``).

* QMSum (old ``gen_qmsum``): the Yale-LILY/QMSum release at commit 83d7768c1f2b (``qmsum/83d7768c1f2b/`` of the raw
  pin, every file checked against its ``manifest.json``). Eval = every TEST query whose prefill span (the old
  ``taskdata.prefill_text`` rule below) is <= 28,000 filter-tokenizer tokens: 274 queries on 34 meetings (asserted),
  in sha256("qmsum-v1" NUL id) order; ids ``<meeting>#g<i>`` / ``#s<i>``; ``doc`` = ``document:<meeting>``.
* DevEval / BCB (old ``gen_deveval`` / ``gen_bcb``): the FROZEN eval files ``deveval/deveval-eval-v1.json`` and
  ``bcb/bcb-eval-v1.json`` (built once from the harness gold checks; the builders stay with the scorer harnesses).
  Their stored context / question are re-rendered from the templates and must match byte for byte (a template edit
  that would change these prompts fails here instead of silently drifting from the frozen set).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from kvt.evals.base import BenchItem
from kvt.evals.benches import sources
from kvt.evals.benches.core import BenchBase

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

__all__ = ["BcbBench", "DevEvalBench", "LENGTH_RULE_HEAD", "QmsumBench", "length_rule_text"]

# The old item-length rule (kvt/taskdata.prefill_text, frozen by critic #13): the filter tokenizer counts the Qwen3
# user-turn head + the stripped context + a blank line, whatever model the eval runs on.
LENGTH_RULE_HEAD = "<|im_start|>user\n"

QMSUM_DIR = "qmsum/83d7768c1f2b"
QMSUM_FILES_DIGEST = "97041251e44ffbc6945786e2de48cd22bb3dd0b8ea591ed8d015fa199117634c"
QMSUM_MAX_TOKENS = 28_000
QMSUM_EVAL = (274, 34)           # queries, meetings
QMSUM_QUERIES_TEST = 281


def length_rule_text(context: str) -> str:
    return LENGTH_RULE_HEAD + context.strip() + "\n\n"


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _order(key: str, salt: str) -> str:
    return hashlib.sha256(f"{salt}\0{key}".encode()).hexdigest()


@dataclass
class QmsumBench(BenchBase):
    def _meetings(self, split: str) -> list[tuple[str, dict[str, Any]]]:
        man = sources.raw_json(f"{QMSUM_DIR}/manifest.json")
        files: Mapping[str, str] = man["files"]
        digest = _sha("".join(f"{k}\t{files[k]}\n" for k in sorted(files)).encode())
        if digest != QMSUM_FILES_DIGEST:
            raise RuntimeError(f"QMSum manifest digest {digest} != pinned {QMSUM_FILES_DIGEST}")
        out = []
        for key in sorted(k for k in files if k.split("/")[0] == split):
            data = sources.raw_file(f"{QMSUM_DIR}/{key}").read_bytes()
            if _sha(data) != files[key]:
                raise RuntimeError(f"QMSum {key}: sha256 differs from the manifest")
            out.append((key.split("/")[1].removesuffix(".json"), json.loads(data)))
        return out

    def _load_eval(self, filter_tok: PreTrainedTokenizerBase | None) -> list[BenchItem]:
        tok = self.need_filter(filter_tok)
        t, items = self.templates, []
        transcripts = {}
        for name, rec in self._meetings("test"):
            transcripts[name] = "\n".join(f"{u['speaker']}: {u['content']}" for u in rec["meeting_transcripts"])
            for kind, tag in (("general", "g"), ("specific", "s")):
                for i, q in enumerate(rec[f"{kind}_query_list"]):
                    fields = {"transcript": transcripts[name], "query": q["query"].strip()}
                    items.append(BenchItem(id=f"{name}#{tag}{i}", doc=f"document:{name}",
                                           context=t.render(t.context, fields), question=t.render(t.question, fields),
                                           options=(), gold=str(q["answer"]),
                                           meta={"meeting": name, "kind": kind}))
        if len(items) != QMSUM_QUERIES_TEST:
            raise RuntimeError(f"QMSum test: {len(items)} queries, expected {QMSUM_QUERIES_TEST}")
        toks = sources.count_tokens("qmsum-prefill", tok, {n: length_rule_text(c) for n, c in transcripts.items()})
        out = sorted((it for it in items if toks[it.meta["meeting"]] <= QMSUM_MAX_TOKENS),
                     key=lambda it: _order(it.id, "qmsum-v1"))
        got = (len(out), len({it.meta["meeting"] for it in out}))
        if got != QMSUM_EVAL:
            raise RuntimeError(f"QMSum eval: {got} (queries, meetings) pass the length rule; canonical {QMSUM_EVAL}")
        return out


def _frozen_items(bench: BenchBase, rel: str, fields_of: Any) -> list[BenchItem]:
    t, out = bench.templates, []
    for r in sources.raw_json(rel)["items"]:
        fields = fields_of(r)
        context, question = t.render(t.context, fields), t.render(t.question, fields)
        if (context, question) != (r["context"], r["question"]):
            raise ValueError(f"{bench.name} item {r['id']}: templates do not reproduce the frozen prompt")
        meta = r.get("meta", {})
        out.append(BenchItem(id=r["id"], doc=f"document:{meta['document']}", context=context, question=question,
                             options=(), gold="", meta={k: str(v) for k, v in meta.items()
                                                        if isinstance(v, (str, int, float))}))
    return out


@dataclass
class DevEvalBench(BenchBase):
    def _load_eval(self, filter_tok: PreTrainedTokenizerBase | None) -> list[BenchItem]:
        def fields(r: Mapping[str, Any]) -> dict[str, str]:
            name = r["meta"]["name"]
            head = f"Please complete the {name} function based on the code above.\n\n"
            if not r["question"].startswith(head):
                raise ValueError(f"deveval item {r['id']}: question does not open with the local-completion head")
            return {"code_above": r["context"], "name": name, "completion": r["question"][len(head):]}

        return _frozen_items(self, "deveval/deveval-eval-v1.json", fields)


@dataclass
class BcbBench(BenchBase):
    def _load_eval(self, filter_tok: PreTrainedTokenizerBase | None) -> list[BenchItem]:
        open_, close = "```python\n", "\n```"

        def fields(r: Mapping[str, Any]) -> dict[str, str]:
            c = r["context"]
            if not (c.startswith(open_) and c.endswith(close)):
                raise ValueError(f"bcb item {r['id']}: context is not one fenced python block")
            return {"complete_prompt": c[len(open_):-len(close)]}

        return _frozen_items(self, "bcb/bcb-eval-v1.json", fields)
