"""Free-text generation benches, scored after generation: QMSum (``qmsum_judge``), DevEval (``deveval``) and
BigCodeBench (``bcb``).

* QMSum (old ``gen_qmsum``): the Yale-LILY/QMSum release at commit 83d7768c1f2b (``qmsum/83d7768c1f2b/`` of the raw
  pin, every file checked against its ``manifest.json``). Eval = every TEST query (281, 35 meetings; no length rule:
  a transcript longer than a model's window is beyond it, ``kvt.evals.lengths``), in sha256("qmsum-v1" NUL id) order;
  ids ``<meeting>#g<i>`` / ``#s<i>``; ``doc`` = ``document:<meeting>``.
* DevEval / BCB (old ``gen_deveval`` / ``gen_bcb``): the FROZEN eval files ``deveval-eval-v2.json`` of the data pin
  ``eval-deveval-v2`` (loader v2, lily-merge 2026-10-23: the legacy selection WITHOUT its 28k Qwen3 length rule,
  ``kvt/evals/benches/deveval_build.py``; v1 = ``eval-raw/deveval/deveval-eval-v1.json``, legacy) and
  ``bcb/bcb-eval-v1.json`` (built once from the harness gold checks; the scorer harnesses stay as they were).
  The eval's templates must re-render their stored context / question byte for byte (a template edit that would
  change these prompts fails instead of silently drifting from the frozen set).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from kvt.evals.benches import sources
from kvt.evals.benches.core import BenchBase, Record, salted_sha

if TYPE_CHECKING:
    from kvt.config.schema import GlobalsConfig

__all__ = ["BcbBench", "DevEvalBench", "QmsumBench"]

QMSUM_DIR = "qmsum/83d7768c1f2b"
QMSUM_FILES_DIGEST = "97041251e44ffbc6945786e2de48cd22bb3dd0b8ea591ed8d015fa199117634c"
QMSUM_QUERIES_TEST = 281


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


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

    def _load_eval(self, rules: GlobalsConfig) -> list[Record]:
        recs, transcripts = [], {}
        for name, rec in self._meetings("test"):
            transcripts[name] = "\n".join(f"{u['speaker']}: {u['content']}" for u in rec["meeting_transcripts"])
            for kind, tag in (("general", "g"), ("specific", "s")):
                for i, q in enumerate(rec[f"{kind}_query_list"]):
                    recs.append(Record(id=f"{name}#{tag}{i}", doc=f"document:{name}",
                                       fields={"transcript": transcripts[name], "query": q["query"].strip()},
                                       gold=str(q["answer"]), meta={"meeting": name, "kind": kind}))
        if len(recs) != QMSUM_QUERIES_TEST:
            raise RuntimeError(f"QMSum test: {len(recs)} queries, expected {QMSUM_QUERIES_TEST}")
        return sorted(recs, key=lambda r: salted_sha("qmsum-v1", r.id))


def _frozen_records(rel: str, fields_of: Callable[[Mapping[str, Any]], dict[str, str]], pin: str = sources.RAW_PIN
                    ) -> list[Record]:
    out = []
    for r in sources.raw_json(rel, pin)["items"]:
        meta = r.get("meta", {})
        out.append(Record(id=r["id"], fields=fields_of(r), doc=f"document:{meta['document']}",
                          meta={k: str(v) for k, v in meta.items() if isinstance(v, (str, int, float))},
                          frozen=(r["context"], r["question"])))
    return out


@dataclass
class DevEvalBench(BenchBase):
    def _load_eval(self, rules: GlobalsConfig) -> list[Record]:
        def fields(r: Mapping[str, Any]) -> dict[str, str]:
            name = r["meta"]["name"]
            head = f"Please complete the {name} function based on the code above.\n\n"
            if not r["question"].startswith(head):
                raise ValueError(f"deveval item {r['id']}: question does not open with the local-completion head")
            return {"code_above": r["context"], "name": name, "completion": r["question"][len(head):]}

        from kvt.evals.benches.deveval_build import EVAL_FILE, EVAL_PIN

        return _frozen_records(EVAL_FILE, fields, EVAL_PIN)


@dataclass
class BcbBench(BenchBase):
    def _load_eval(self, rules: GlobalsConfig) -> list[Record]:
        open_, close = "```python\n", "\n```"

        def fields(r: Mapping[str, Any]) -> dict[str, str]:
            c = r["context"]
            if not (c.startswith(open_) and c.endswith(close)):
                raise ValueError(f"bcb item {r['id']}: context is not one fenced python block")
            return {"complete_prompt": c[len(open_):-len(close)]}

        return _frozen_records("bcb/bcb-eval-v1.json", fields)
