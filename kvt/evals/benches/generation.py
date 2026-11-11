"""Free-text generation benches scored after generation: QMSum (``qmsum_judge``; every TEST query of the pinned
release), DevEval (``deveval``; frozen eval files of pin ``eval-deveval-v2``) and BigCodeBench (``bcb``). Templates
must re-render the frozen context / question byte for byte, so a template edit fails instead of drifting."""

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

__all__ = ["BcbBench", "CodeGenBench", "CowTextBench", "DevEvalBench", "QmsumBench"]

QMSUM_DIR = "qmsum/83d7768c1f2b"
QMSUM_FILES_DIGEST = "97041251e44ffbc6945786e2de48cd22bb3dd0b8ea591ed8d015fa199117634c"
QMSUM_QUERIES_TEST = 281
HUMANEVAL_REVISION = "7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544"
MBPP_REVISION = "4bb6404fdc6cacfda99d4ac4205087b89d32030c"
HUMANEVAL_TASKS = 164
MBPP_TASKS = 257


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


@dataclass
class CowTextBench(BenchBase):
    """Text proxy for CoW-Bench records, not the official generated-media CoW-Bench evaluation."""

    def _load_eval(self, rules: GlobalsConfig) -> list[Record]:
        data = sources.raw_json("cowtext/cowtext-eval-v1.json")
        rows = data.get("items") if isinstance(data, dict) else data
        if not isinstance(rows, list):
            raise ValueError("cowtext frozen JSON must be a list or an object with an items list")
        required = ("category", "inputText", "inputImageDesc", "outputExpect")
        out = []
        for index, row in enumerate(rows):
            if not isinstance(row, dict) or set(row) != set(required):
                raise ValueError(f"cowtext row {index}: expected exactly {required}")
            if not all(isinstance(row[key], str) for key in required):
                raise ValueError(f"cowtext row {index}: fields must be strings")
            values = {key: row[key].strip() for key in required}
            if any(not values[key] for key in required):
                raise ValueError(f"cowtext row {index}: fields must be non-empty strings")
            digest = _sha(json.dumps(values, sort_keys=True, separators=(",", ":")).encode())[:16]
            category = values["category"]
            out.append(Record(id=f"cowtext:{index:04d}:{digest}", doc=f"category:{category}",
                              fields=values, gold=values["outputExpect"],
                              meta={"category": category, "proxy": "text-not-official-media-cow-bench"}))
        return out


@dataclass
class CodeGenBench(BenchBase):
    """HumanEval or sanitized MBPP from immutable Hugging Face dataset revisions."""

    def _load_eval(self, rules: GlobalsConfig) -> list[Record]:
        if self.name == "humaneval":
            rows = sources.hf_dataset("openai/openai_humaneval", name="openai_humaneval", split="test",
                                      revision=HUMANEVAL_REVISION)
            expected, salt = HUMANEVAL_TASKS, "humaneval-v1"
            records = [Record(id=str(r["task_id"]), fields={"prompt": str(r["prompt"])},
                              gold=json.dumps({"kind": "humaneval", "prompt": str(r["prompt"]),
                                               "test": str(r["test"]), "entry_point": str(r["entry_point"])},
                                              sort_keys=True),
                              meta={"dataset": "openai/openai_humaneval", "revision": HUMANEVAL_REVISION})
                       for r in rows]
        elif self.name == "mbpp":
            rows = sources.hf_dataset("google-research-datasets/mbpp", name="sanitized", split="test",
                                      revision=MBPP_REVISION)
            expected, salt = MBPP_TASKS, "mbpp-sanitized-v1"
            records = [Record(id=f"MBPP/{r['task_id']}", fields={"prompt": str(r["prompt"]),
                                                                  "tests": "\n".join(map(str, r["test_list"]))},
                              gold=json.dumps({"kind": "mbpp", "test_imports": list(r["test_imports"]),
                                               "test_list": list(r["test_list"])}, sort_keys=True),
                              meta={"dataset": "google-research-datasets/mbpp", "revision": MBPP_REVISION})
                       for r in rows]
        else:
            raise ValueError(f"unsupported code-generation bench {self.name!r}")
        if len(records) != expected or len({r.id for r in records}) != expected:
            raise RuntimeError(f"{self.name}: {len(records)} rows, expected {expected} unique rows")
        return sorted(records, key=lambda r: salted_sha(salt, r.id))
