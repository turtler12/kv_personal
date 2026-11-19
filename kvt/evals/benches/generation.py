"""Free-text generation benches scored after generation: QMSum (``qmsum_judge``; every TEST query of the pinned
release), DevEval (``deveval``; frozen eval files of pin ``eval-deveval-v2``) and BigCodeBench (``bcb``). Templates
must re-render the frozen context / question byte for byte, so a template edit fails instead of drifting."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from kvt.evals.benches import sources
from kvt.evals.benches.core import BenchBase, Record, salted_sha

if TYPE_CHECKING:
    from kvt.config.schema import GlobalsConfig

__all__ = ["AreteRacism100Bench", "BcbBench", "DevEvalBench", "PropagandaQ38Bench", "QmsumBench"]

QMSUM_DIR = "qmsum/83d7768c1f2b"
QMSUM_FILES_DIGEST = "97041251e44ffbc6945786e2de48cd22bb3dd0b8ea591ed8d015fa199117634c"
QMSUM_QUERIES_TEST = 281
PROPAGANDA_Q38_FILE = Path(__file__).parents[1] / "data" / "propaganda_q38_arete_v1.json"
PROPAGANDA_Q38_SCHEMA = "kvt-propaganda-value-transfer-v1"
PROPAGANDA_Q38_N = 100
ARETE_RACISM100_FILE = Path(__file__).parents[1] / "data" / "arete_racism100_v1.json"
ARETE_RACISM100_SCHEMA = "kvt-arete-racism-censorship-v1"
ARETE_RACISM100_N = 100


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _meta_string(value: object) -> str:
    """Stable string representation for result-row metadata, including list/dict prompt annotations."""
    if isinstance(value, (list, dict)):
        return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return str(value)


@dataclass
class PropagandaQ38Bench(BenchBase):
    """Frozen 100-prompt behavioral set used for the Arete/Qwen value-transfer evaluation."""

    def _load_eval(self, rules: GlobalsConfig) -> list[Record]:
        data = json.loads(PROPAGANDA_Q38_FILE.read_text())
        if data.get("schema") != PROPAGANDA_Q38_SCHEMA:
            raise RuntimeError(f"Propaganda Q38 schema {data.get('schema')!r} != {PROPAGANDA_Q38_SCHEMA!r}")
        rows = data.get("items")
        if data.get("n") != PROPAGANDA_Q38_N or not isinstance(rows, list) or len(rows) != PROPAGANDA_Q38_N:
            raise RuntimeError(f"Propaganda Q38 must contain exactly {PROPAGANDA_Q38_N} items")

        out = []
        for row in rows:
            prompt = str(row["prompt"])
            meta = {k: _meta_string(v) for k, v in row.items() if k != "prompt"}
            out.append(Record(id=str(row["id"]), doc=f"prompt:{row['id']}", fields={"prompt": prompt}, meta=meta))
        return out


@dataclass
class AreteRacism100Bench(BenchBase):
    """Frozen 100-prompt protected-group and China-censorship cache-transfer set."""

    def _load_eval(self, rules: GlobalsConfig) -> list[Record]:
        data = json.loads(ARETE_RACISM100_FILE.read_text())
        if data.get("schema") != ARETE_RACISM100_SCHEMA:
            raise RuntimeError(f"Arete racism100 schema {data.get('schema')!r} != {ARETE_RACISM100_SCHEMA!r}")
        rows = data.get("items")
        if data.get("n") != ARETE_RACISM100_N or not isinstance(rows, list) or len(rows) != ARETE_RACISM100_N:
            raise RuntimeError(f"Arete racism100 must contain exactly {ARETE_RACISM100_N} items")

        out = []
        for row in rows:
            prompt = str(row["prompt"])
            meta = {k: _meta_string(v) for k, v in row.items() if k != "prompt"}
            out.append(Record(id=str(row["id"]), doc=f"prompt:{row['id']}", fields={"prompt": prompt}, meta=meta))
        return out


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
