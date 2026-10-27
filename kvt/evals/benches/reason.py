"""Reasoning-over-context benches (LongReason, GSM-Infinite, DocMath-Eval CompLong): ``meta.bucket`` = the mapped
text's estimated tokens (chars / ``chars_per_token``) between ``bucket_edges``, the same for every pair. Each reads its own pin, built
by ``python -m kvt.evals.benches.reason build <bench>`` from pinned Hugging Face revisions."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

from kvt.evals.benches import sources
from kvt.evals.benches.core import BenchBase, Record, salted_sha

if TYPE_CHECKING:
    from kvt.config.schema import GlobalsConfig

__all__ = ["DOCMATH", "GSMINF", "LONGREASON", "DocMathBench", "GsmInfBench", "LongReasonBench", "build_pin",
           "length_bucket"]

# (repo, revision, files) fetched by the builders; a new revision is a new pin.
LONGREASON = ("lz1bytedance/LongReason", "2b080b67248d3faa575a143c2d300e6fa1bb21c9",
              ("data/8k-00000-of-00001.parquet", "data/32k-00000-of-00001.parquet",
               "data/128k-00000-of-00002.parquet", "data/128k-00001-of-00002.parquet"))
DOCMATH = ("yale-nlp/DocMath-Eval", "bd0380d2cd0b6fa260d37d2f65c40b92eceef43f",
           ("data/complong_testmini-00000-of-00001.parquet", "data/complong_test-00000-of-00001.parquet"))
GSMINF = {f"{d}_{n}": rev for d, n, rev in (
    ("medium", "16k", "8cb9273adcd16c648ce38de6e98dbe89b9c3cc55"),
    ("medium", "32k", "b1b853fa5105b4508151f41a730a86e54c552650"),
    ("medium", "64k", "44f92b0103cafb2b27572ed1d04fda5d2a200974"),
    ("hard", "16k", "5e15e6eb9b76b8642894210b677bbd79825e48d4"),
    ("hard", "32k", "d956d9c151f6ba0e0a27eed5061bab565e87ece1"),
    ("hard", "64k", "6947ea152353725bc4f99abeeed22bac1eda1cd7"))}
GSMINF_FILE = "gsminf/items.parquet"


def length_bucket(chars: int, lim: Mapping[str, object]) -> str:
    """The bucket of a mapped text of ``chars`` characters: estimated tokens (chars / ``chars_per_token``) against
    ``bucket_edges`` ("16384,65536" -> 0-16k / 16k-64k / 64k+)."""
    edges = [int(e) for e in str(lim["bucket_edges"]).split(",")]
    est = chars / float(lim["chars_per_token"])   # type: ignore[arg-type]
    k = sum(est >= e for e in edges)
    names = ["0", *(f"{e // 1024}k" for e in edges)]
    return f"{names[k]}+" if k == len(edges) else f"{names[k]}-{names[k + 1]}"


def _meta(text: str, lim: Mapping[str, object], **extra: str) -> dict[str, str]:
    est = int(len(text) / float(lim["chars_per_token"]))   # type: ignore[arg-type]
    return {"bucket": length_bucket(len(text), lim), "est_tokens": str(est), **extra}


def _pin_dir(repo: str, revision: str) -> str:
    return f"{repo.replace('/', '__')}/{revision[:12]}"


def _cells_round_robin(cells: dict[tuple[str, ...], list[Record]]) -> list[Record]:
    """Interleave the cells (sorted by key; each already in its own order): item 1 of every cell, then 2, ..."""
    lists = [cells[k] for k in sorted(cells)]
    depth = max(map(len, lists), default=0)
    return [v[r] for r in range(depth) for v in lists if r < len(v)]


@dataclass
class LongReasonBench(BenchBase):
    """LongReason: background = mapped text, final inquiry (question + lettered options) native; each base question at
    every split in ``splits``, base questions in salted order, so the buckets share their first ids."""

    def _load_eval(self, rules: GlobalsConfig) -> list[Record]:
        lim = self.limits(rules)
        pin, splits, salt = str(lim["pin"]), str(lim["splits"]).split(","), str(lim["salt"])
        repo, rev, files = LONGREASON
        by: dict[str, dict[str, dict]] = {s: {} for s in splits}
        for f in files:
            split = f.removeprefix("data/").split("-")[0]
            if split in by:
                for r in sources.parquet_rows(f"{_pin_dir(repo, rev)}/{f}", pin,
                                              ("example_idx", "background", "final_inquiry", "answer")):
                    by[split][r["example_idx"]] = r
        ids = set(by[splits[0]])
        if any(set(v) != ids for v in by.values()):
            raise ValueError(f"LongReason: splits {splits} differ in their base questions")
        out = []
        for idx in sorted(ids, key=lambda i: salted_sha(salt, i)):
            golds = {by[s][idx]["answer"].strip() for s in splits}
            if len(golds) != 1 or not re.fullmatch(r"[A-E]", next(iter(golds))):
                raise ValueError(f"LongReason {idx}: answers {golds} (one letter A-E across splits expected)")
            gold = golds.pop()
            for s in splits:
                r = by[s][idx]
                out.append(Record(id=f"{s}:{idx}", doc=f"question:{idx}",
                                  fields={"background": r["background"], "final_inquiry": r["final_inquiry"]},
                                  gold=gold, meta=_meta(r["background"], lim, split=s)))
        return out


@dataclass
class GsmInfBench(BenchBase):
    """GSM-Infinite (realistic medium / hard): problem = mapped text, question + the official instruction native;
    cells (nominal length, subset, op) interleaved, each in salted order (the pin's order)."""

    def _load_eval(self, rules: GlobalsConfig) -> list[Record]:
        lim = self.limits(rules)
        cells: dict[tuple[str, ...], list[Record]] = {}
        for r in sources.parquet_rows(GSMINF_FILE, str(lim["pin"])):
            op = f"{int(r['op']):02d}"
            content = hashlib.sha256(f"{r['problem']}\0{r['question']}".encode()).hexdigest()[:16]
            rec = Record(id=f"{r['subset']}-{r['length']}-op{op}-{content}",   # the dataset's ids repeat in a split
                         fields={"problem": r["problem"], "question": r["question"], "instruction": r["instruction"]},
                         gold=str(r["answer"]),
                         meta=_meta(r["problem"], lim, subset=r["subset"], length=r["length"], op=op,
                                    template=r["template"], src_id=str(r["id"])))
            cells.setdefault((r["length"], r["subset"], op), []).append(rec)
        return _cells_round_robin(cells)


@dataclass
class DocMathBench(BenchBase):
    """DocMath-Eval CompLong (testmini + test): the document = mapped text, question + the official CoT instruction
    native; numeric gold; items in salted order."""

    def _load_eval(self, rules: GlobalsConfig) -> list[Record]:
        lim = self.limits(rules)
        repo, rev, files = DOCMATH
        out = []
        for f in files:
            split = f.removeprefix("data/").split("-")[0].removeprefix("complong_")
            for r in sources.parquet_rows(f"{_pin_dir(repo, rev)}/{f}", str(lim["pin"]),
                                          ("question_id", "question", "paragraphs", "ground_truth")):
                if r["ground_truth"] is None:
                    raise ValueError(f"DocMath {split} {r['question_id']}: no ground truth in the pin")
                doc = "\n".join(r["paragraphs"])
                out.append(Record(id=f"{split}:{r['question_id']}",
                                  doc="doc:" + hashlib.sha1(doc.encode()).hexdigest()[:12],
                                  fields={"document": doc, "question": r["question"]},
                                  gold=repr(float(r["ground_truth"])), meta=_meta(doc, lim, split=split)))
        return sorted(out, key=lambda r: salted_sha(str(lim["salt"]), r.id))


# ------------------------------------------------------------------------------------------------- pin builders
def _fetch(repo: str, revision: str, filename: str) -> str:
    from huggingface_hub import hf_hub_download

    return hf_hub_download(repo, filename, revision=revision, repo_type="dataset")


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _new_pin(pin: str):  # noqa: ANN202 - Path
    from kvt import paths

    root = paths.hot(paths.data_rel(pin))
    if (root / "MANIFEST.json").exists():
        raise FileExistsError(f"{root}: the pin exists (never overwrite a pin)")
    return root


def _write_manifest(root, pin: str, files: list[dict], provenance: dict, **counts: object) -> None:  # noqa: ANN001
    import time

    from kvt.store.atomic import write_json_atomic

    write_json_atomic(root / "MANIFEST.json", {
        "pin": pin, "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "files": files,
        "source": "huggingface.co", **counts,
        "provenance": {**provenance, "builder": f"python -m kvt.evals.benches.reason build {pin}"}})


def _copy_pin(pin: str, repo: str, revision: str, files: tuple[str, ...], provenance: dict) -> None:
    """Copy whole files of one dataset revision into a new pin."""
    import shutil

    root = _new_pin(pin)
    listed = []
    for f in files:
        src = _fetch(repo, revision, f)
        dst = root / _pin_dir(repo, revision) / f
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
        listed.append({"path": f"{_pin_dir(repo, revision)}/{f}", "sha256": _sha256(str(dst)),
                       "size": dst.stat().st_size})
        print(listed[-1], flush=True)
    _write_manifest(root, pin, listed, {"dataset": f"https://huggingface.co/datasets/{repo}", "revision": revision,
                                        **provenance})


def _gsminf_answer(solution: str) -> int:
    """The official gold (``eval_realistic.py``): the integer after ``Answer: `` up to the next ``.``."""
    i = solution.find("Answer: ")
    return int(solution[i + len("Answer: "): solution.find(".", i)])


def build_gsminf(pin: str, lim: dict) -> None:
    """Select ``per_cell`` rows per (subset, length, op) of ``mode`` in salted order from the pinned shards; the
    instruction is the official user turn of the row's (subset, template, mode), taken from rows that carry it."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    root = _new_pin(pin)
    ops = range(int(lim["ops_min"]), int(lim["ops_max"]) + 1)
    per_cell, mode, salt = int(lim["per_cell"]), str(lim["mode"]), str(lim["salt"])
    rows, sources_used, instr = [], [], {}
    for name, rev in GSMINF.items():
        subset, length = name.split("_")
        repo = f"InfiniAILab/gsm_infinite_{name}"
        for op in ops:
            f = f"data/ops_{op}-00000-of-00001.parquet"
            path = _fetch(repo, rev, f)
            sources_used.append({"dataset": repo, "revision": rev, "file": f, "sha256": _sha256(path)})
            t = pq.read_table(path)
            cols = set(t.column_names)
            keep = [i for i, m in enumerate(t.column("mode").to_pylist()) if m == mode]
            ids = t.column("id").to_pylist()
            # ids repeat within a shard: equal keys keep file order (sorted is stable)
            keep = sorted(keep, key=lambda i: salted_sha(salt, f"{name}:{op}:{ids[i]}"))[:per_cell]
            sel = t.take(keep).to_pylist()
            for r in sel:
                if "messages" in cols and r.get("messages"):
                    key = (subset, r["template"], r["mode"])
                    text = r["messages"][1]["content"]
                    if instr.setdefault(key, text) != text:
                        raise ValueError(f"GSM-Infinite {key}: two different instructions")
                rows.append({"subset": subset, "length": length, "op": op, "id": int(r["id"]),
                             "template": r["template"], "mode": r["mode"], "problem": r["problem"],
                             "question": r["question"], "answer": _gsminf_answer(r["solution"])})
            print(name, op, len(sel), flush=True)
    for r in rows:
        key = (r["subset"], r["template"], r["mode"])
        if key not in instr:
            raise ValueError(f"GSM-Infinite {key}: no row carries its instruction")
        r["instruction"] = instr[key]
    dst = root / GSMINF_FILE
    dst.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), dst)
    _write_manifest(root, pin, [{"path": GSMINF_FILE, "sha256": _sha256(str(dst)), "size": dst.stat().st_size}],
                    {"datasets": sources_used, "paper": "Zhou et al., 2025, arXiv:2502.05252 (ICML 2025)",
                     "selection": {"per_cell": per_cell, "ops": [ops.start, ops.stop - 1], "mode": mode,
                                   "salt": salt}}, items=len(rows))


def build_pin(bench: str) -> None:
    """Build ``bench``'s pin (``globals [benches.<bench>].pin``) on hot disk; refuses an existing pin."""
    from kvt.config.load import load_globals

    lim = dict(load_globals().bench(bench))
    pin = str(lim["pin"])
    if bench == "longreason":
        _copy_pin(pin, *LONGREASON, {"license": "CC-BY-4.0", "paper": "arXiv:2501.15089"})
    elif bench == "docmath":
        _copy_pin(pin, *DOCMATH, {"license": "MIT (gated: accept on the dataset page)",
                                  "paper": "Zhao et al., 2024, arXiv:2311.09805 (ACL 2024)"})
    elif bench == "gsminf":
        build_gsminf(pin, lim)
    else:
        raise ValueError(f"no pin builder for {bench!r}")


if __name__ == "__main__":
    import sys

    if len(sys.argv) == 3 and sys.argv[1] == "build":
        build_pin(sys.argv[2])
    else:
        raise SystemExit("usage: python -m kvt.evals.benches.reason build longreason|gsminf|docmath")
