"""Export the natural long-document units of a pair (pod, CPU only): ``units.jsonl`` + ``export.json`` for
``python -m kvt.data.longdoc pin <out>`` (pin ``longdoc-units-v1``; rules in kvt/data/longdoc.py).

Sources (local, pinned revisions; fetched once by ``--fetch`` into ``--raw``):
  code      --code-dir: the units-*.parquet of scripts/longdoc_code_shards.py (github-code-clean @ c48d40f9, all 880
            shards); without it, the code units of the hot pin generic-selfstudy-long-units-v1 (shards 0-63 only)
  books     emozilla/pg19 @ c021754c, train parquet shards (the parquet mirror of deepmind/pg19 @ 4d28bd77)
  dialogue  biglam/hansard_speech @ 4eeff3e6
Benchmarks for the decontamination (read only): QuALITY (train + validation articles, eval-hf-datasets), LongBench v2
(eval-raw), MRCR (all 2,400 prompts, eval-longctx), LoCoMo (the 10 conversations + QA, eval-locomo-v1; since
2026-10-24), RULER (simonjegou contexts at 4k/8k/16k, eval-longctx, + the NVIDIA/RULER haystack sources
PaulGrahamEssays.json / squad.json / hotpotqa.json under ``<raw>/ruler``), QMSum (eval-raw, all splits), DevEval (every source file of eval-raw/deveval; code repos named like a DevEval project /
category never enter).

    python scripts/longdoc_units_export.py --out <dir> --raw <dir> --pair ministral-3b__mistral-128b \\
        --code-dir <dir> --max-repo-chars 0 --procs 16 [--fetch]
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import multiprocessing as mp
import os
import statistics
import sys
import tarfile
import time
from collections import Counter
from pathlib import Path
from typing import Any

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("RAYON_NUM_THREADS", "1")

import numpy as np  # noqa: E402

from kvt.data import longdoc as LD  # noqa: E402

PG19 = ("emozilla/pg19", "c021754c8e01c5b1cc83a1f549c1f97fbbb756b8")
HANSARD = ("biglam/hansard_speech", "4eeff3e638c7b46309ee691eed57dc0f368ddd1b")
CODE = ("codeparrot/github-code-clean", "c48d40f9e70f0196f8236901ee35807f7d6c44c0")
from kvt.data.tasks_gen import CHAT_MARKUP as MARKUP  # noqa: E402 - chat markup of EVERY model (not Qwen's only)

_TOK: Any = None
_SPECIAL: frozenset[int] = frozenset()
_PREFIX: tuple[int, ...] = ()
_UNIV: dict[str, np.ndarray] = {}


def log(msg: str) -> None:
    print(f"[longdoc {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def fetch(raw: Path) -> None:
    from huggingface_hub import snapshot_download

    for (repo, rev), d in ((PG19, "pg19"), (HANSARD, "hansard")):
        snapshot_download(repo, revision=rev, repo_type="dataset", local_dir=str(raw / d),
                          allow_patterns=["data/train-*.parquet", "README.md"], max_workers=8)


# ------------------------------------------------------------------------------------------------- workers
def _tok_init(tok_id: str, rev: str, cache: str) -> None:
    global _TOK
    from transformers import AutoTokenizer

    _TOK = AutoTokenizer.from_pretrained(tok_id, revision=rev, cache_dir=cache, local_files_only=True)


def _count(args: tuple[str, str]) -> tuple[str, int, list[int]]:
    uid, text = args
    n, hit = LD.n_tokens(lambda t: _TOK.encode(t, add_special_tokens=False), _PREFIX, text, _SPECIAL)
    return uid, n, hit


def _grams(args: tuple[str, str]) -> tuple[str, np.ndarray]:
    return args[0], LD.ngram_hashes(args[1])


def _hits(args: tuple[str, str]) -> tuple[str, dict[str, np.ndarray], np.ndarray]:
    g = LD.ngram_hashes(args[1])
    return args[0], {b: LD.bench_hits(g, u) for b, u in _UNIV.items()}, LD.gram_sample(g)


# ------------------------------------------------------------------------------------------------- benchmarks
def bench_texts(data: Path, raw: Path) -> tuple[dict[str, list[tuple[str, str]]], set[str], dict[str, Any]]:
    """({bench: [(doc id, text)]}, QuALITY title keys, provenance)."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    out: dict[str, list[tuple[str, str]]] = {}
    prov: dict[str, Any] = {}
    q = sorted(glob.glob(str(data / "eval-hf-datasets/tasksource___qu_ality/default/*/*/qu_ality-*.arrow")))
    arts: dict[str, str] = {}
    titles: set[str] = set()
    for f in q:
        with pa.memory_map(f) as src:
            t = pa.ipc.open_stream(src).read_all()
        for r in t.select(["article", "title"]).to_pylist():
            arts.setdefault(hashlib.sha256(r["article"].encode()).hexdigest()[:16], r["article"])
            titles.add(LD.title_key(r["title"]))
    out["quality"] = sorted(arts.items())
    prov["quality"] = {"files": [str(Path(f).relative_to(data)) for f in q], "articles": len(arts),
                       "titles": len(titles)}
    lb = sorted(glob.glob(str(data / "eval-raw/longbench2/*/data.json")))
    rows = json.loads(Path(lb[0]).read_text())
    out["longbench2"] = [(r["_id"], r["context"]) for r in rows]
    prov["longbench2"] = {"file": str(Path(lb[0]).relative_to(data)), "items": len(rows)}
    mr = []
    files = sorted(glob.glob(str(data / "eval-longctx/mrcr/*/*/*.parquet")))
    for f in files:
        for i, p in enumerate(pq.read_table(f, columns=["prompt"]).column("prompt").to_pylist()):
            msgs = json.loads(p)
            mr.append((f"{Path(f).stem}:{i}", "\n".join(str(m.get("content", "")) for m in msgs)))
    out["mrcr"] = mr
    prov["mrcr"] = {"files": [str(Path(f).relative_to(data)) for f in files], "items": len(mr)}
    from kvt.evals.benches.locomo import LOCOMO_FILE, LOCOMO_PIN, conversations_text

    out["locomo"] = conversations_text()        # every turn + caption + QA of the 10 conversations (one doc each)
    prov["locomo"] = {"file": f"{LOCOMO_PIN}/{LOCOMO_FILE}", "conversations": len(out["locomo"])}
    ru: dict[str, str] = {}
    files = sorted(glob.glob(str(data / "eval-longctx/ruler/*/*/*.parquet")))
    for f in files:
        for c in pq.read_table(f, columns=["context"]).column("context").to_pylist():
            ru.setdefault("ruler:" + hashlib.sha256(c.encode()).hexdigest()[:16], c)
    rs = raw / "ruler"
    pg = json.loads((rs / "PaulGrahamEssays.json").read_text())["text"]
    ru["haystack:paulgraham"] = pg
    sq = json.loads((rs / "squad.json").read_text())
    for a in sq["data"]:
        for i, p in enumerate(a["paragraphs"]):
            ru.setdefault(f"squad:{a['title']}:{i}", p["context"])
    for r in json.loads((rs / "hotpotqa.json").read_text()):
        for title, sents in r["context"]:
            ru.setdefault(f"hotpot:{title}", "".join(sents))
    out["ruler"] = sorted(ru.items())
    prov["ruler"] = {"contexts": [str(Path(f).relative_to(data)) for f in files], "docs": len(ru),
                     "haystack_sources": {n: _sha_file(rs / n) for n in
                                          ("PaulGrahamEssays.json", "squad.json", "hotpotqa.json")},
                     "haystack_origin": "NVIDIA/RULER scripts/data/synthetic/json (download_paulgraham_essay.py, "
                                        "download_qa_dataset.sh), copied from the RULER-Mistral build"}
    qm = []
    for f in sorted(glob.glob(str(data / "eval-raw/qmsum/*/*/*.json"))):
        rec = json.loads(Path(f).read_text())
        tr = "\n".join(f"{t.get('speaker', '')}: {t.get('content', '')}" for t in rec.get("meeting_transcripts", []))
        qa = [f"{x.get('query', '')}\n{x.get('answer', '')}" for k in ("general_query_list", "specific_query_list")
              for x in rec.get(k, [])]
        qm.append((f"{Path(f).parent.name}/{Path(f).stem}", tr + "\n" + "\n".join(qa)))
    out["qmsum"] = qm
    prov["qmsum"] = {"meetings": len(qm)}
    tars = sorted(glob.glob(str(data / "eval-raw/deveval/hf-*/Source_Code.tar.gz")))
    dv = []
    with tarfile.open(tars[0]) as t:
        for m in t:
            if m.isfile() and m.name.endswith(".py"):
                f = t.extractfile(m)
                if f is not None:
                    dv.append((m.name, f.read().decode("utf-8", "replace")))
    out["deveval"] = sorted(dv)
    prov["deveval"] = {"file": str(Path(tars[0]).relative_to(data)), "py_files": len(dv)}
    return out, titles, prov


def load_code_dir(code_dir: Path, min_bytes: int) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """The file units (key, group, path, license, shard, text) of the repositories whose files total >= ``min_bytes``
    UTF-8 bytes (no repo below can reach L1 tokens: every token covers >= 1 byte), from ``units-*.parquet``."""
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    files = sorted(code_dir.glob("units-*.parquet"))
    recs = [json.loads(f.with_suffix(".json").read_text()) for f in files]
    if sorted(r["shard"] for r in recs) != list(range(880)):
        raise SystemExit(f"{code_dir}: {len(recs)} shard records, not all 880")
    size: Counter = Counter()
    for f in files:
        t = pq.read_table(f, columns=["repo_name", "text"])
        for r, n in zip(t.column("repo_name").to_pylist(), pc.binary_length(t.column("text").cast("binary")).to_pylist(),
                        strict=True):
            size[r] += n + 2
    keep = sorted(r for r, n in size.items() if n >= min_bytes)
    ks = pa_array(keep)
    units: list[dict[str, Any]] = []
    for f in files:
        t = pq.read_table(f)
        t = t.filter(pc.is_in(t.column("repo_name"), value_set=ks))
        for r in t.to_pylist():
            units.append({"key": "code", "group": r["repo_name"], "path": r["path"], "license": r["license"],
                          "shard": r["shard"], "text": r["text"]})
    tot = Counter()
    for r in recs:
        for k, v in r.items():
            if k not in ("shard", "file", "sha256"):
                tot[k] += v
    return units, {"shards": len(recs), "shard_files_sha256": {r["file"]: r["sha256"] for r in recs},
                   "file_filter": dict(tot), "repos": len(size), "repos_ge_l1_bytes": len(keep),
                   "extractor": "scripts/longdoc_code_shards.py"}


def pa_array(xs: list[str]) -> Any:
    import pyarrow as pa

    return pa.array(xs, type=pa.string())


# ------------------------------------------------------------------------------------------------- main
def length_stats(ns: list[int]) -> dict[str, Any]:
    if not ns:
        return {"n": 0}
    s = sorted(ns)
    return {"n": len(s), "min": s[0], "p10": s[len(s) // 10], "median": int(statistics.median(s)),
            "mean": int(statistics.mean(s)), "p90": s[(9 * len(s)) // 10], "max": s[-1]}


def main() -> int:
    global _SPECIAL, _PREFIX, _UNIV
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--raw", type=Path, required=True)
    ap.add_argument("--pair", required=True)
    ap.add_argument("--max-repo-chars", type=int, required=True, help="0 = no cap")
    ap.add_argument("--code-dir", type=Path, default=None,
                    help="units-*.parquet of scripts/longdoc_code_shards.py (all 880 shards) instead of the "
                         "long-units pin")
    ap.add_argument("--procs", type=int, default=16)
    ap.add_argument("--fetch", action="store_true")
    ap.add_argument("--tok-cache", default=os.environ.get("HF_HUB_CACHE", ""))
    a = ap.parse_args()
    t0 = time.time()
    if a.fetch:
        fetch(a.raw)
    import pyarrow as pa
    import pyarrow.parquet as pq

    from kvt import paths
    from kvt.config.load import load_model, load_pair
    from kvt.data.selfstudy_build import LONG_UNITS_PIN
    from kvt.data.sources import read_pin
    from kvt.models.chat import seq_prefix_ids
    from kvt.models.registry import load_tokenizer, tokenizer_fingerprint

    pair = load_pair(a.pair)
    src, rcv = load_model(pair.source), load_model(pair.receiver)
    if (src.tokenizer_id, src.tokenizer_revision) != (rcv.tokenizer_id, rcv.tokenizer_revision) \
            or tuple(src.seq_prefix) != tuple(rcv.seq_prefix):
        raise SystemExit("the pair's two models differ in tokenizer pin or seq_prefix: one length rule impossible")
    l1 = min(src.context_max, rcv.context_max)
    tok = load_tokenizer(rcv, cache_dir=a.tok_cache, local_files_only=True)
    fp = tokenizer_fingerprint(tok)
    _PREFIX = tuple(seq_prefix_ids(rcv, tok))
    _SPECIAL = frozenset(int(i) for i in tok.all_special_ids)
    special_str = [s for s in tok.convert_ids_to_tokens(sorted(_SPECIAL)) if s]
    log(f"pair {a.pair}: L1 {l1}, tokenizer {rcv.tokenizer_id}@{rcv.tokenizer_revision} fp {fp}, prefix {_PREFIX}, "
        f"{len(_SPECIAL)} special ids")

    # ---- candidates
    cap = a.max_repo_chars or None
    if a.code_dir is None:
        man, long_sha, long_rows = read_pin(LONG_UNITS_PIN)
        code_units = [r for r in long_rows if r["key"] == "code"]
        del long_rows
        bad_side = sum(r["side"] != LD.side_of(r["group"]) for r in code_units)
        if bad_side:
            raise SystemExit(f"{bad_side} long-units code units have side != longdoc.side_of(group)")
        log(f"long-units pin: {len(code_units):,d} code units, sides agree with side_of")
        code_src: dict[str, Any] = {"via_pin": LONG_UNITS_PIN, "via_pin_sha256": long_sha}
    else:
        code_units, code_src = load_code_dir(a.code_dir, l1 - len(_PREFIX))
        log(f"code dir: {len(code_units):,d} files of repos with >= L1 bytes ({code_src['shards']} shards)")
    code_ds = f"{CODE[0]}@{CODE[1]}"
    code, code_st = LD.code_docs(code_units, code_ds, max_repo_chars=cap)
    pg_files = sorted((a.raw / "pg19").glob("data/train-*.parquet"))
    books = LD.book_docs((r for f in pg_files for r in pq.read_table(f).to_pylist()), f"{PG19[0]}@{PG19[1]}")
    hs_files = sorted((a.raw / "hansard").glob("data/train-*.parquet"))
    cols = ["id", "date", "speech", "speakername", "oral_heading", "major_heading", "minor_heading"]
    hrows = pa.concat_tables([pq.read_table(f, columns=cols) for f in hs_files]).to_pylist()
    dialogue, hans_st = LD.hansard_volumes(hrows, f"{HANSARD[0]}@{HANSARD[1]}")
    del hrows
    fams = {"code": code, "books": books, "dialogue": dialogue}
    log("candidates: " + ", ".join(f"{f} {len(d):,d}" for f, d in fams.items()) + f" ({time.time() - t0:.0f}s)")

    # ---- exact lengths (every doc that can reach L1: a token covers >= 1 UTF-8 byte)
    cand = {f: [d for d in ds if len(_PREFIX) + len(d.text.encode()) >= l1] for f, ds in fams.items()}
    ntok: dict[str, int] = {}
    spec: dict[str, list[int]] = {}
    tok_args = (rcv.tokenizer_id, rcv.tokenizer_revision, a.tok_cache)

    def count(docs: list[LD.LongDoc]) -> None:
        with mp.get_context("fork").Pool(a.procs, initializer=_tok_init, initargs=tok_args) as pool:
            for i, (uid, n, hit) in enumerate(pool.imap_unordered(_count, ((d.uid, d.text) for d in docs))):
                ntok[uid] = n
                if hit:
                    spec[uid] = hit
                if (i + 1) % 500 == 0:
                    log(f"  counted {i + 1:,d}/{len(docs):,d} ({time.time() - t0:.0f}s)")

    count([d for ds in cand.values() for d in ds])
    # code: drop the files holding special-token strings, rebuild and recount those repos
    sp_code = {d.group for d in cand["code"] if d.uid in spec}
    drop_paths: dict[str, set[str]] = {}
    for u in code_units:
        if u["group"] in sp_code and LD.special_files({"f": str(u["text"])}, special_str):
            drop_paths.setdefault(u["group"], set()).add(str(u["path"]))
    special_code_files = {k: sorted(v) for k, v in drop_paths.items()}
    if drop_paths:
        redo, _ = LD.code_docs([u for u in code_units if u["group"] in drop_paths], code_ds,
                               max_repo_chars=cap, drop_paths=drop_paths)   # cap, not the raw 0 (pin c6795734 bug)
        by = {d.uid: d for d in redo if len(_PREFIX) + len(d.text.encode()) >= l1}
        for g in drop_paths:
            spec.pop(f"repo:{g}", None)
            ntok.pop(f"repo:{g}", None)
        cand["code"] = [by[d.uid] if d.uid in by else d for d in cand["code"]
                        if d.uid in by or d.group not in drop_paths]
        count(list(by.values()))
    del code_units
    dropped_special = {f: sorted(d.uid for d in ds if d.uid in spec) for f, ds in cand.items()}
    elig = {f: [d for d in ds if d.uid not in spec and ntok[d.uid] >= l1] for f, ds in cand.items()}
    scan = {f: {"candidates": dict(Counter(d.side for d in fams[f])),
                "counted": dict(Counter(d.side for d in cand[f])),
                "ge_l1": dict(Counter(d.side for d in elig[f]))} for f in fams}
    log("eligible (>= L1, by side): " + json.dumps({f: s["ge_l1"] for f, s in scan.items()}))

    # ---- decontamination
    texts, qtitles, bprov = bench_texts(paths.hot_root() / "data", a.raw)
    benches: dict[str, LD.Bench] = {}
    with mp.get_context("fork").Pool(a.procs) as pool:
        for b, docs in texts.items():
            g = dict(pool.imap(_grams, docs, chunksize=4))
            benches[b] = LD.Bench.of(b, [(i, g[i]) for i, _ in docs])
            log(f"  bench {b}: {len(docs):,d} docs, {len(benches[b].hashes):,d} 13-grams ({time.time() - t0:.0f}s)")
    del texts
    _UNIV = {b: B.universe() for b, B in benches.items()}
    for f in LD.FAMILIES:
        elig[f] = sorted((d for d in elig[f] if d.side in LD.SIDES), key=lambda d: LD.order_key(d.uid))
    elig["code"], forks = LD.dedupe_forks(elig["code"])
    work = [d for f in LD.FAMILIES for d in elig[f]]
    hits: dict[str, dict[str, np.ndarray]] = {}
    samples: dict[str, np.ndarray] = {}
    with mp.get_context("fork").Pool(a.procs) as pool:
        for uid, h, s in pool.imap_unordered(_hits, ((d.uid, d.text) for d in work)):
            hits[uid], samples[uid] = h, s
    dups: dict[str, dict[str, Any]] = {}
    for f in LD.FAMILIES:
        dups |= LD.near_duplicates([(d.uid, samples[d.uid]) for d in elig[f]])
    log(f"duplicates: {len(forks)} code forks, near-duplicates {Counter(u.split(':')[0] for u in dups)}")
    drops, dsumm = LD.decontaminate(hits, benches)
    title_drops = {d.uid: m for d in elig["books"] if (m := LD.title_match(str(d.meta["title"]), qtitles))}
    log(f"decontam: {len(drops)} 13-gram drops {dsumm['by_bench']}, {len(title_drops)} QuALITY title drops")

    # ---- write
    rows = []
    for f in LD.FAMILIES:
        for d in elig[f]:
            if d.uid not in drops and d.uid not in title_drops and d.uid not in dups:
                rows.append(d.row(ntok[d.uid]))
    counts = LD.check_rows(rows, l1)
    payload = LD.encode_rows(rows)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "units.jsonl").write_bytes(payload)
    markup = {f: sum(any(m in r["text"] for m in MARKUP) for r in rows if r["family"] == f) for f in LD.FAMILIES}
    meta = {
        "units_sha256": hashlib.sha256(payload).hexdigest(), "units": len(rows), "bytes": len(payload),
        "per_family_side": counts,
        "lengths": {f"{f}/{s}": length_stats([r["n_tokens"] for r in rows if r["family"] == f and r["side"] == s])
                    for f in LD.FAMILIES for s in LD.SIDES},
        "scan": scan, "dropped_special": dropped_special, "special_code_files": special_code_files,
        "decontam": dsumm, "decontam_drops": drops, "title_drops": title_drops, "qwen_markup_docs": markup,
        "fork_drops": forks, "near_duplicate_drops": dups,
        "kept_by_side": {f: dict(Counter(r["side"] for r in rows if r["family"] == f)) for f in LD.FAMILIES},
        "code": code_st, "hansard": hans_st, "benches": bprov, "seconds": round(time.time() - t0),
        "params": {
            "pin": LD.PIN, "pair": a.pair, "source": src.name, "receiver": rcv.name, "l1": l1,
            "l1_rule": "min(context_max of source, receiver), the pair's own tokenizer, seq_prefix included",
            "tokenizer": f"{rcv.tokenizer_id}@{rcv.tokenizer_revision}", "tokenizer_fingerprint": fp,
            "seq_prefix_ids": list(_PREFIX), "families": list(LD.FAMILIES), "sides": list(LD.SIDES),
            "side_rule": "sha256('generic-v1\\0side\\0' + group)[:8] % 10: 0 pool (never exported), 1 selfstudy, "
                         "2-9 stream",
            "order": "families in order code, books, dialogue; within a family sha256('generic-v1\\0order\\0' + uid)",
            "sources": {"code": {"dataset": code_ds, **code_src,
                                 "max_repo_chars": cap, "drop_dirs": sorted(LD.CODE_DROP_DIRS),
                                 "drop_names": LD.CODE_DROP_NAME.pattern, "generated_marker": LD.GENERATED.pattern,
                                 "generated_lines": LD.GENERATED_LINES},
                        "books": {"dataset": f"{PG19[0]}@{PG19[1]}", "split": "train",
                                  "mirror_of": "deepmind/pg19@4d28bd77e66947ad3835cf78ed7aaeb4dd87ad8b (apache-2.0)",
                                  "files": {p.name: _sha_file(p) for p in pg_files}},
                        "dialogue": {"dataset": f"{HANSARD[0]}@{HANSARD[1]}", "license": "cc-by-4.0",
                                     "unit": "bound volume: days in date order, new volume when a day's first "
                                             "column < the previous day's last column; kept only when it opens at "
                                             "column 1", "files": {p.name: _sha_file(p) for p in hs_files}}},
            "duplicates": {"forks": "code: first repo per project name (repo without owner, lower case)",
                           "near_dup_sample": LD.DUP_SAMPLE, "near_dup_frac": LD.DUP_FRAC},
            "special_rule":"a doc whose encoding holds a special id is dropped; code: the files holding a special "
                            "token string are dropped first",
            "decontam": {"ngram": LD.NGRAM, "pool_common": LD.POOL_COMMON, "drop_count": LD.DROP_COUNT,
                         "drop_frac": LD.DROP_FRAC, "frac_min_shared": LD.FRAC_MIN_SHARED, "benches": sorted(benches), "title_rule": "books vs QuALITY",
                         "deveval": "code files of repos named like a DevEval project / category are dropped "
                                    "(old repo filter); the 13-gram rule also runs against every DevEval source "
                                    "file (bench deveval)" if a.code_dir else
                                    "code units passed the DevEval repo filter + refined rule in the long-units pin"}},
    }
    (a.out / "export.json").write_text(json.dumps(meta, indent=1, sort_keys=True, default=str))
    log(f"wrote {len(rows)} units ({len(payload) / 1e9:.2f} GB) {counts} ({time.time() - t0:.0f}s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
