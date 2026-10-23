"""Extract the code-family candidate files of ALL 880 shards of codeparrot/github-code-clean @ c48d40f9 (pod, CPU):
per shard, download it, keep the Python files with a permissive licence whose repository name is not a DevEval
project / category name (the old kvt.generic_data rules), write them to ``<out>/units-<i>.parquet`` (repo_name, path,
license, shard, text = ``# file: <repo>/<path>\\n<code right-stripped>\\n``) with a ``.json`` record (raw shard
sha256, counts), and delete the raw shard. Resumable: a shard whose record exists is skipped.

    python scripts/longdoc_code_shards.py --out <dir> --deveval-tar <eval-raw/deveval/hf-*/Source_Code.tar.gz> \\
        [--shards 0-879] [--procs 8]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import tarfile
import time
from pathlib import Path

REPO = "codeparrot/github-code-clean"
REV = "c48d40f9e70f0196f8236901ee35807f7d6c44c0"
N_SHARDS = 880
PERMISSIVE = ("mit", "apache-2.0", "bsd-3-clause", "bsd-2-clause", "isc", "unlicense", "cc0-1.0")

_BANNED: frozenset[str] = frozenset()
_OUT: Path = Path()


def deveval_names(tar: Path) -> frozenset[str]:
    """Lower-cased DevEval category + project directory names (``Source_Code/<category>/<project>/``)."""
    out = set()
    with tarfile.open(tar) as t:
        for m in t:
            p = m.name.split("/")
            if len(p) >= 3 and p[0] == "Source_Code" and p[1]:
                out.add(p[1].lower())
                if len(p) >= 4 and p[2]:
                    out.add(p[2].lower())
    return frozenset(out)


def shard(i: int) -> dict:
    import pyarrow as pa
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    rec_path = _OUT / f"units-{i:05d}.json"
    if rec_path.exists():
        return json.loads(rec_path.read_text())
    fn = f"data/train-{i:05d}-of-{N_SHARDS:05d}.parquet"
    tmp = _OUT / "_tmp" / f"{i:05d}"
    for attempt in range(6):
        try:
            p = Path(hf_hub_download(REPO, fn, repo_type="dataset", revision=REV, local_dir=str(tmp)))
            break
        except Exception as e:  # noqa: BLE001 - network: retry with backoff
            if attempt == 5:
                raise
            time.sleep(10 * 2 ** attempt)
            print(f"[shard {i}] retry {attempt + 1}: {e!r}", flush=True)
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    t = pq.read_table(p, columns=["repo_name", "path", "language", "license", "code"])
    c = {"python_files": 0, "non_permissive": 0, "deveval_repo": 0, "empty": 0, "kept": 0}
    rows: dict[str, list] = {"repo_name": [], "path": [], "license": [], "shard": [], "text": []}
    for repo, path, lang, lic, code in zip(*(t.column(k).to_pylist() for k in
                                             ("repo_name", "path", "language", "license", "code")), strict=True):
        if lang != "Python":
            continue
        c["python_files"] += 1
        if lic not in PERMISSIVE:
            c["non_permissive"] += 1
            continue
        if repo.split("/")[-1].lower() in _BANNED:
            c["deveval_repo"] += 1
            continue
        if not code.strip():
            c["empty"] += 1
            continue
        c["kept"] += 1
        rows["repo_name"].append(repo)
        rows["path"].append(path)
        rows["license"].append(lic)
        rows["shard"].append(i)
        rows["text"].append(f"# file: {repo}/{path}\n{code.rstrip()}\n")
    out = _OUT / f"units-{i:05d}.parquet"
    pq.write_table(pa.table(rows), out.with_suffix(".tmp"), compression="zstd")
    out.with_suffix(".tmp").rename(out)
    p.unlink()
    rec = {"shard": i, "file": fn, "sha256": h.hexdigest(), "rows": t.num_rows, **c}
    rec_path.write_text(json.dumps(rec))
    return rec


def _init(banned: frozenset[str], out: Path) -> None:
    global _BANNED, _OUT
    import pyarrow as pa

    pa.set_cpu_count(2)
    pa.set_io_thread_count(2)
    _BANNED, _OUT = banned, out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--deveval-tar", type=Path, required=True)
    ap.add_argument("--shards", default=f"0-{N_SHARDS - 1}")
    ap.add_argument("--procs", type=int, default=8)
    a = ap.parse_args()
    lo, hi = map(int, a.shards.split("-"))
    a.out.mkdir(parents=True, exist_ok=True)
    banned = deveval_names(a.deveval_tar)
    (a.out / "deveval_names.json").write_text(json.dumps(sorted(banned)))
    t0 = time.time()
    tot: dict[str, int] = {}
    with mp.get_context("spawn").Pool(a.procs, initializer=_init, initargs=(banned, a.out)) as pool:
        for k, rec in enumerate(pool.imap_unordered(shard, range(lo, hi + 1))):
            for x, v in rec.items():
                if x not in ("shard", "file", "sha256"):
                    tot[x] = tot.get(x, 0) + v
            if (k + 1) % 20 == 0:
                print(f"[gcc] {k + 1}/{hi - lo + 1} shards ({time.time() - t0:.0f}s) {tot}", flush=True)
    print(f"[gcc] done {hi - lo + 1} shards ({time.time() - t0:.0f}s) {tot}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
