#!/usr/bin/env python3
"""Build a deterministic, repo-disjoint Python curriculum from a pinned code shard."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

REPO_ID = "codeparrot/github-code-clean"
REVISION = "c48d40f9e70f0196f8236901ee35807f7d6c44c0"
DEFAULT_FILE = "data/train-00000-of-00880.parquet"
PERMISSIVE = {"mit", "apache-2.0", "bsd-3-clause", "bsd-2-clause", "isc", "unlicense", "cc0-1.0"}
SALT = "qwen3-instruct-coder-code-curriculum-v1"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def score(repo: str, path: str) -> str:
    return hashlib.sha256(f"{SALT}\0{repo}\0{path}".encode()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count", type=int, default=512)
    parser.add_argument("--filename", default=DEFAULT_FILE)
    parser.add_argument("--min-chars", type=int, default=800)
    parser.add_argument("--max-chars", type=int, default=100_000)
    args = parser.parse_args()
    if args.count <= 0:
        raise ValueError("count must be positive")

    downloaded = Path(
        hf_hub_download(
            repo_id=REPO_ID,
            repo_type="dataset",
            revision=REVISION,
            filename=args.filename,
            cache_dir=args.cache_dir,
        )
    )
    parquet = pq.ParquetFile(downloaded)
    by_repo: dict[str, dict[str, str]] = {}
    scanned = 0
    eligible = 0
    for batch in parquet.iter_batches(
        batch_size=4096,
        columns=["repo_name", "path", "language", "license", "code"],
    ):
        columns = [batch.column(index).to_pylist() for index in range(5)]
        for repo, path, language, license_name, code in zip(*columns, strict=True):
            scanned += 1
            repo = str(repo or "").strip()
            path = str(path or "").strip()
            language = str(language or "").strip()
            license_name = str(license_name or "").strip().lower()
            code = str(code or "").rstrip()
            if language != "Python" or license_name not in PERMISSIVE:
                continue
            if not repo or not path or len(code) < args.min_chars:
                continue
            eligible += 1
            candidate = {
                "repo": repo,
                "path": path,
                "license": license_name,
                "code": code[: args.max_chars],
                "score": score(repo, path),
            }
            current = by_repo.get(repo)
            if current is None or candidate["score"] < current["score"]:
                by_repo[repo] = candidate

    selected = sorted(by_repo.values(), key=lambda row: row["score"])[: args.count]
    if len(selected) < args.count:
        raise RuntimeError(f"only found {len(selected)} repo-disjoint samples, need {args.count}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for index, row in enumerate(selected):
            text = (
                f"# Repository: {row['repo']}\n"
                f"# File: {row['path']}\n"
                f"# License: {row['license']}\n\n"
                f"{row['code']}\n"
            )
            payload = {
                "id": f"code-{index:04d}",
                "repo": row["repo"],
                "path": row["path"],
                "license": row["license"],
                "text": text,
                "text_sha256": hashlib.sha256(text.encode()).hexdigest(),
                "selection_score": row["score"],
            }
            handle.write(json.dumps(payload, sort_keys=True) + "\n")

    manifest = {
        "schema_version": "instruct-coder-code-curriculum/v1",
        "dataset_id": REPO_ID,
        "revision": REVISION,
        "filename": args.filename,
        "downloaded_sha256": sha256_file(downloaded),
        "selection_salt": SALT,
        "scanned_rows": scanned,
        "eligible_files": eligible,
        "unique_repositories": len(by_repo),
        "selected_samples": len(selected),
        "min_chars": args.min_chars,
        "max_chars": args.max_chars,
        "output": str(args.output),
        "output_sha256": sha256_file(args.output),
        "repo_disjoint": True,
        "permissive_licenses": sorted(PERMISSIVE),
    }
    manifest_path = args.output.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
