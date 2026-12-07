"""Stage tokenizer-only artifacts, then build exact real-text latency sweeps.

stage --output-dir PATH downloads only allowlisted tokenizer/config files from
pinned public HF commits, never weights. build --manifest quality.json
--tokenizers PATH --output-dir PATH reads full benchmark contexts. Optional
--quality-source QuALITY.v1.0.1.htmlstripped.dev supplies additional distinct real
documents from the official source. --longbench-source reads a staged official
LongBench2 JSON array incrementally and retains at most --longbench-documents full
contexts in deterministic hash order. It never reads network or model weights.
Outputs are timing-only text completion
prefixes, not truncated quality questions: no chat head; the last actual token is
reserved for native Small's suffix forward pass to produce next-token logits.
All preceding tokens must be translated. Longer lengths are nested prefixes of the same real corpus.
Each stream concatenates unique documents with a single newline separator; there
is no repeated document padding. Sources can overlap between different streams.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import ssl
import urllib.request
from pathlib import Path

PINS = {
    "mini": ("thinkingmachines/Inkling-2-Mini", "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"),
    "small": ("thinkingmachines/Inkling-2-Small", "885d78bfca61a7e9a498e33cfa7ad35850533b8c"),
}
FILES = ("config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "chat_template.jinja")
LENGTHS = [1024, 4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048575]


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def file_sha(path: Path) -> str:
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def json_array_rows(path: Path, chunk_chars: int = 1024 * 1024):
    """Bound memory by one complete source record plus the read chunk."""
    decoder, buffer, eof = json.JSONDecoder(), '', False
    with path.open() as source:
        def fill():
            nonlocal buffer, eof
            chunk = source.read(chunk_chars)
            eof = not chunk
            buffer += chunk
        fill()
        buffer = buffer.lstrip()
        if not buffer.startswith('['):
            raise ValueError('LongBench source must be a JSON array')
        buffer = buffer[1:]
        first = True
        while True:
            buffer = buffer.lstrip()
            while not buffer and not eof:
                fill()
                buffer = buffer.lstrip()
            if buffer.startswith(']'):
                if buffer[1:].strip() or source.read().strip():
                    raise ValueError('Unexpected trailing data after source array')
                return
            if not first:
                if not buffer.startswith(','):
                    raise ValueError('Malformed or truncated source array')
                buffer = buffer[1:].lstrip()
            while True:
                try:
                    row, end = decoder.raw_decode(buffer)
                    break
                except json.JSONDecodeError as exc:
                    if eof:
                        raise ValueError('Malformed or truncated source record') from exc
                    fill()
                    buffer = buffer.lstrip()
            if not isinstance(row, dict):
                raise ValueError('Source records must be objects')
            buffer = buffer[end:]
            first = False
            yield row


def longbench_documents(path: Path, maximum: int, seed: int) -> list[dict]:
    if not 1 <= maximum <= 64:
        raise ValueError('LongBench extraction must retain 1..64 full documents')
    chosen = {}
    for row in json_array_rows(path):
        text = row.get('context')
        if not isinstance(text, str) or not text.strip():
            continue
        key = sha(text.encode())
        rank = sha(f'{seed}:longbench2:{key}'.encode())
        if key in chosen:
            continue
        if len(chosen) == maximum:
            worst = max(chosen, key=lambda k: chosen[k][0])
            if rank >= chosen[worst][0]:
                continue
            del chosen[worst]
        chosen[key] = (rank, {'sha256': key, 'text': text, 'sources': [{
            'kind': 'official_longbench2', 'id': row.get('_id'), 'domain': row.get('domain'),
            'sub_domain': row.get('sub_domain'), 'difficulty': row.get('difficulty'),
            'declared_length_category': row.get('length')}]})
    return [entry[1] for entry in sorted(chosen.values(), key=lambda x: x[0])]


def stage(output: Path) -> dict:
    try:
        import certifi
        context = ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        context = ssl.create_default_context()
    manifest = {"models": {}, "weights_downloaded": False}
    for name, (repo, revision) in PINS.items():
        folder = output / name
        folder.mkdir(parents=True, exist_ok=True)
        files = {}
        for filename in FILES:
            url = f"https://huggingface.co/{repo}/resolve/{revision}/{filename}"
            target = folder / filename
            if target.exists():
                raise ValueError(f"Refusing unverified existing artifact {target}; use a fresh staging directory")
            with urllib.request.urlopen(url, timeout=120, context=context) as response:
                data = response.read(80 * 1024 * 1024 + 1)
            if len(data) > 80 * 1024 * 1024:
                raise ValueError("Tokenizer artifact exceeds the 80 MiB safety limit")
            target.write_bytes(data)
            files[filename] = {"url": url, "sha256": sha(data), "bytes": len(data)}
            print(f"staged {name}/{filename}: {len(data)} bytes", flush=True)
        config = json.loads((folder / "config.json").read_text())
        limit = config.get("text_config", config).get("model_max_length")
        if type(limit) is not int or limit <= 0:
            raise ValueError(f"{name}: no explicit text model_max_length")
        manifest["models"][name] = {"repo": repo, "revision": revision, "context_limit": limit, "files": files}
    mini = manifest["models"]["mini"]["files"]["tokenizer.json"]["sha256"]
    small = manifest["models"]["small"]["files"]["tokenizer.json"]["sha256"]
    manifest["identical_tokenizer_json"] = mini == small
    if mini != small:
        raise ValueError("Pinned model tokenizer JSONs differ; investigate before sharing exact IDs")
    manifest["shared_tokenizer"] = "@".join(PINS["mini"])
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def documents(manifest: dict, extra: list[dict]) -> list[dict]:
    """Deduplicate original contexts, retaining every source ID for audit."""
    docs = {}
    for row in manifest["items"]:
        # RULER is a synthetic retrieval benchmark; it must not become padding
        # for this real-document latency sweep. Other quality tasks are not docs.
        if row.get("eval_id", "").split("@")[0] not in ("quality_chat", "longbench2_chat"):
            continue
        text = row.get("context", "")
        if isinstance(text, str) and text.strip():
            key = sha(text.encode())
            entry = docs.setdefault(key, {"sha256": key, "text": text, "sources": []})
            entry["sources"].append({"kind": "quality_manifest", "uid": row.get("uid", row.get("id"))})
    for row in extra:
        text = row.get("article", "")
        if isinstance(text, str) and text.strip():
            key = sha(text.encode())
            entry = docs.setdefault(key, {"sha256": key, "text": text, "sources": []})
            entry["sources"].append({"kind": "official_quality", "article_id": row.get("article_id"),
                                     "title": row.get("title"), "url": row.get("url"),
                                     "license": row.get("license"), "source": row.get("source")})
    return sorted(docs.values(), key=lambda d: d["sha256"])


def build_sweeps(docs: list[dict], tokenizer, tokenizer_identity: str, lengths: list[int],
                 streams: int, context_limit: int, seed: int) -> tuple[list[dict], dict, list[dict]]:
    if not 1 <= streams <= 3 or not lengths or any(type(n) is not int or n < 2 for n in lengths):
        raise ValueError("Require 1..3 streams and integer token lengths >=2")
    if len(lengths) != len(set(lengths)) or len(lengths) * streams > 100:
        raise ValueError("Lengths must be unique and produce at most 100 inputs")
    rows, failures, corpora, token_counts, first_docs = [], [], [], {}, set()
    for stream in range(streams):
        ordered = sorted(docs, key=lambda d: sha(f"{seed}:{stream}:{d['sha256']}".encode()))
        if len(ordered) >= streams:
            first = next(d for d in ordered if d['sha256'] not in first_docs)
            ordered = [first, *(d for d in ordered if d['sha256'] != first['sha256'])]
            first_docs.add(first['sha256'])
        parts, ranges, ids, chars, estimated_tokens = [], [], [], 0, 0
        for doc in ordered:
            start = chars + bool(parts)
            parts.append(doc['text'])
            chars = start + len(doc['text'])
            ranges.append({"sha256": doc["sha256"], "start_char": start, "end_char": chars})
            if doc['sha256'] not in token_counts:
                token_counts[doc['sha256']] = len(tokenizer.encode(doc['text'], add_special_tokens=False).ids)
            estimated_tokens += token_counts[doc['sha256']]
            # Count each full document once; avoid quadratic retokenization of
            # the growing million-token corpus. Final IDs always tokenize the
            # exact joined text, so separator/boundary merges remain correct.
            if estimated_tokens >= max(lengths) + 2 * len(parts):
                ids = tokenizer.encode('\n'.join(parts), add_special_tokens=False).ids
                if len(ids) >= max(lengths):
                    break
        text = '\n'.join(parts)
        if not ids or len(ids) < max(lengths):
            ids = tokenizer.encode(text, add_special_tokens=False).ids
        corpus_id = sha(text.encode())
        corpora.append({"id": corpus_id, "stream": stream, "text": text, "documents": ranges,
                        "available_tokens": len(ids)})
        for length in sorted(lengths):
            reason = None
            if length + 1 > context_limit:
                reason = "exceeds shared model context limit including one generated token"
            elif length > len(ids):
                reason = "insufficient distinct real source text"
            if reason:
                failures.append({"stream": stream, "tokens": length, "reason": reason})
                continue
            prefix = ids[:length]
            prompt = tokenizer.decode(prefix, skip_special_tokens=False)
            if tokenizer.encode(prompt, add_special_tokens=False).ids != prefix or not text.startswith(prompt):
                failures.append({"stream": stream, "tokens": length,
                                 "reason": "token boundary cannot round-trip to exact original raw text"})
                continue
            rows.append({"id": f"realtext-{stream}-{length}", "input_ids": prefix,
                         "tokenizer": tokenizer_identity, "prompt": prompt,
                         "prompt_sha256": sha(prompt.encode()), "corpus_id": corpus_id,
                         "source_token_slice": [0, length], "source_char_slice": [0, len(prompt)],
                         "context_tokens": length,
                         "mapped_context_tokens": length - 1, "native_head_tokens": 0, "native_suffix_tokens": 1,
                         "prompt_kind": "raw_text_continuation", "quality_scoring": False})
    report = {"requested_lengths": lengths, "streams": streams, "seed": seed,
              "shared_context_limit": context_limit, "distinct_source_documents": len(docs),
              "n": len(rows), "unsupported": failures,
              "length_counts": {str(n): sum(len(r["input_ids"]) == n for r in rows) for n in sorted(lengths)},
              "semantics": "Timing-only raw text continuation; zero head; translate N-1 tokens, then native final-token forward.",
              "corpus_policy": "Unique documents within each stream; streams may share documents; nested lengths."}
    return rows, report, corpora


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    staging = sub.add_parser("stage")
    staging.add_argument("--output-dir", type=Path, required=True)
    build = sub.add_parser("build")
    build.add_argument("--manifest", type=Path, required=True)
    build.add_argument("--tokenizers", type=Path, required=True)
    build.add_argument("--quality-source", type=Path)
    build.add_argument("--longbench-source", type=Path)
    build.add_argument("--longbench-documents", type=int, default=24)
    build.add_argument("--output-dir", type=Path, required=True)
    build.add_argument("--lengths", type=int, nargs="+", default=LENGTHS)
    build.add_argument("--streams", type=int, default=3)
    build.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.command == "stage":
        stage(args.output_dir)
        return
    from tokenizers import Tokenizer
    manifest = json.loads(args.manifest.read_text())
    artifacts = json.loads((args.tokenizers / "manifest.json").read_text())
    for name, model in artifacts["models"].items():
        for filename, metadata in model["files"].items():
            if sha((args.tokenizers / name / filename).read_bytes()) != metadata["sha256"]:
                raise ValueError(f"Tokenizer artifact hash mismatch: {name}/{filename}")
    if not artifacts["identical_tokenizer_json"]:
        raise ValueError("Shared tokenizer equivalence was not established")
    tokenizer = Tokenizer.from_file(str(args.tokenizers / "mini" / "tokenizer.json"))
    tokenizer.no_truncation()
    tokenizer.no_padding()
    extra = [json.loads(line) for line in args.quality_source.read_text().splitlines() if line.strip()] if args.quality_source else []
    docs = documents(manifest, extra)
    if args.longbench_source:
        merged = {doc['sha256']: doc for doc in docs}
        for doc in longbench_documents(args.longbench_source, args.longbench_documents, args.seed):
            if doc['sha256'] in merged:
                merged[doc['sha256']]['sources'].extend(doc['sources'])
            else:
                merged[doc['sha256']] = doc
        docs = sorted(merged.values(), key=lambda d: d['sha256'])
    rows, report, corpora = build_sweeps(docs, tokenizer, artifacts["shared_tokenizer"], args.lengths,
                                        args.streams, min(m["context_limit"] for m in artifacts["models"].values()), args.seed)
    report.update(quality_manifest_path=str(args.manifest.resolve()), quality_manifest_sha256=sha(args.manifest.read_bytes()),
                  tokenizer_manifest=artifacts, source_path=str(args.quality_source) if args.quality_source else None,
                  source_sha256=file_sha(args.quality_source) if args.quality_source else None,
                  longbench_source_path=str(args.longbench_source) if args.longbench_source else None,
                  longbench_source_sha256=file_sha(args.longbench_source) if args.longbench_source else None,
                  longbench_documents_limit=args.longbench_documents if args.longbench_source else 0,
                  request_budget_per_arm={'quality': 64, 'latency': len(rows), 'warmups': 0,
                                          'optional_repeat_capacity': max(0, 100 - 64 - len(rows))})
    args.output_dir.mkdir(parents=True, exist_ok=False)
    for filename, values in (("latency.jsonl", rows), ("documents.jsonl", docs), ("corpora.jsonl", corpora)):
        with (args.output_dir / filename).open('w') as output:
            for value in values:
                output.write(json.dumps(value, ensure_ascii=False) + '\n')
    (args.output_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"n": report["n"], "length_counts": report["length_counts"], "unsupported": report["unsupported"]}, indent=2))


if __name__ == "__main__":
    main()
