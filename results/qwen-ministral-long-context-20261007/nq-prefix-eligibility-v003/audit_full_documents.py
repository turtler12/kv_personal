"""Resumable CPU-only NQ whole-visible-document metadata audit; never scores LMs."""

from __future__ import annotations

import argparse
from collections import Counter
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import signal
import sqlite3
import sys
import time
import unicodedata
from urllib.parse import parse_qs, unquote, urlparse
from urllib.request import Request, urlopen
import zlib

MANIFEST_SHA = "d3dbbe039c43f210d6b73b7d14264bfb8edf137a34a23e592a117ab07752c5eb"
REVISION = "e8103d566bef4154c2c12b17c6095ec5275840cc"
SOURCE_REVISION = "b968826d9c46dd6066d109eabc6255188de91218"
TARGET_REVISION = "62fe147ff09274aafff903249ac86f3e6c827a85"
ADAPTER_HASHES = {
    "tokenization.py": "ac145c0598b6a6b8323001cd411df996e7fb74f89338399a32fc5335351f4412",
    "chat_protocol.py": "5f71ecbf59d7b09620e7f8fa558331d4952ab37a4ab049395e675994647c03f7",
}
GIB = 1024**3
CHUNK = 1024**2
PROMPT = (
    "\n\nQuestion: {question}\nReturn exactly one JSON object and no other text. "
    'For short answer spans, use {"kind":"spans","spans":[{"quote":"exact displayed text","occurrence":0}]}. '
    "Each quote must copy displayed text exactly and begin and end at complete visible document token boundaries. "
    "The occurrence is zero-based among exact boundary-aligned matches, ordered left to right. "
    "Include every required span. Do not normalize or repair the quoted text. "
    'For a yes/no answer use {"kind":"yes_no","answer":"YES"} or {"kind":"yes_no","answer":"NO"}. '
    'If no answer is supported, use {"kind":"abstain"}.'
)
LIMITS = dict(
    download_bytes=2 * GIB,
    disk_bytes=8 * GIB,
    rss_bytes=8 * GIB,
    address_space_bytes=8 * GIB,
    cpu_threads=2,
    pilot_seconds=600,
    cumulative_seconds=7200,
    pilot_records=200,
)


class AuditError(ValueError):
    pass


class ResourceStop(RuntimeError):
    pass


def canonical_json(value):
    return json.dumps(
        value,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    )


def sha(value):
    return hashlib.sha256(value).hexdigest()


def file_sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path, value, check=None):
    temp = Path(str(path) + ".tmp")
    with temp.open("w") as stream:
        encoder = json.JSONEncoder(indent=2, ensure_ascii=False, allow_nan=False)
        pieces, size = [], 0
        for piece in encoder.iterencode(value):
            pieces.append(piece)
            size += len(piece.encode("utf-8"))
            if size >= 65536:
                if check is not None:
                    check(pending_disk=size)
                stream.write("".join(pieces))
                pieces, size = [], 0
        if pieces:
            if check is not None:
                check(pending_disk=size)
            stream.write("".join(pieces))
        stream.flush()
        os.fsync(stream.fileno())
    if check is not None:
        check()
    temp.replace(path)


def load_manifest(path):
    raw = Path(path).read_bytes()
    if sha(raw) != MANIFEST_SHA:
        raise AuditError(
            "dataset manifest differs from the reviewed seven-file inventory"
        )
    manifest = json.loads(raw)
    if (
        manifest["revision"] != REVISION
        or manifest["config"] != "dev"
        or manifest["split"] != "validation"
        or len(manifest["files"]) != 7
        or sum(item["size_bytes"] for item in manifest["files"]) != 1337126358
        or sum(item["rows_from_parquet_footer"] for item in manifest["files"]) != 7830
    ):
        raise AuditError("unexpected pinned public NQ inventory")
    return manifest


def struct_rows(value):
    """Reverse HF struct-of-arrays without lossy IDs or annotation conversion."""
    if isinstance(value, list) and all(isinstance(row, dict) for row in value):
        return value
    if not isinstance(value, dict) or not value:
        raise AuditError("expected HF list-of-struct or struct-of-arrays")
    if any(not isinstance(column, list) for column in value.values()):
        raise AuditError("non-array HF column")
    sizes = {len(column) for column in value.values()}
    if len(sizes) != 1:
        raise AuditError("mismatched HF column lengths")
    return [
        {name: column[index] for name, column in value.items()}
        for index in range(sizes.pop())
    ]


def integer(value):
    if type(value) is not int:
        raise AuditError("coordinate must be an exact integer")
    return value


def validate_span(span, tokens, raw, *, nullable=False):
    coords = [
        integer(span[key])
        for key in ("start_token", "end_token", "start_byte", "end_byte")
    ]
    if nullable and coords == [-1] * 4:
        return None
    start, end, left, right = coords
    if not (0 <= start < end <= len(tokens) and 0 <= left < right <= len(raw)):
        raise AuditError("span coordinate bounds are invalid")
    if left != tokens[start]["start_byte"] or right != tokens[end - 1]["end_byte"]:
        raise AuditError(
            "span byte coordinates disagree with official token boundaries"
        )
    raw[left:right].decode("utf-8", errors="strict")
    return start, end


def project_span(span, bounds, mapping, tokens, raw, text):
    if bounds is None:
        return None
    start, end = bounds
    visible = [index for index in range(start, end) if mapping[index] is not None]
    removed = [index for index in range(start, end) if mapping[index] is None]
    if not visible:
        return dict(
            original=span,
            retained=False,
            crosses_removed_markup=bool(removed),
            projection_ambiguous=True,
            char_span=None,
        )
    left, right = mapping[visible[0]][0], mapping[visible[-1]][1]
    projected = text[left:right]
    expected = " ".join(tokens[index]["token"] for index in visible)
    if projected != expected:
        raise AuditError("visible evidence projection is not exact")
    return dict(
        original=span,
        retained=True,
        char_span=[left, right],
        visible_token_indices=visible,
        removed_markup_indices=removed,
        crosses_removed_markup=bool(removed),
        projection_ambiguous=visible[0] != start or visible[-1] != end - 1,
        projected_text_sha256=sha(projected.encode()),
        original_html_span_sha256=sha(raw[span["start_byte"] : span["end_byte"]]),
    )


def extract_record(row):
    """Keep every visible official token; preserve original HTML/spans separately."""
    example_id = row["id"]
    if not isinstance(example_id, str) or str(int(example_id)) != example_id:
        raise AuditError("example ID is not an exact decimal string")
    document = row["document"]
    raw = document["html"].encode("utf-8")
    tokens = struct_rows(document["tokens"])
    if not tokens:
        raise AuditError("document has no official tokens")
    pieces, mapping, offset, last, normalized = [], [], 0, 0, 0
    for token in tokens:
        left, right = integer(token["start_byte"]), integer(token["end_byte"])
        if (
            not (last <= left < right <= len(raw))
            or type(token["is_html"]) is not bool
            or not isinstance(token["token"], str)
        ):
            raise AuditError("official document token bounds/HTML flag/text invalid")
        original = raw[left:right].decode("utf-8", errors="strict")
        normalized += int(original != token["token"])
        last = right
        if token["is_html"]:
            mapping.append(None)
        else:
            if not token["token"]:
                raise AuditError("empty visible official token")
            if pieces:
                offset += 1
            mapping.append([offset, offset + len(token["token"])])
            offset += len(token["token"])
            pieces.append(token["token"])
    text = " ".join(pieces)
    if not text:
        raise AuditError("whole document has no visible text")
    candidates = struct_rows(row["long_answer_candidates"])
    for candidate in candidates:
        validate_span(candidate, tokens, raw)
    annotations, valid_short_votes, yes_no = [], 0, Counter()
    evidence_complete = True
    for annotation in struct_rows(row["annotations"]):
        aid = annotation["id"]
        if not isinstance(aid, str) or str(int(aid)) != aid:
            raise AuditError("annotation ID is not an exact decimal string")
        label = annotation["yes_no_answer"]
        if type(label) is not int or label not in (-1, 0, 1):
            raise AuditError("unknown yes/no enum")
        yes_no[{-1: "NONE", 0: "NO", 1: "YES"}[label]] += 1
        long_span = annotation["long_answer"]
        long_bounds = validate_span(long_span, tokens, raw, nullable=True)
        candidate_index = integer(long_span["candidate_index"])
        if long_bounds is None:
            if candidate_index != -1:
                raise AuditError("null long answer has a candidate index")
        elif not 0 <= candidate_index < len(candidates) or any(
            long_span[key] != candidates[candidate_index][key]
            for key in ("start_token", "end_token", "start_byte", "end_byte")
        ):
            raise AuditError("long-answer candidate reference mismatch")
        long_projection = project_span(
            long_span, long_bounds, mapping, tokens, raw, text
        )
        short_projections = []
        for short in struct_rows(annotation["short_answers"]):
            bounds = validate_span(short, tokens, raw)
            if (
                long_bounds is None
                or not long_bounds[0] <= bounds[0] < bounds[1] <= long_bounds[1]
                or label != -1
            ):
                raise AuditError(
                    "short span is not contained or compatible with yes/no"
                )
            short_projections.append(
                project_span(short, bounds, mapping, tokens, raw, text)
            )
        if label != -1 and long_bounds is None:
            raise AuditError("yes/no label has no supporting long span")
        projections = ([long_projection] if long_projection else []) + short_projections
        evidence_complete &= all(projection["retained"] for projection in projections)
        short_certified = bool(short_projections) and all(
            span["retained"] and not span["projection_ambiguous"]
            for span in short_projections
        )
        valid_short_votes += int(short_certified)
        annotations.append(
            dict(
                original=annotation,
                long_projection=long_projection,
                short_projections=short_projections,
                certified_short_annotation=short_certified,
            )
        )
    article, title, unresolved = article_identity(document["url"], document["title"])
    return dict(
        example_id=example_id,
        document=document,
        original_row_sha256=sha(canonical_json(row).encode()),
        document_sha256=sha(canonical_json(document).encode()),
        text=text,
        visible_text_sha256=sha(text.encode()),
        token_to_character=mapping,
        structural_text=" ".join(token["token"].replace(" ", "_") for token in tokens),
        article=article,
        title=title,
        unresolved_identity=unresolved,
        html_characters=len(document["html"]),
        html_utf8_bytes=len(raw),
        official_tokens=len(tokens),
        visible_tokens=len(pieces),
        structural_tokens=len(tokens) - len(pieces),
        publisher_token_surface_changes=normalized,
        annotations=annotations,
        certified_short_annotation_count=valid_short_votes,
        yes_no_annotation_counts=dict(yes_no),
        evidence_complete=evidence_complete,
        question=row["question"]["text"],
    )


def title_key(value):
    value = unicodedata.normalize("NFC", " ".join(value.replace("_", " ").split()))
    return value[:1].upper() + value[1:]


def article_identity(url, title):
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    if host.startswith("www."):
        host = host[4:]
    host = host.replace(".m.wikipedia.org", ".wikipedia.org")
    raw_title = (
        unquote(parsed.path[len("/wiki/") :])
        if parsed.path.startswith("/wiki/")
        else parse_qs(parsed.query).get("title", [""])[0]
    )
    url_title, declared_title = title_key(raw_title), title_key(title)
    trusted_host = host == "wikipedia.org" or host.endswith(".wikipedia.org")
    unresolved = (
        not trusted_host
        or not url_title
        or not declared_title
        or url_title != declared_title
    )
    article = host + ":" + url_title if trusted_host and url_title else ""
    title = host + ":" + declared_title if trusted_host and declared_title else ""
    return article, title, unresolved


def length_eligibility(
    target_total, source_total, source_limit, short_votes, evidence_complete
):
    answer = {}
    for budget in (16384, 32768):
        reasons = []
        if target_total > budget:
            reasons.append("full_document_over_target_budget")
        if target_total * 10 < budget * 9:
            reasons.append("below_locked_90_percent_total_band")
        if source_total > source_limit:
            reasons.append("full_document_over_source_limit")
        if short_votes < 2:
            reasons.append("fewer_than_two_certified_short_span_annotations")
        if not evidence_complete:
            reasons.append("human_evidence_not_fully_projected")
        answer[str(budget)] = dict(
            provisionally_eligible=not reasons,
            reasons=reasons,
            target_total_with_reserve=target_total,
            source_total_with_reserve=source_total,
        )
    return answer


def tokenizer_span(offsets, left, right):
    selected = [
        index
        for index, (start, end) in enumerate(offsets)
        if start < right and end > left or start == end and left <= start < right
    ]
    return (
        dict(
            first=selected[0],
            last_exclusive=selected[-1] + 1,
            token_count=len(selected),
        )
        if selected
        else None
    )


def query_text(question):
    if not isinstance(question, str) or not question.strip():
        raise AuditError("question must be nonempty text")
    return PROMPT.replace("{question}", question)


def analyze_record(record, runtimes, adapter, source_limit):
    text, query = record["text"], query_text(record["question"])
    lengths, offsets = {}, {}
    for name, (tokenizer, protocol) in runtimes.items():
        ids, spans = adapter.encode_with_offsets(tokenizer, text)
        query_ids, _ = adapter.encode_with_offsets(tokenizer, query)
        structural_ids, _ = adapter.encode_with_offsets(
            tokenizer, record["structural_text"]
        )
        offsets[name] = spans
        lengths[name] = dict(
            document_tokens=len(ids),
            query_tokens=len(query_ids),
            structural_representation_tokens=len(structural_ids),
            framed_input_tokens=len(protocol.assemble(ids, query_ids)),
            total_with_reserve=len(protocol.assemble(ids, query_ids)) + 256,
            complex_nfc_boundary_metadata=getattr(spans, "certified_source_ends", None)
            is not None,
        )
    aligned = adapter.boundary_alignment(offsets["source"], offsets["target"])
    if len(aligned) != lengths["target"]["document_tokens"]:
        raise AuditError("tokenizer alignment does not cover the whole document")
    for annotation in record["annotations"]:
        for projection in [
            annotation["long_projection"],
            *annotation["short_projections"],
        ]:
            if projection and projection["retained"]:
                projection["tokenizer_spans"] = {
                    name: tokenizer_span(spans, *projection["char_span"])
                    for name, spans in offsets.items()
                }
                if any(
                    value is None for value in projection["tokenizer_spans"].values()
                ):
                    raise AuditError("evidence has no actual tokenizer span")
    record["lengths"] = lengths
    record["alignment_length"] = len(aligned)
    record["eligibility"] = length_eligibility(
        lengths["target"]["total_with_reserve"],
        lengths["source"]["total_with_reserve"],
        source_limit,
        record["certified_short_annotation_count"],
        record["evidence_complete"],
    )
    if record["unresolved_identity"]:
        for item in record["eligibility"].values():
            item["provisionally_eligible"] = False
            item["reasons"].append("article_identity_requires_review")
    return record


def open_database(path):
    db = sqlite3.connect(path)
    db.execute("PRAGMA journal_mode=DELETE")
    db.execute("PRAGMA synchronous=FULL")
    db.execute("PRAGMA cache_size=-16384")
    db.execute(
        "CREATE TABLE IF NOT EXISTS state (key TEXT PRIMARY KEY, value TEXT NOT NULL)"
    )
    db.execute(
        "CREATE TABLE IF NOT EXISTS documents (sha TEXT PRIMARY KEY, payload BLOB NOT NULL)"
    )
    db.execute(
        "CREATE TABLE IF NOT EXISTS records (shard INTEGER, ordinal INTEGER, example_id TEXT UNIQUE, "
        "raw_sha TEXT, document_sha TEXT, article TEXT, title TEXT, visible_sha TEXT, report TEXT, "
        "PRIMARY KEY(shard,ordinal))"
    )
    db.commit()
    return db


def state_get(db, key, default=None):
    row = db.execute("SELECT value FROM state WHERE key=?", (key,)).fetchone()
    return json.loads(row[0]) if row else default


def state_set(db, key, value):
    db.execute(
        "INSERT OR REPLACE INTO state VALUES (?,?)", (key, canonical_json(value))
    )


def lock_policy(work, db, policy):
    payload = canonical_json(policy).encode()
    path = work / "audit-policy.json"
    if path.exists():
        if path.read_bytes() != payload:
            raise AuditError("locked policy differs; new work directory required")
    else:
        with path.open("xb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
    prior = state_get(db, "policy_sha256")
    if prior is not None and prior != sha(payload):
        raise AuditError("database policy identity mismatch")
    with db:
        state_set(db, "policy_sha256", sha(payload))


class Budget:
    def __init__(self, work, db, stage):
        self.work, self.db, self.stage = work, db, stage
        self.previous = state_get(db, "active_seconds", 0.0)
        self.started = time.monotonic()
        self.last_accounting = self.started
        self.limit = (
            LIMITS["pilot_seconds"]
            if stage == "pilot"
            else LIMITS["cumulative_seconds"]
        )

    def charge_time(self):
        now = time.monotonic()
        elapsed = self.previous + now - self.started
        with self.db:
            state_set(self.db, "active_seconds", elapsed)
        self.last_accounting = now
        return elapsed

    def check(self, pending_disk=0, *, finalizing=False, terminal=False):
        import psutil

        # Reserve five seconds for summary work, and its last second for a
        # small terminal receipt. Both remain inside the original stage cap.
        deadline = self.limit - (0 if terminal else 1 if finalizing else 5)
        now = time.monotonic()
        elapsed = self.previous + now - self.started
        # Frequent per-record finalizer checks need not fsync the same ledger
        # thousands of times. Explicit final charges always persist immediately.
        if now - self.last_accounting >= 1:
            self.charge_time()
        if elapsed >= deadline:
            raise ResourceStop("cumulative wall-clock stage cap reached")
        if psutil.Process().memory_info().rss > LIMITS["rss_bytes"]:
            raise ResourceStop("RSS cap reached")
        occupied = sum(
            path.stat().st_size for path in self.work.rglob("*") if path.is_file()
        )
        if occupied + pending_disk + (0 if terminal else 16384) > LIMITS["disk_bytes"]:
            raise ResourceStop("working-directory disk cap reached")

    def reserve_download(self, count):
        used = state_get(self.db, "charged_download_bytes", 0)
        if used + count > LIMITS["download_bytes"]:
            raise ResourceStop("download byte cap reached")
        # Charge before reading; interruption may overcount, never undercount.
        with self.db:
            state_set(self.db, "charged_download_bytes", used + count)


def download_object(item, directory, budget, opener=urlopen):
    destination = directory / Path(item["path"]).name
    expected = item["expected_content_sha256_from_lfs"]
    if destination.exists():
        if (
            destination.is_symlink()
            or destination.stat().st_size != item["size_bytes"]
            or file_sha(destination) != expected
        ):
            raise AuditError(
                "existing full Parquet content differs from pinned LFS SHA256"
            )
        return dict(
            path=str(destination),
            bytes=destination.stat().st_size,
            observed_sha256=expected,
            expected_content_sha256_from_lfs=expected,
            verified=True,
        )
    partial = destination.with_suffix(".parquet.part")
    if partial.is_symlink():
        raise AuditError("partial download cannot be a symlink")
    start = partial.stat().st_size if partial.exists() else 0
    if start > item["size_bytes"]:
        raise AuditError("partial download larger than expected object")
    if start < item["size_bytes"]:
        budget.check(pending_disk=min(CHUNK, item["size_bytes"] - start))
        headers = {"Accept-Encoding": "identity"}
        if start:
            headers["Range"] = f"bytes={start}-"
        with opener(Request(item["url"], headers=headers), timeout=30) as response:
            if response.status != (206 if start else 200):
                raise AuditError(
                    "unexpected HTTP status; response is not a dataset file"
                )
            if (
                start
                and response.headers.get("Content-Range")
                != f"bytes {start}-{item['size_bytes'] - 1}/{item['size_bytes']}"
            ):
                raise AuditError("partial HTTP range does not match pinned object")
            if (
                int(response.headers.get("Content-Length", "-1"))
                != item["size_bytes"] - start
            ):
                raise AuditError("HTTP content length differs from pinned full object")
            with partial.open("ab") as stream:
                while start < item["size_bytes"]:
                    amount = min(CHUNK, item["size_bytes"] - start)
                    budget.check(pending_disk=amount)
                    budget.reserve_download(amount)
                    data = response.read(amount)
                    if not data:
                        raise AuditError(
                            "HTTP download ended before expected object size"
                        )
                    stream.write(data)
                    stream.flush()
                    os.fsync(stream.fileno())
                    start += len(data)
    if file_sha(partial) != expected:
        raise AuditError(
            "downloaded Parquet SHA256 differs from pinned LFS content hash"
        )
    partial.replace(destination)
    return dict(
        path=str(destination),
        bytes=start,
        observed_sha256=expected,
        expected_content_sha256_from_lfs=expected,
        verified=True,
    )


def commit_record(db, shard, ordinal, row, record):
    raw_sha = sha(canonical_json(row).encode())
    existing = db.execute(
        "SELECT raw_sha FROM records WHERE example_id=?", (row["id"],)
    ).fetchone()
    if existing:
        if existing[0] != raw_sha:
            raise AuditError("duplicate example ID has inconsistent source records")
        raise AuditError("duplicate example ID occurs at a second corpus position")
    document_sha = record.get("document_sha256", "")
    report = {
        key: value
        for key, value in record.items()
        if key not in ("document", "text", "structural_text", "token_to_character")
    }
    with db:
        if document_sha:
            payload = zlib.compress(
                canonical_json(
                    dict(
                        document=record["document"],
                        text=record["text"],
                        token_to_character=record["token_to_character"],
                    )
                ).encode()
            )
            db.execute(
                "INSERT OR IGNORE INTO documents VALUES (?,?)", (document_sha, payload)
            )
        db.execute(
            "INSERT INTO records VALUES (?,?,?,?,?,?,?,?,?)",
            (
                shard,
                ordinal,
                row["id"],
                raw_sha,
                document_sha,
                record.get("article", ""),
                record.get("title", ""),
                record.get("visible_text_sha256", ""),
                canonical_json(report),
            ),
        )
        state_set(db, "cursor", [shard, ordinal + 1])


def grouped_summary(db, total_rows, status, check=lambda **kwargs: None):
    parent, keys, groups = {}, {}, {}

    def find(value):
        parent.setdefault(value, value)
        while parent[value] != value:
            parent[value] = parent[parent[value]]
            value = parent[value]
        return value

    # Only compact grouping keys survive the first pass. Report payloads are
    # read and released one at a time in the second pass.
    count = db.execute("SELECT COUNT(*) FROM records").fetchone()[0]
    for example, article, title, content in db.execute(
        "SELECT example_id,article,title,visible_sha FROM records"
    ):
        check()
        for key in [("article", article), ("article", title), ("content", content)]:
            if key[1]:
                if key in keys:
                    parent[find(example)] = find(keys[key])
                keys[key] = example
        find(example)
    counts = {str(b): set() for b in (16384, 32768)}
    reasons, yes_no, histograms = Counter(), Counter(), Counter()
    errors, annotations = 0, 0
    for example, article, title, payload in db.execute(
        "SELECT example_id,article,title,report FROM records"
    ):
        check()
        report = json.loads(payload)
        root = find(example)
        group = groups.setdefault(
            root, dict(example_ids=[], articles=set(), titles=set())
        )
        group["example_ids"].append(example)
        group["articles"].add(article)
        group["titles"].add(title)
        errors += int("error" in report)
        yes_no.update(report.get("yes_no_annotation_counts", {}))
        annotations += report.get("certified_short_annotation_count", 0)
        for budget, item in report.get("eligibility", {}).items():
            if item["provisionally_eligible"]:
                counts[budget].add(root)
            reasons.update(budget + ":" + reason for reason in item["reasons"])
        length = report.get("lengths", {}).get("target", {}).get("total_with_reserve")
        if length is not None:
            bin_end = next(
                (
                    bound
                    for bound in (4096, 8192, 14746, 16384, 29492, 32768, 40960, 65536)
                    if length <= bound
                ),
                "overflow",
            )
            histograms[str(bin_end)] += 1
    group_rows = []
    for item in groups.values():
        check()
        group_rows.append(
            dict(
                cluster_id=sha("\n".join(sorted(item["example_ids"])).encode()),
                example_ids=sorted(item["example_ids"]),
                articles=sorted(item["articles"]),
                titles=sorted(item["titles"]),
            )
        )
    return dict(
        status=status,
        scanned_records=count,
        expected_records=total_rows,
        unprocessed_records=total_rows - count,
        complete=count == total_rows,
        record_integrity_errors=errors,
        provisional_unique_document_clusters={b: len(v) for b, v in counts.items()},
        cross_budget_cluster_overlap=len(counts["16384"] & counts["32768"]),
        exclusion_reasons=dict(reasons),
        yes_no_annotation_counts=dict(yes_no),
        certified_short_annotation_votes=annotations,
        target_total_length_histogram=dict(histograms),
        clusters=group_rows,
        disjointness_certified=False,
        near_duplicate_review_pending=True,
        final_split_created=False,
        scoring_contract_reviewed=False,
        adequacy_claimed=False,
        ready_for_model_evaluation=False,
        model_outcomes_read=False,
        gpu_work_performed=False,
    )


def finalize(work, db, budget, status, error):
    """Bound detailed finalization; preserve primary errors and a small receipt."""
    terminal = dict(
        status=status,
        error=error[:4096] if error else None,
        summary_complete=False,
        policy_sha256=state_get(db, "policy_sha256"),
        cursor=state_get(db, "cursor", [0, 0]),
        charged_download_bytes=state_get(db, "charged_download_bytes", 0),
        execution_stage=budget.stage,
        final_split_created=False,
        adequacy_claimed=False,
        ready_for_model_evaluation=False,
        gpu_work_performed=False,
        model_outcomes_read=False,
    )
    terminal_path = work / "terminal-status.json"
    summary = terminal.copy()

    def check(**kwargs):
        budget.check(finalizing=True, **kwargs)

    try:
        terminal["active_seconds"] = budget.charge_time()
        # The compact status precedes potentially expensive report aggregation.
        atomic_json(terminal_path, terminal, check=check)
        summary = grouped_summary(db, 7830, status, check=check)
        summary.update(terminal, summary_complete=True)
        atomic_json(work / "dev-full-document-eligibility.json", summary, check=check)
        check()
    except BaseException as exc:
        # An interrupted summary never replaces the scientific or primary
        # execution failure with an unrelated finalization exception.
        summary = terminal.copy()
        summary["finalization_error"] = repr(exc)[:4096]
        summary["status"] = "failed" if error else "resource_limit_incomplete"
    finally:
        # Last-second reserve is solely for a tiny durable terminal receipt and
        # accounting. Keep the hard stage alarm armed through these writes.
        try:
            summary["active_seconds"] = budget.charge_time()
            compact = {
                key: value
                for key, value in summary.items()
                if key in terminal or key == "finalization_error"
            }
            atomic_json(
                terminal_path,
                compact,
                check=lambda **kw: budget.check(terminal=True, **kw),
            )
            summary["active_seconds"] = budget.charge_time()
        except BaseException as exc:
            summary["terminal_write_error"] = repr(exc)[:4096]
            summary["summary_complete"] = False
            summary["status"] = (
                "resource_limit_incomplete"
                if isinstance(exc, (ResourceStop, MemoryError)) and not error
                else "failed"
            )
    return summary


def scan(manifest, paths, db, budget, process, stage):
    import pyarrow.parquet as pq

    cursor = state_get(db, "cursor", [0, 0])
    count = db.execute("SELECT COUNT(*) FROM records").fetchone()[0]
    for shard, (item, path) in enumerate(zip(manifest["files"], paths, strict=True)):
        if shard < cursor[0]:
            continue
        parquet = pq.ParquetFile(path)
        if parquet.metadata.num_rows != item["rows_from_parquet_footer"]:
            raise AuditError("pinned Parquet row count mismatch")
        for ordinal, batch in enumerate(
            parquet.iter_batches(batch_size=1, use_threads=False)
        ):
            if shard == cursor[0] and ordinal < cursor[1]:
                continue
            if stage == "pilot" and count >= LIMITS["pilot_records"]:
                return "pilot_complete"
            budget.check()
            row = batch.to_pylist()[0]
            try:
                record = process(row)
            except (AuditError, UnicodeError, KeyError, TypeError) as exc:
                record = dict(
                    example_id=row.get("id"), error=type(exc).__name__ + ": " + str(exc)
                )
            # Reserve for compressed document/annotation sidecars and SQLite
            # rollback journal. Fails conservatively before an oversized write.
            budget.check(pending_disk=4 * len(canonical_json(record).encode()) + CHUNK)
            commit_record(db, shard, ordinal, row, record)
            count += 1
        with db:
            state_set(db, "cursor", [shard + 1, 0])
    return "complete"


def load_runtime(source, target, campaign_source):
    import importlib.metadata as metadata
    import pyarrow
    from transformers import AutoTokenizer, MistralCommonBackend

    pyarrow.set_cpu_count(2)
    pyarrow.set_io_thread_count(2)
    if source.name != SOURCE_REVISION or target.name != TARGET_REVISION:
        raise AuditError("tokenizer paths must identify the pinned model revisions")
    loaded = {}
    for name, expected in ADAPTER_HASHES.items():
        path = campaign_source / name
        if file_sha(path) != expected:
            raise AuditError("campaign framing/alignment adapter changed")
        module_name = "nq_audit_" + path.stem
        spec = importlib.util.spec_from_file_location(module_name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        spec.loader.exec_module(module)
        loaded[path.stem] = module
    tokenizers = dict(
        source=AutoTokenizer.from_pretrained(source, local_files_only=True),
        target=MistralCommonBackend.from_pretrained(target, local_files_only=True),
    )
    runtimes = {
        name: (tokenizer, loaded["chat_protocol"].ChatProtocol.build(tokenizer))
        for name, tokenizer in tokenizers.items()
    }
    config = json.loads((source / "config.json").read_text())
    source_limit = config["max_position_embeddings"]
    if type(source_limit) is not int or source_limit != 40960:
        raise AuditError(
            "pinned source configuration no longer has the reviewed 40960 limit"
        )
    assets = {}
    for name, directory in [("source", source), ("target", target)]:
        selected = sorted(
            path
            for path in directory.iterdir()
            if path.is_file()
            and (
                path.suffix in (".json", ".jinja", ".txt")
                or path.name in ("tokenizer.model", "tekken.json")
            )
        )
        assets[name] = {path.name: file_sha(path) for path in selected}
    identities = dict(
        paths=dict(source=str(source), target=str(target)),
        assets_sha256=assets,
        packages={
            name: metadata.version(name)
            for name in (
                "transformers",
                "tokenizers",
                "mistral-common",
                "pyarrow",
                "psutil",
            )
        },
        classes={
            name: type(tokenizer).__name__ for name, tokenizer in tokenizers.items()
        },
        normalizers={
            name: str(
                getattr(
                    getattr(tokenizer, "backend_tokenizer", None), "normalizer", None
                )
            )
            for name, tokenizer in tokenizers.items()
        },
        framing={
            name: dict(
                front=list(protocol.front),
                back=list(protocol.back),
                thinking_disabled=protocol.thinking_disabled,
            )
            for name, (_, protocol) in runtimes.items()
        },
    )
    return runtimes, loaded["tokenization"], source_limit, identities


def make_policy(identities, source_limit):
    return dict(
        version="nq-whole-visible-v001",
        manifest_sha256=MANIFEST_SHA,
        operator_sha256=file_sha(Path(__file__)),
        adapter_sha256=ADAPTER_HASHES,
        tokenizer_identity=identities,
        source_limit=source_limit,
        serialization="all non-HTML official NQ tokens, unchanged surfaces, joined by one ASCII space",
        serialization_is_official_html=False,
        official_token_and_byte_coordinates_preserved=True,
        target_budgets=[16384, 32768],
        total_band_inclusive=[0.9, 1.0],
        reserve=256,
        fixed_provisional_prompt=PROMPT,
        framing="separately encoded complete document and query, pinned front/back",
        minimum_nonempty_short_span_annotations=2,
        yes_no_reported_separately=True,
        short_markup_boundary_ambiguity_excluded=True,
        short_span_set_validation="independent spans; official order/multiplicity agnostic; original lists preserved",
        long_markup_boundary_ambiguity_reported=True,
        no_truncation=True,
        no_windows=True,
        no_padding=True,
        limits=LIMITS,
        scoring_status="provisional exact quote+occurrence adapter not yet validated; not generated-text EM",
        postprocessing="same document-assisted adapter for all arms; document+sidecar+prediction only, never gold",
        planned_metric="official short-answer fixed-decision recall on >=2 extractive annotation cohort; no optimized confidence threshold",
        no_model_outcomes=True,
        no_final_split=True,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=("pilot", "full"))
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path(__file__).with_name("hf-pinned-dev-object-manifest.json"),
    )
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--campaign-source", type=Path, required=True)
    args = parser.parse_args(argv)
    os.environ.update(
        CUDA_VISIBLE_DEVICES="",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
        OMP_NUM_THREADS="2",
        MKL_NUM_THREADS="2",
        OPENBLAS_NUM_THREADS="2",
        RAYON_NUM_THREADS="2",
    )
    if hasattr(os, "sched_getaffinity"):
        os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:2])
    # Address-space bound is intentionally stricter than RSS and may refuse a
    # runtime with large virtual mappings; never loosen it after seeing counts.
    resource.setrlimit(
        resource.RLIMIT_AS,
        (LIMITS["address_space_bytes"], LIMITS["address_space_bytes"]),
    )
    args.work_dir.mkdir(parents=True, exist_ok=True)
    if args.work_dir.is_symlink():
        raise AuditError("work directory cannot be a symlink")
    with (args.work_dir / "audit.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        db = open_database(args.work_dir / "audit.sqlite")
        budget = Budget(args.work_dir, db, args.stage)
        status, error = "failed", None

        def stop(*unused):
            raise ResourceStop("operator interrupted or wall-clock alarm reached")

        signal.signal(signal.SIGTERM, stop)
        signal.signal(signal.SIGALRM, stop)
        signal.setitimer(
            signal.ITIMER_REAL, max(0.001, budget.limit - 5 - budget.previous)
        )
        try:
            if args.stage == "full" and state_get(db, "pilot_recorded") is not True:
                raise AuditError(
                    "full scan requires a recorded pilot; inspect it before explicitly selecting full"
                )
            manifest = load_manifest(args.manifest)
            runtimes, adapter, source_limit, identities = load_runtime(
                args.source, args.target, args.campaign_source
            )
            lock_policy(args.work_dir, db, make_policy(identities, source_limit))
            directory = args.work_dir / "objects"
            directory.mkdir(exist_ok=True)
            receipts = [
                download_object(item, directory, budget) for item in manifest["files"]
            ]
            atomic_json(
                args.work_dir / "dataset-object-manifest.json",
                dict(
                    manifest_sha256=MANIFEST_SHA,
                    files=receipts,
                    all_seven_lfs_hashes_verified=True,
                ),
            )
            # No eligibility is examined until all seven full-file hashes pass.
            status = scan(
                manifest,
                [Path(row["path"]) for row in receipts],
                db,
                budget,
                lambda row: analyze_record(
                    extract_record(row), runtimes, adapter, source_limit
                ),
                args.stage,
            )
        except (ResourceStop, MemoryError) as exc:
            db.rollback()
            status, error = "resource_limit_incomplete", repr(exc)
        except BaseException as exc:
            db.rollback()
            error = repr(exc)
            raise
        finally:
            # Switch the early work alarm to the remaining summary budget;
            # resource checks reserve its final second for the terminal receipt.
            signal.setitimer(
                signal.ITIMER_REAL, max(0.001, budget.limit - budget.charge_time())
            )
            elapsed = budget.charge_time()
            if args.stage == "pilot" and (
                status == "pilot_complete"
                or status == "resource_limit_incomplete"
                and elapsed >= LIMITS["pilot_seconds"] - 5
            ):
                with db:
                    state_set(db, "pilot_recorded", True)
            summary = finalize(args.work_dir, db, budget, status, error)
            status = summary["status"]
            db.close()
            signal.setitimer(signal.ITIMER_REAL, 0)
        return 0 if status in ("complete", "pilot_complete") else 2


if __name__ == "__main__":
    raise SystemExit(main())
