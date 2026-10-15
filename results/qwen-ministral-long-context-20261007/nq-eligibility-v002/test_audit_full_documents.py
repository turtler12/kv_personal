"""Offline tests using synthetic records and the previously saved fixed sample."""

import copy
import importlib.util
import io
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

HERE = Path(__file__).parent
SPEC = importlib.util.spec_from_file_location(
    "nq_whole_audit", HERE / "audit_full_documents.py"
)
audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit)


def example(
    identifier="1", title="Article", url="https://en.wikipedia.org/wiki/Article"
):
    pieces = ["<P>", "Café", "and", "tea", "</P>"]
    html = " ".join(pieces)
    tokens, offset = [], 0
    for text in pieces:
        end = offset + len(text.encode())
        tokens.append(
            dict(
                token=text,
                is_html=text.startswith("<"),
                start_byte=offset,
                end_byte=end,
            )
        )
        offset = end + 1

    def span(start, end):
        return dict(
            start_token=start,
            end_token=end,
            start_byte=tokens[start]["start_byte"],
            end_byte=tokens[end - 1]["end_byte"],
        )

    long_span = dict(span(0, 5), candidate_index=0)
    annotations = [
        dict(
            id=str(index),
            long_answer=copy.deepcopy(long_span),
            short_answers=[span(1, 2), span(3, 4)],
            yes_no_answer=-1,
        )
        for index in (10, 11)
    ]
    return dict(
        id=identifier,
        document=dict(title=title, url=url, html=html, tokens=tokens),
        question=dict(text="Which drinks?", tokens=["Which", "drinks", "?"]),
        long_answer_candidates=[dict(span(0, 5), top_level=True)],
        annotations=annotations,
    )


def test_visible_serialization_unicode_multiple_spans_and_original_immutability():
    row = example()
    original = copy.deepcopy(row)
    result = audit.extract_record(row)
    assert row == original
    assert result["text"] == "Café and tea"
    assert result["token_to_character"] == [None, [0, 4], [5, 8], [9, 12], None]
    assert result["certified_short_annotation_count"] == 2
    assert result["evidence_complete"] is True
    assert result["annotations"][0]["long_projection"]["crosses_removed_markup"] is True
    assert result["annotations"][0]["long_projection"]["projection_ambiguous"] is True
    assert [s["char_span"] for s in result["annotations"][0]["short_projections"]] == [
        [0, 4],
        [9, 12],
    ]
    assert (
        result["annotations"][0]["short_projections"][0]["original"]["end_byte"]
        - result["annotations"][0]["short_projections"][0]["original"]["start_byte"]
        == 5
    )


def test_fixed_research_sample_roundtrip_projection_without_eligibility_scan():
    row = json.loads((HERE / "hf-recovery-row-zero.body").read_text())["rows"][0]["row"]
    result = audit.extract_record(row)
    assert result["example_id"] == "-5501481664893105662"
    assert result["official_tokens"] == 12714
    assert len(result["annotations"]) == 5
    assert result["publisher_token_surface_changes"] > 0
    assert "eligibility" not in result  # No model tokenizer or corpus scan is used.
    assert all(
        s["retained"] for a in result["annotations"] for s in a["short_projections"]
    )


def test_official_span_set_order_and_duplicate_multiplicity_preserve_annotations():
    row = example()
    for annotation in row['annotations']:
        spans = annotation['short_answers']
        annotation['short_answers'] = [spans[1], spans[0], copy.deepcopy(spans[1])]
    original = copy.deepcopy(row)
    result = audit.extract_record(row)
    assert row == original
    assert result['certified_short_annotation_count'] == 2
    assert result['annotations'][0]['original'] == original['annotations'][0]
    assert [x['char_span'] for x in result['annotations'][0]['short_projections']] == [[9, 12], [0, 4], [9, 12]]


def test_official_overlapping_spans_are_preserved_not_merged():
    row = example()
    tokens = row['document']['tokens']
    for annotation in row['annotations']:
        first, last = annotation['short_answers']
        first.update(end_token=3, end_byte=tokens[2]['end_byte'])
        last.update(start_token=2, start_byte=tokens[2]['start_byte'])
    original = copy.deepcopy(row)
    result = audit.extract_record(row)
    assert row == original
    assert result['certified_short_annotation_count'] == 2
    assert [x['char_span'] for x in result['annotations'][0]['short_projections']] == [[0, 8], [5, 12]]


def test_table_tag_spaces_preserved_in_provenance_but_not_visible_input():
    row = example()
    row["document"]["tokens"][0]["token"] = "<Td colspan=2>"
    result = audit.extract_record(row)
    assert result["text"] == "Café and tea"
    assert "<Td_colspan=2>" in result["structural_text"]
    assert result["document"]["tokens"][0]["token"] == "<Td colspan=2>"
    assert result["publisher_token_surface_changes"] == 1


def test_nulls_and_yes_no_reported_separately_from_short_votes():
    row = example()
    row["annotations"][0]["short_answers"] = []
    row["annotations"][0]["yes_no_answer"] = 1
    row["annotations"][1]["short_answers"] = []
    row["annotations"][1]["long_answer"] = dict(
        start_token=-1, end_token=-1, start_byte=-1, end_byte=-1, candidate_index=-1
    )
    result = audit.extract_record(row)
    assert result["certified_short_annotation_count"] == 0
    assert result["yes_no_annotation_counts"] == {"YES": 1, "NONE": 1}
    eligibility = audit.length_eligibility(16000, 16000, 40960, 0, True)
    assert (
        "fewer_than_two_certified_short_span_annotations"
        in eligibility["16384"]["reasons"]
    )


def test_short_span_with_deleted_boundary_markup_is_flagged_and_not_counted():
    row = example()
    short = row["annotations"][0]["short_answers"][0]
    short.update(start_token=0, start_byte=0)
    result = audit.extract_record(row)
    assert result["certified_short_annotation_count"] == 1
    assert (
        result["annotations"][0]["short_projections"][0]["projection_ambiguous"] is True
    )


@pytest.mark.parametrize(
    "damage",
    ["byte", "token", "candidate", "unicode", "enum", "short-with-yes", "float"],
)
def test_invalid_evidence_fails_closed(damage):
    row = example()
    if damage == "byte":
        row["annotations"][0]["short_answers"][0]["end_byte"] -= 1
    elif damage == "token":
        row["annotations"][0]["short_answers"][0]["end_token"] = 999
    elif damage == "candidate":
        row["annotations"][0]["long_answer"]["candidate_index"] = 9
    elif damage == "unicode":
        row["document"]["tokens"][1]["end_byte"] -= 1
    elif damage == "enum":
        row["annotations"][0]["yes_no_answer"] = 3
    elif damage == "short-with-yes":
        row["annotations"][0]["yes_no_answer"] = 0
    else:
        row["annotations"][0]["short_answers"][0]["start_token"] = 1.0
    with pytest.raises((audit.AuditError, UnicodeError)):
        audit.extract_record(row)


def test_struct_column_lengths_and_ids_are_not_lossy():
    with pytest.raises(audit.AuditError):
        audit.struct_rows(dict(a=[1], b=[]))
    row = example("18446744073709551699")
    assert audit.extract_record(row)["example_id"] == row["id"]


def test_canonical_article_revisions_mobile_urls_and_unicode():
    variants = [
        (
            "https://en.wikipedia.org/wiki/caf%C3%A9_article?oldid=5#Section",
            "Café article",
        ),
        (
            "https://en.m.wikipedia.org/w/index.php?title=Caf%C3%A9_article&oldid=6",
            "Cafe\u0301 article",
        ),
    ]
    keys = [audit.article_identity(url, title) for url, title in variants]
    assert (
        keys[0]
        == keys[1]
        == ("en.wikipedia.org:Café article", "en.wikipedia.org:Café article", False)
    )
    assert audit.article_identity("https://evil.example/wiki/Article", "Article")[2]


def test_exact_inclusive_band_and_source_limit_use_framed_totals():
    assert audit.length_eligibility(14746, 40960, 40960, 2, True)["16384"][
        "provisionally_eligible"
    ]
    assert not audit.length_eligibility(14745, 40960, 40960, 2, True)["16384"][
        "provisionally_eligible"
    ]
    assert audit.length_eligibility(16384, 40960, 40960, 2, True)["16384"][
        "provisionally_eligible"
    ]
    assert not audit.length_eligibility(16385, 40960, 40960, 2, True)["16384"][
        "provisionally_eligible"
    ]
    assert not audit.length_eligibility(32768, 40961, 40960, 2, True)["32768"][
        "provisionally_eligible"
    ]
    assert not audit.length_eligibility(3000, 3000, 40960, 2, True)["32768"][
        "provisionally_eligible"
    ]


class Characters:
    @staticmethod
    def encode_with_offsets(tokenizer, text):
        return list(range(len(text))), [(i, i + 1) for i in range(len(text))]

    @staticmethod
    def boundary_alignment(source, target):
        return list(range(len(target)))


def test_exact_framing_prompt_reserve_and_longer_query_fit():
    protocol = SimpleNamespace(assemble=lambda doc, query: [1, 2, *doc, *query, 3])
    runtimes = dict(source=(None, protocol), target=(None, protocol))
    record = audit.extract_record(example())
    result = audit.analyze_record(record, runtimes, Characters, 40960)
    expected = len(record["text"]) + len(audit.query_text(record["question"])) + 3 + 256
    assert result["lengths"]["target"]["total_with_reserve"] == expected
    assert result["alignment_length"] == len(record["text"])
    # The original query is charged for any future donor; no donor/window is selected here.
    row = example()
    row["question"]["text"] = "Q" * 33000
    too_long = audit.analyze_record(
        audit.extract_record(row), runtimes, Characters, 40960
    )
    assert not too_long["eligibility"]["32768"]["provisionally_eligible"]
    assert too_long["text"] == result["text"]


def test_real_nfc_adapter_retains_original_character_coordinates():
    from tokenizers import Tokenizer, models, normalizers, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    spec = importlib.util.spec_from_file_location(
        "nq_test_alignment", HERE.parent / "tokenization.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    backend = Tokenizer(models.WordLevel({"[UNK]": 0, "AéX": 1}, unk_token="[UNK]"))
    backend.normalizer = normalizers.NFC()
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]")
    _, spans = module.encode_with_offsets(tokenizer, "Ae\u0301X")
    assert spans == [(0, 4)]
    assert audit.tokenizer_span(spans, 1, 3) == dict(
        first=0, last_exclusive=1, token_count=1
    )
    assert module.boundary_alignment(spans, spans) == [0]


def test_policy_is_exclusive_and_resume_refuses_lowered_band(tmp_path):
    db = audit.open_database(tmp_path / "state.sqlite")
    policy = audit.make_policy({"pinned": True}, 40960)
    audit.lock_policy(tmp_path, db, policy)
    audit.lock_policy(tmp_path, db, policy)
    altered = copy.deepcopy(policy)
    altered["total_band_inclusive"] = [0.5, 1.0]
    with pytest.raises(audit.AuditError, match="locked policy"):
        audit.lock_policy(tmp_path, db, altered)
    assert policy["no_final_split"] is True
    db.close()


class NoLimit:
    def __init__(self):
        self.charged = 0

    def check(self, pending_disk=0):
        pass

    def reserve_download(self, count):
        self.charged += count


class Response(io.BytesIO):
    def __init__(self, body, status, headers):
        super().__init__(body)
        self.status = status
        self.headers = headers


def test_download_and_partial_resume_require_status_size_and_lfs_sha(tmp_path):
    body = b"PAR1example-pinned-bodyPAR1"
    item = dict(
        path="dev/part.parquet",
        url="https://example.invalid/pinned",
        size_bytes=len(body),
        expected_content_sha256_from_lfs=audit.sha(body),
    )
    (tmp_path / "part.parquet.part").write_bytes(body[:7])
    budget = NoLimit()

    def opener(request, timeout):
        assert request.headers["Range"] == "bytes=7-"
        return Response(
            body[7:],
            206,
            {
                "Content-Length": str(len(body) - 7),
                "Content-Range": f"bytes 7-{len(body) - 1}/{len(body)}",
            },
        )

    receipt = audit.download_object(item, tmp_path, budget, opener)
    assert (
        receipt["verified"]
        and receipt["observed_sha256"] == item["expected_content_sha256_from_lfs"]
    )
    assert (tmp_path / "part.parquet").read_bytes() == body
    assert budget.charged == len(body) - 7
    audit.download_object(
        item,
        tmp_path,
        budget,
        lambda *a, **kw: pytest.fail("verified file must be reused"),
    )


@pytest.mark.parametrize(
    "status,length,body",
    [(403, "5", b"error"), (200, "5", b"error"), (200, "8", b"bad-data")],
)
def test_http_error_or_changed_content_is_not_accepted_as_dataset(
    tmp_path, status, length, body
):
    item = dict(
        path="dev/x.parquet",
        url="https://example.invalid/pinned",
        size_bytes=8,
        expected_content_sha256_from_lfs=audit.sha(b"expected"),
    )
    with pytest.raises(audit.AuditError):
        audit.download_object(
            item,
            tmp_path,
            NoLimit(),
            lambda *a, **kw: Response(body, status, {"Content-Length": length}),
        )
    assert not (tmp_path / "x.parquet").exists()


def test_download_reservation_enforces_cumulative_cap(tmp_path):
    db = audit.open_database(tmp_path / "state.sqlite")
    budget = audit.Budget(tmp_path, db, "pilot")
    with db:
        audit.state_set(
            db, "charged_download_bytes", audit.LIMITS["download_bytes"] - 1
        )
    with pytest.raises(audit.ResourceStop, match="download"):
        budget.reserve_download(2)
    assert (
        audit.state_get(db, "charged_download_bytes")
        == audit.LIMITS["download_bytes"] - 1
    )
    db.close()


def test_parquet_scan_transactional_partial_shard_resume_and_content_grouping(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    rows = [
        example(
            str(i),
            title="Article" if i < 2 else "Alias",
            url="https://en.wikipedia.org/wiki/" + ("Article" if i < 2 else "Alias"),
        )
        for i in range(3)
    ]
    path = tmp_path / "tiny.parquet"
    pq.write_table(pa.Table.from_pylist(rows), path)
    manifest = dict(files=[dict(rows_from_parquet_footer=3)])
    db = audit.open_database(tmp_path / "state.sqlite")
    processed = []

    def process(row):
        processed.append(row["id"])
        record = audit.extract_record(row)
        record["eligibility"] = audit.length_eligibility(16000, 16000, 40960, 2, True)
        return record

    class StopAfterOne(NoLimit):
        def check(self, pending_disk=0):
            if db.execute("SELECT COUNT(*) FROM records").fetchone()[0] >= 1:
                raise audit.ResourceStop("pause")

    with pytest.raises(audit.ResourceStop):
        audit.scan(manifest, [path], db, StopAfterOne(), process, "full")
    assert audit.state_get(db, "cursor") == [0, 1]
    assert audit.scan(manifest, [path], db, NoLimit(), process, "full") == "complete"
    assert processed == ["0", "1", "2"]
    assert db.execute("SELECT COUNT(*) FROM records").fetchone()[0] == 3
    summary = audit.grouped_summary(db, 3, "complete")
    assert summary["provisional_unique_document_clusters"]["16384"] == 1
    assert (
        len(summary["clusters"]) == 1
    )  # Article alias joined through identical complete visible content.
    assert not summary["ready_for_model_evaluation"] and not summary["adequacy_claimed"]
    changed = example("0")
    changed["question"]["text"] = "Changed"
    with pytest.raises(audit.AuditError, match="inconsistent"):
        audit.commit_record(db, 1, 0, changed, audit.extract_record(changed))
    db.close()


def test_manifest_pins_all_seven_sources_and_rejects_edit(tmp_path):
    manifest = audit.load_manifest(HERE / "hf-pinned-dev-object-manifest.json")
    assert len(manifest["files"]) == 7
    assert (
        sum(x["size_bytes"] for x in manifest["files"]) < audit.LIMITS["download_bytes"]
    )
    path = tmp_path / "altered.json"
    path.write_text(json.dumps(manifest))
    with pytest.raises(audit.AuditError, match="manifest differs"):
        audit.load_manifest(path)


def test_summary_streams_reports_without_bulk_materialization(tmp_path):
    db = audit.open_database(tmp_path / "state.sqlite")
    for i in range(3):
        row = example(str(i))
        audit.commit_record(db, 0, i, row, audit.extract_record(row))
    parsed = []

    class StreamingDB:
        def execute(self, query):
            cursor = db.execute(query)
            if "report FROM" not in query:
                return cursor

            class Rows:
                def __iter__(self):
                    for index, row in enumerate(cursor):
                        assert len(parsed) == index, "reports buffered ahead of parsing"
                        yield row

                def __len__(self):
                    raise AssertionError("bulk materialization")

            return Rows()

    original = audit.json.loads

    def loads(value):
        parsed.append(value)
        return original(value)

    from unittest.mock import patch

    with patch.object(audit.json, "loads", loads):
        result = audit.grouped_summary(StreamingDB(), 3, "complete")
    assert result["scanned_records"] == len(parsed) == 3
    db.close()


def test_finalization_cap_retains_original_failure_and_terminal_receipt(
    tmp_path, monkeypatch
):
    db = audit.open_database(tmp_path / "state.sqlite")
    budget = audit.Budget(tmp_path, db, "pilot")

    def stop_summary(*args, **kwargs):
        raise audit.ResourceStop("summary time cap")

    monkeypatch.setattr(audit, "grouped_summary", stop_summary)
    result = audit.finalize(tmp_path, db, budget, "failed", "original hash failure")
    terminal = json.loads((tmp_path / "terminal-status.json").read_text())
    assert terminal["error"] == result["error"] == "original hash failure"
    assert terminal["status"] == "failed"
    assert "summary time cap" in terminal["finalization_error"]
    assert not terminal["summary_complete"]
    assert terminal["active_seconds"] > 0
    assert audit.state_get(db, "active_seconds") >= terminal["active_seconds"]
    db.close()


def test_resource_checks_stay_active_through_summary_save(tmp_path):
    db = audit.open_database(tmp_path / "state.sqlite")
    budget = audit.Budget(tmp_path, db, "pilot")
    original = budget.check
    writes = []

    def check(**kwargs):
        writes.append(
            (kwargs, (tmp_path / "dev-full-document-eligibility.json").exists())
        )
        original(**kwargs)

    budget.check = check
    result = audit.finalize(tmp_path, db, budget, "pilot_complete", None)
    assert result["summary_complete"]
    assert any(exists and kw.get("finalizing") for kw, exists in writes)
    assert any(kw.get("terminal") and kw.get("pending_disk", 0) for kw, _ in writes)
    assert json.loads((tmp_path / "terminal-status.json").read_text())[
        "summary_complete"
    ]
    db.close()


def test_time_reserves_and_terminal_disk_cap_are_enforced(tmp_path, monkeypatch):
    db = audit.open_database(tmp_path / "state.sqlite")
    budget = audit.Budget(tmp_path, db, "pilot")
    monkeypatch.setattr(audit.time, "monotonic", lambda: budget.started + 596)
    with pytest.raises(audit.ResourceStop, match="wall-clock"):
        budget.check()
    budget.check(finalizing=True)
    monkeypatch.setattr(audit.time, "monotonic", lambda: budget.started + 599.5)
    with pytest.raises(audit.ResourceStop, match="wall-clock"):
        budget.check(finalizing=True)
    budget.check(terminal=True)
    with pytest.raises(audit.ResourceStop, match="disk"):
        budget.check(terminal=True, pending_disk=audit.LIMITS["disk_bytes"])
    monkeypatch.setattr(audit.time, "monotonic", lambda: budget.started + 600)
    with pytest.raises(audit.ResourceStop, match="wall-clock"):
        budget.check(terminal=True)
    db.close()


@pytest.mark.parametrize(
    "failure", [audit.ResourceStop("terminal cap"), OSError("terminal save")]
)
def test_terminal_save_failure_cannot_return_success(tmp_path, monkeypatch, failure):
    db = audit.open_database(tmp_path / "state.sqlite")
    budget = audit.Budget(tmp_path, db, "pilot")
    original = audit.atomic_json
    writes = []

    def write(path, value, check=None):
        if Path(path).name == "terminal-status.json":
            writes.append(path)
            if len(writes) == 2:
                raise failure
        return original(path, value, check)

    monkeypatch.setattr(audit, "atomic_json", write)
    result = audit.finalize(tmp_path, db, budget, "pilot_complete", None)
    assert result["status"] == (
        "resource_limit_incomplete"
        if isinstance(failure, audit.ResourceStop)
        else "failed"
    )
    assert not result["summary_complete"]
    assert "terminal_write_error" in result
    assert result["error"] is None
    db.close()
