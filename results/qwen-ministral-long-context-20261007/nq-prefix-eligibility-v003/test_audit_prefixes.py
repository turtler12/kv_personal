"""Synthetic/offline prefix, cohort, allocation and admission regressions."""

import copy
import importlib.util
import itertools
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

HERE = Path(__file__).parent


def load(name, filename):
    spec = importlib.util.spec_from_file_location(name, HERE / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


audit = load("nq_prefix_candidate", "audit_prefixes.py")
fixtures = load("nq_base_fixture", "test_base_audit.py")
operator = load("nq_prefix_operator", "lily_cpu_operator.py")


class Protocol:
    def __init__(self, overhead=0):
        self.front = [1] * overhead
        self.back = []

    def assemble(self, context, query):
        return self.front + context + query + self.back


class Adapter:
    def encode_with_offsets(self, tokenizer, text):
        factor = tokenizer if isinstance(tokenizer, int) else 1
        return [1] * (len(text) * factor), [
            (i, i + 1) for i in range(len(text)) for _ in range(factor)
        ]

    def boundary_alignment(self, source, target):
        return [0] * len(target)


def prefix_input(text="A B C D", target_allowance=5, source_allowance=50):
    runtimes = {
        "source": (1, Protocol(40960 - 256 - source_allowance)),
        "target": (1, Protocol(16384 - 256 - target_allowance)),
    }
    adapter = Adapter()
    full = {
        name: dict(
            ids=[1] * len(text),
            offsets=[(i, i + 1) for i in range(len(text))],
            query_ids=[],
        )
        for name in runtimes
    }
    mapping = [[i, i + 1] for i in range(0, len(text), 2)]
    return text, mapping, "fixed question", 16384, runtimes, adapter, full


def projection(left, right):
    return dict(retained=True, char_span=[left, right], projection_ambiguous=False)


def annotation(identifier, short=((1, 3),), long=(0, 8), yesno=-1):
    return dict(
        original=dict(id=str(identifier), yes_no_answer=yesno),
        short_projections=[projection(*s) for s in short],
        long_projection=projection(*long),
        certified_short_annotation=bool(short),
    )


def test_prefix_cutoff_minimum_allowance_and_complete_visible_boundary():
    args = prefix_input(target_allowance=4, source_allowance=3)
    result, encoded = audit.construct_prefix(*args)
    assert result["initial_offset_endpoint"] == result["cutoff_char"] == 3
    assert result["retained_visible_tokens"] == 2
    assert result["lengths"]["target"]["total_with_reserve"] == 16383
    assert result["length_eligible"] is True
    assert result["cutoff_uses_gold"] is False
    assert len(encoded["source"]["ids"]) == 3


def test_full_document_retained_when_both_fit_without_padding():
    result, _ = audit.construct_prefix(*prefix_input(target_allowance=20))
    assert result["whole_document_retained"] is True
    assert result["full_document_fitted_before_cutoff"] is True
    assert result["cutoff_char"] == 7


def test_exact_reencode_backoff_one_whole_visible_token_at_a_time():
    args = list(prefix_input(target_allowance=5))

    class ExtraToken(Adapter):
        def encode_with_offsets(self, tokenizer, text):
            ids, offsets = super().encode_with_offsets(tokenizer, text)
            return ids + [1, 1], offsets + [(len(text) - 1, len(text))] * 2

    args[5] = ExtraToken()
    result, _ = audit.construct_prefix(*args)
    assert result["initial_visible_tokens"] == 3
    assert result["correction_tokens_removed"] == 1
    assert result["cutoff_char"] == 3
    assert result["lengths"]["target"]["total_with_reserve"] == 16384


def test_below_band_remains_ineligible_and_source_cap_cannot_change():
    args = list(prefix_input(target_allowance=16000))
    result, _ = audit.construct_prefix(*args)
    assert result["length_eligible"] is False
    assert "below_locked_90_percent_total_band" in result["length_exclusions"]
    with pytest.raises(audit.base.AuditError):
        audit.construct_prefix(*args, source_limit=65536)


def test_empty_prefix_and_query_overflow_fail_eligibility():
    result, _ = audit.construct_prefix(*prefix_input(target_allowance=-1))
    assert result["cutoff_char"] == 0
    assert "empty_retained_prefix" in result["length_exclusions"]
    assert "fixed_query_and_reserve_over_target_budget" in result["length_exclusions"]


@pytest.mark.parametrize("mapping", [[[0, 1], [0, 1], [2, 7]], [[0, 1], [2, 5]], []])
def test_invalid_visible_endpoints_rejected(mapping):
    args = list(prefix_input())
    args[1] = mapping
    with pytest.raises(audit.base.AuditError):
        audit.construct_prefix(*args)


def test_byte_piece_and_general_nfc_anchors_are_conservative():
    assert audit.covered_endpoint([(0, 1), (1, 2), (1, 3)], 2, 3) == 1

    class Offsets(list):
        completed_original_ends = [1, 1, 4]

    assert audit.covered_endpoint(Offsets([(0, 1), (1, 2), (1, 4)]), 2, 4) == 1
    assert audit.covered_endpoint(Offsets(), 0, 4) == 0
    assert audit.covered_endpoint([(0, 1)], 1, 1) == 1


@pytest.mark.parametrize(
    "case,expected",
    [
        ([annotation(1), annotation(2)], [True, True, True, True]),
        ([annotation(1, long=(0, 15)), annotation(2)], [False, True, False, True]),
        (
            [
                annotation(1),
                annotation(2),
                annotation(3, short=((12, 14),), long=(10, 15)),
            ],
            [False, False, True, True],
        ),
        (
            [
                annotation(1, long=(0, 15)),
                annotation(2, long=(0, 15)),
                annotation(3, short=((12, 14),)),
            ],
            [False, False, False, True],
        ),
    ],
)
def test_four_distinct_prespecified_cohorts(case, expected):
    untouched = copy.deepcopy(case)
    report = audit.retention_cohorts(case, 10)
    assert [report["cohorts"][c] for c in audit.COHORTS] == expected
    assert case == untouched


def test_span_order_duplicates_overlaps_do_not_create_votes():
    row = annotation(1, short=((4, 8), (1, 5), (4, 8)))
    report = audit.retention_cohorts([row], 10)
    assert report["complete_short_annotations"] == 1
    assert not any(report["cohorts"].values())
    assert [
        x["original_char_span"] for x in report["annotations"][0]["short_spans"]
    ] == [[4, 8], [1, 5], [4, 8]]
    states = audit.retention_cohorts([row], 6)["annotations"][0]
    assert states["short_span_set_retention"] == "partial"
    assert states["short_spans"][0]["retained_char_span"] is None
    assert states["short_spans"][0]["distance_from_cutoff_to_end"] == -2


def test_yes_no_is_separate_and_not_positive_extractive_vote():
    result = audit.retention_cohorts(
        [annotation(1), annotation(2, short=(), yesno=1)], 10
    )
    assert result["positive_extractive_annotations"] == 1
    assert len(result["yes_no_support"]) == 1
    assert not any(result["cohorts"].values())


def test_cutoffs_precede_retention_and_annotation_changes_cannot_move_them(monkeypatch):
    row = audit.base.extract_record(fixtures.example())
    runtimes = {name: (1, Protocol()) for name in ("source", "target")}
    calls = []
    original_construct, original_retention = (
        audit.construct_prefix,
        audit.retention_cohorts,
    )

    def construct(*args, **kwargs):
        calls.append("cutoff")
        return original_construct(*args, **kwargs)

    def retained(*args, **kwargs):
        assert calls[:2] == ["cutoff", "cutoff"]
        calls.append("retention")
        return original_retention(*args, **kwargs)

    monkeypatch.setattr(audit, "construct_prefix", construct)
    monkeypatch.setattr(audit, "retention_cohorts", retained)
    original_annotations = copy.deepcopy(row["annotations"])
    first = audit.analyze_record(copy.deepcopy(row), runtimes, Adapter(), 40960)
    row["annotations"] = [annotation(99, short=((8, 10),), long=(0, 12))]
    second = audit.analyze_record(row, runtimes, Adapter(), 40960)
    for b in ("16384", "32768"):
        assert (
            first["prefix_variants"][b]["cutoff_char"]
            == second["prefix_variants"][b]["cutoff_char"]
        )
        assert (
            "original_tokenizer_spans"
            in first["prefix_variants"][b]["retention"]["annotations"][0][
                "long_support"
            ]
        )
    assert first["annotations"] == original_annotations


def test_exact_allocation_matches_exhaustive_small_oracle():
    # Every cluster can belong to neither, one, or both budget pools.
    labels = list("abcde")
    for assignment in itertools.product(range(4), repeat=len(labels)):
        pools = {
            16384: {x for x, a in zip(labels, assignment) if a & 1},
            32768: {x for x, a in zip(labels, assignment) if a & 2},
        }
        reserved = {"a"}
        brute = False
        for selected in itertools.product((False, True), repeat=4):
            dev = reserved | {x for x, yes in zip(labels[1:], selected) if yes}
            if all(
                len(pool & dev) >= 1 and len(pool - dev) >= 2 for pool in pools.values()
            ):
                brute = True
                break
        result = audit.allocation_witness(
            pools, reserved, dev_required=1, final_required=2
        )
        assert result["feasible_under_observed_grouping"] == brute
        if brute:
            dev = (
                set().union(*map(set, result["development_panels"].values())) | reserved
            )
            final = set().union(*map(set, result["untouched_final_panels"].values()))
            assert not dev & final
            assert result["allocation_is_adopted_split"] is False


def test_allocation_cross_budget_reuse_stays_in_one_partition():
    pools = {b: set(map(str, range(90))) for b in audit.BUDGETS}
    result = audit.allocation_witness(pools, {"0", "1"})
    assert result["feasible_under_observed_grouping"] is True
    assert result["development_cross_budget_overlap"] == 24
    assert result["final_cross_budget_overlap"] == 64
    assert result["pilot_final_overlap"] == 0
    assert result["development_final_overlap"] == 0
    assert (
        audit.allocation_witness({b: {"a", "b"} for b in audit.BUDGETS}, set(), 1, 2)[
            "feasible_under_observed_grouping"
        ]
        is False
    )


def add_record(
    db, ordinal, identifier, article, title, content, *, shard=0, error=None
):
    report = dict(
        example_id=identifier,
        article=article,
        title=title,
        visible_text_sha256=content,
        unresolved_identity=bool(error),
        prefix_variants={},
    )
    if error:
        report["error"] = error
    else:
        report["prefix_variants"] = {
            str(b): dict(
                cohort_eligible={c: True for c in audit.COHORTS},
                shared_exclusions=[],
                retention=dict(annotations=[], yes_no_support=[]),
            )
            for b in audit.BUDGETS
        }
    audit._ORIGINAL_COMMIT(db, shard, ordinal, {"id": identifier}, report)


def test_grouping_whole_article_content_transitivity_and_exact_pilot_rows(tmp_path):
    db = audit.base.open_database(tmp_path / "audit.sqlite")
    add_record(db, 0, "a", "A", "Title A", "full1")
    add_record(db, 199, "b", "B", "Title B", "full2")
    add_record(db, 200, "c", "C", "Title C", "full3")
    add_record(
        db, 201, "d", "A", "Title A", "full4"
    )  # Same article, another prefix/question.
    add_record(db, 202, "e", "E", "Title E", "full4")  # Same full content as d.
    add_record(db, 203, "f", "Title E", "Title F", "full5")  # Redirect/title bridge.
    result = audit.grouped_summary(db, 6, "complete")
    clusters = {
        frozenset(c["example_ids"]): c["cluster_id"] for c in result["clusters"]
    }
    assert frozenset(("a", "d", "e", "f")) in clusters
    assert set(result["pilot_reserved_cluster_ids"]) == {
        clusters[frozenset(("a", "d", "e", "f"))],
        clusters[frozenset(("b",))],
    }
    assert clusters[frozenset(("c",))] not in result["pilot_reserved_cluster_ids"]
    assert result["final_split_created"] is result["adequacy_claimed"] is False
    db.close()


def test_error_quarantines_entire_related_cluster_and_preserves_error(tmp_path):
    db = audit.base.open_database(tmp_path / "audit.sqlite")
    prior = audit.verified_design()[0]
    row = fixtures.example(identifier=prior["id"])
    record = dict(example_id=row["id"], error=prior["error"])
    audit.commit_record(db, prior["shard"], prior["ordinal"], row, record)
    article, title, _ = audit.base.article_identity(
        row["document"]["url"], row["document"]["title"]
    )
    add_record(db, 201, "related", article, title, "visible")
    result = audit.grouped_summary(db, 2, "complete")
    assert result["prior_errors_preserved_for_scanned_positions"] is True
    assert result["prior_errors_observed"] == [prior]
    assert result["all_seven_prior_errors_preserved"] is False
    assert result["cohorts"]["strict_support"]["provisional_eligible_clusters"] == {
        "16384": 0,
        "32768": 0,
    }
    db.close()


def test_changed_or_disappeared_old_input_error_refused(tmp_path):
    db = audit.base.open_database(tmp_path / "audit.sqlite")
    prior = audit.verified_design()[0]
    row = fixtures.example(identifier=prior["id"])
    for record in ({"error": "repaired"}, {}):
        with pytest.raises(audit.base.AuditError, match="changed or disappeared"):
            audit.commit_record(db, prior["shard"], prior["ordinal"], row, record)
    assert db.execute("SELECT COUNT(*) FROM records").fetchone()[0] == 0
    db.close()


def test_seven_input_errors_exact_ledger_preservation(tmp_path):
    db = audit.base.open_database(tmp_path / "audit.sqlite")
    for prior in audit.verified_design():
        row = fixtures.example(identifier=prior["id"])
        audit.commit_record(
            db, prior["shard"], prior["ordinal"], row, dict(error=prior["error"])
        )
    result = audit.grouped_summary(db, 7, "complete")
    assert result["all_seven_prior_errors_preserved"] is True
    assert result["new_input_errors"] == []
    db.close()


def test_streamed_summary_keeps_resource_checks_active(tmp_path):
    db = audit.base.open_database(tmp_path / "audit.sqlite")
    add_record(db, 0, "a", "A", "A", "sha")
    count = []

    def stop(**unused):
        count.append(1)
        if len(count) == 3:
            raise audit.base.ResourceStop("bounded finalization")

    with pytest.raises(audit.base.ResourceStop, match="bounded finalization"):
        audit.grouped_summary(db, 1, "complete", stop)
    db.close()


def test_reuse_objects_hashes_hardlinks_and_never_downloads(tmp_path):
    src = tmp_path / "source"
    dest = tmp_path / "dest"
    src.mkdir()
    dest.mkdir()
    payload = b"synthetic parquet bytes"
    (src / "one.parquet").write_bytes(payload)
    item = dict(
        path="validation/one.parquet",
        size_bytes=len(payload),
        expected_content_sha256_from_lfs=audit.base.sha(payload),
    )
    checks = []
    budget = SimpleNamespace(check=lambda **kw: checks.append(kw))
    receipt = audit.reused_object(item, dest, budget, src)
    assert receipt["verified"] is True and receipt["new_download_bytes"] == 0
    assert (src / "one.parquet").stat().st_ino == (dest / "one.parquet").stat().st_ino
    assert {"pending_disk": len(payload)} in checks
    assert audit.reused_object(item, dest, budget, src)["verified"] is True
    (src / "one.parquet").write_bytes(b"damaged")
    with pytest.raises(audit.base.AuditError, match="downloads are not permitted"):
        audit.reused_object(item, dest, budget, src)


def test_frozen_policy_binds_all_implementation_prompt_design_and_caps():
    policy = audit.make_policy({"fixture": True}, 40960)
    assert policy["version"] == "nq-prefix-eligibility-v003"
    assert policy["design_sha256"] == audit.DESIGN_SHA
    assert policy["preregistration_sha256"] == audit.PREREG_SHA
    assert policy["prior_input_failures_sha256"] == audit.ERRORS_SHA
    assert policy["pilot_reservation_sha256"] == audit.RESERVATION_SHA
    assert policy["fixed_provisional_prompt_sha256"] == audit.base.sha(
        audit.base.PROMPT.encode()
    )
    for name, value in policy["implementation_sha256"].items():
        assert audit.base.file_sha(HERE / name) == value
    assert policy["source_limit"] == 40960 and policy["reserve"] == 256
    assert policy["total_band_inclusive"] == [0.9, 1.0]
    assert policy["limits"] == audit.base.LIMITS
    assert policy["download_permitted"] is False
    assert policy["final_documents_per_budget"] == 64
    assert policy["development_documents_per_budget"] == 24
    assert policy["pilot_reserved_rows"] == dict(shard=0, ordinals_inclusive=[0, 199])


def test_changed_immutable_design_refused(monkeypatch):
    original = audit.base.file_sha
    monkeypatch.setattr(
        audit.base,
        "file_sha",
        lambda path: "bad"
        if Path(path).name == "prior-input-failures.json"
        else original(path),
    )
    with pytest.raises(audit.base.AuditError, match="frozen prefix design"):
        audit.make_policy({}, 40960)


def test_full_stage_requires_explicit_pilot_review_before_main(monkeypatch, tmp_path):
    monkeypatch.setattr(
        audit.base, "main", lambda *args: pytest.fail("base main must not run")
    )
    with pytest.raises(SystemExit):
        audit.main(
            [
                "--stage",
                "full",
                "--work-dir",
                str(tmp_path),
                "--reuse-object-dir",
                str(tmp_path),
            ]
        )


def test_operator_deployment_hashes_supervisor_and_remote_code_compile():
    for name, expected in operator.FILES.items():
        assert audit.base.file_sha(HERE / name) == expected
    assert "audit_prefixes.py" in operator.FILES
    assert (HERE / "cpu_supervisor.py").read_text() == operator.SUPERVISOR
    compile(operator.REMOTE, "remote-admission", "exec")
    compile(operator.SUPERVISOR, "cpu-supervisor", "exec")
    assert "CUDA_VISIBLE_DEVICES=''" in operator.SUPERVISOR
    assert "src-v006" in (HERE / "lily_cpu_operator.py").read_text()


def test_local_intent_precedes_ssh_and_refuses_ambiguous_retry(monkeypatch, tmp_path):
    fake = tmp_path / "lily_cpu_operator.py"
    fake.write_text("fixture")
    monkeypatch.setattr(operator, "__file__", str(fake))
    monkeypatch.setattr(operator, "FILES", {})
    monkeypatch.setattr(
        operator.subprocess,
        "run",
        lambda *args, **kw: (_ for _ in ()).throw(TimeoutError("ambiguous SSH")),
    )
    import sys

    monkeypatch.setattr(sys, "argv", [str(fake), "launch", "--stage", "pilot"])
    with pytest.raises(TimeoutError):
        operator.main()
    failure = json.loads(next(tmp_path.glob("lily-launch-error-*.json")).read_text())
    assert failure["admission_unknown"] is True
    assert failure["automatic_retry_allowed"] is False
    assert failure["error"].startswith("TimeoutError:")
    receipt = json.loads((tmp_path / "local-launch-pilot-intent.json").read_text())
    command = receipt["command"]
    assert command[2] == operator.DEST + "/audit_prefixes.py"
    assert "--reuse-object-dir" in command
    assert command[command.index("--work-dir") + 1].endswith("audit-fixed-prefix-v001")
    with pytest.raises(FileExistsError):
        operator.main()


@pytest.mark.parametrize(
    "damage", [None, "review_hash", "approval", "work_file", "incomplete"]
)
def test_full_continuation_checks_pilot_inside_bounded_runtime_gate(
    tmp_path, monkeypatch, damage
):
    isolated = load("nq_prefix_isolated", "audit_prefixes.py")
    monkeypatch.setattr(isolated, "verified_design", lambda: [])
    monkeypatch.setattr(isolated, "HERE", tmp_path)
    work = tmp_path / "work"
    work.mkdir()
    terminal = dict(status="pilot_complete", summary_complete=True)
    if damage == "incomplete":
        terminal["summary_complete"] = False
    (work / "terminal-status.json").write_text(json.dumps(terminal))
    for name in (
        "audit-policy.json",
        "prefix-feasibility.json",
        "dataset-object-manifest.json",
    ):
        (work / name).write_text("{}")
    review = dict(
        resume_approved=damage != "approval",
        pilot_supervisor_returncode=0,
        work_files_sha256={p.name: isolated.base.file_sha(p) for p in work.iterdir()},
    )
    path = tmp_path / "pilot-review.json"
    path.write_text(json.dumps(review))
    review_hash = isolated.base.file_sha(path)
    if damage == "review_hash":
        path.write_text("{}")
    if damage == "work_file":
        (work / "audit-policy.json").write_text('{"tampered":true}')
    runtime_calls = []
    monkeypatch.setattr(
        isolated.base,
        "load_runtime",
        lambda *args: runtime_calls.append(args) or "runtime",
    )

    def bounded_main(argv):
        assert argv[-4:] == ["--stage", "full", "--work-dir", str(work)]
        return isolated.base.load_runtime("source", "target", "adapter")

    monkeypatch.setattr(isolated.base, "main", bounded_main)
    args = [
        "--stage",
        "full",
        "--work-dir",
        str(work),
        "--reuse-object-dir",
        str(tmp_path),
        "--pilot-review-sha256",
        review_hash,
    ]
    if damage:
        with pytest.raises(isolated.base.AuditError):
            isolated.main(args)
        assert runtime_calls == []
    else:
        assert isolated.main(args) == "runtime"
        assert runtime_calls == [("source", "target", "adapter")]
