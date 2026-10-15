"""Preregistered length-only NQ prefixes; CPU metadata, never model outcomes."""

from __future__ import annotations

import argparse
from bisect import bisect_right
from collections import Counter
import importlib.util
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location(
    "nq_prefix_base_v002", HERE / "audit_full_documents.py"
)
base = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(base)
BASE_SHA = "f33b14dac5a387869a72d93732ffbf25951783b334cf03689b79dde5d90a89f2"
DESIGN_SHA = "b610a23a9d6a3c3b6708c253061c8af666571cee49a25a8aab426d68a385483b"
PREREG_SHA = "92a698095d13b190d0fd58e6dbfc6fa16411e74aaac01fb2748a8e55cd940a16"
ERRORS_SHA = "06d58de4eb2a9e77761ca319e9fd30cc9498803b48f2e05a91d2717a9a73590a"
RESERVATION_SHA = "580f93a4dd6e782441fd338092823e91fd0aff540273d2dbb44581cc29a110cb"
COHORTS = (
    "strict_support",
    "strict_short",
    "two_supported_annotations",
    "two_short_annotations",
)
BUDGETS = (16384, 32768)
_ORIGINAL_POLICY = base.make_policy
_ORIGINAL_COMMIT = base.commit_record
_ORIGINAL_ATOMIC = base.atomic_json


def verified_design():
    files = {
        "audit_full_documents.py": BASE_SHA,
        "NQ-FIXED-PREFIX-FEASIBILITY-PLAN.md": DESIGN_SHA,
        "nq-fixed-prefix-feasibility-preregistered.json": PREREG_SHA,
        "prior-input-failures.json": ERRORS_SHA,
        "PILOT-DOCUMENT-RESERVATION.json": RESERVATION_SHA,
    }
    if any(base.file_sha(HERE / name) != expected for name, expected in files.items()):
        raise base.AuditError(
            "frozen prefix design, parent parser or error/reservation evidence changed"
        )
    ledger = json.loads((HERE / "prior-input-failures.json").read_text())["errors"]
    if len(ledger) != 7 or len({r["id"] for r in ledger}) != 7:
        raise base.AuditError("exact seven original input failures required")
    return ledger


def covered_endpoint(offsets, allowance, original_length):
    """Conservative original coordinate covered by at most allowance tokens."""
    if allowance <= 0:
        return 0
    if allowance >= len(offsets):
        return original_length
    anchors = getattr(offsets, "completed_original_ends", None)
    if anchors is not None:
        endpoint = anchors[allowance - 1]
    else:
        # A byte-piece token may end at a character still shared by the next
        # token. Never count that incomplete character as fully covered.
        endpoint = min(offsets[allowance - 1][1], offsets[allowance][0])
    if type(endpoint) is not int or not 0 <= endpoint <= original_length:
        raise base.AuditError("invalid original-coordinate prefix endpoint")
    return endpoint


def construct_prefix(
    text, mapping, question, budget, runtimes, adapter, full, source_limit=40960
):
    """No annotation/gold arguments: cutoff is fixed before retention is measured."""
    if budget not in BUDGETS or source_limit != 40960:
        raise base.AuditError("unsupported preregistered source or target budget")
    ends = [span[1] for span in mapping if span is not None]
    if not ends or ends[-1] != len(text) or ends != sorted(set(ends)):
        raise base.AuditError(
            "visible NQ token endpoints are not exact ordered whole-text coverage"
        )
    limits = {"source": source_limit, "target": budget}
    allowances = {
        name: limits[name]
        - 256
        - len(protocol.front)
        - len(protocol.back)
        - len(full[name]["query_ids"])
        for name, (_, protocol) in runtimes.items()
    }
    whole_fits = all(len(full[name]["ids"]) <= allowances[name] for name in runtimes)
    endpoint = (
        len(text)
        if whole_fits
        else min(
            covered_endpoint(full[name]["offsets"], allowances[name], len(text))
            for name in runtimes
        )
    )
    retained_count = bisect_right(ends, endpoint)
    initial_count = retained_count
    while True:
        cutoff = ends[retained_count - 1] if retained_count else 0
        prefix = text[:cutoff]
        encoded = {}
        for name, (tokenizer, protocol) in runtimes.items():
            ids, offsets = (
                adapter.encode_with_offsets(tokenizer, prefix) if prefix else ([], [])
            )
            total = len(protocol.assemble(ids, full[name]["query_ids"])) + 256
            encoded[name] = dict(ids=ids, offsets=offsets, total=total)
        if (
            all(encoded[name]["total"] <= limits[name] for name in runtimes)
            or not retained_count
        ):
            break
        retained_count -= 1
    lengths = {
        name: dict(
            document_tokens=len(item["ids"]),
            query_tokens=len(full[name]["query_ids"]),
            framed_input_tokens=item["total"] - 256,
            total_with_reserve=item["total"],
        )
        for name, item in encoded.items()
    }
    reasons = []
    if lengths["target"]["total_with_reserve"] > budget:
        reasons.append("fixed_query_and_reserve_over_target_budget")
    if lengths["target"]["total_with_reserve"] * 10 < budget * 9:
        reasons.append("below_locked_90_percent_total_band")
    if lengths["source"]["total_with_reserve"] > source_limit:
        reasons.append("retained_prefix_over_source_limit")
    if not cutoff:
        reasons.append("empty_retained_prefix")
    return dict(
        budget=budget,
        cutoff_char=cutoff,
        retained_visible_tokens=retained_count,
        original_visible_tokens=len(ends),
        original_visible_characters=len(text),
        initial_offset_endpoint=endpoint,
        initial_visible_tokens=initial_count,
        correction_tokens_removed=initial_count - retained_count,
        whole_document_retained=cutoff == len(text),
        full_document_fitted_before_cutoff=whole_fits,
        document_token_allowances=allowances,
        prefix_sha256=base.sha(prefix.encode()),
        query_sha256=base.sha(question.encode()),
        lengths=lengths,
        length_eligible=not reasons,
        length_exclusions=reasons,
        cutoff_uses_gold=False,
        globally_longest_prefix_claimed=False,
    ), encoded


def retention(projection, cutoff):
    if (
        not projection
        or not projection.get("retained")
        or projection.get("char_span") is None
    ):
        return dict(
            status="absent",
            original_char_span=None,
            complete_original_span_available=False,
            projection_ambiguous=bool(
                projection and projection.get("projection_ambiguous")
            ),
        )
    left, right = projection["char_span"]
    status = (
        "complete" if right <= cutoff else "absent" if left >= cutoff else "partial"
    )
    return dict(
        status=status,
        original_char_span=[left, right],
        complete_original_span_available=status == "complete",
        retained_char_span=[left, right] if status == "complete" else None,
        distance_from_cutoff_to_start=cutoff - left,
        distance_from_cutoff_to_end=cutoff - right,
        projection_ambiguous=projection.get("projection_ambiguous", False),
        crosses_removed_markup=projection.get("crosses_removed_markup", False),
    )


def retention_cohorts(annotations, cutoff):
    rows = []
    for annotation in annotations:
        spans = [retention(p, cutoff) for p in annotation["short_projections"]]
        states = [s["status"] for s in spans]
        positive = bool(spans)
        short_set = (
            (
                "complete"
                if all(s == "complete" for s in states)
                else "absent"
                if all(s == "absent" for s in states)
                else "partial"
            )
            if positive
            else "absent"
        )
        long = retention(annotation["long_projection"], cutoff)
        certified = bool(
            positive
            and annotation["certified_short_annotation"]
            and short_set == "complete"
        )
        rows.append(
            dict(
                annotation_id=annotation["original"]["id"],
                positive_extractive=positive,
                original_short_span_count=len(spans),
                short_span_set_retention=short_set,
                short_spans=spans,
                long_support=long,
                certified_complete_short_set=certified,
                complete_supported_annotation=certified
                and long["status"] == "complete",
                yes_no_label=annotation["original"]["yes_no_answer"],
            )
        )
    positive = [r for r in rows if r["positive_extractive"]]
    short = sum(r["certified_complete_short_set"] for r in positive)
    support = sum(r["complete_supported_annotation"] for r in positive)
    cohorts = dict(
        strict_support=len(positive) >= 2 and support == len(positive),
        strict_short=len(positive) >= 2 and short == len(positive),
        two_supported_annotations=support >= 2,
        two_short_annotations=short >= 2,
    )
    return dict(
        annotations=rows,
        positive_extractive_annotations=len(positive),
        complete_short_annotations=short,
        complete_supported_annotations=support,
        cohorts=cohorts,
        yes_no_support=[
            dict(
                annotation_id=r["annotation_id"],
                label=r["yes_no_label"],
                long_support=r["long_support"],
            )
            for r in rows
            if r["yes_no_label"] != -1
        ],
        all_original_annotations_remain_in_scoring=True,
        span_order_multiplicity_and_overlaps_preserved=True,
    )


def analyze_record(record, runtimes, adapter, source_limit):
    question = base.query_text(record["question"])
    full = {}
    for name, (tokenizer, _) in runtimes.items():
        ids, offsets = adapter.encode_with_offsets(tokenizer, record["text"])
        query_ids, _ = adapter.encode_with_offsets(tokenizer, question)
        full[name] = dict(ids=ids, offsets=offsets, query_ids=query_ids)
    # Construct BOTH cutoffs without reading any annotation before cohort logic.
    candidates = [
        construct_prefix(
            record["text"],
            record["token_to_character"],
            question,
            b,
            runtimes,
            adapter,
            full,
            source_limit,
        )
        for b in BUDGETS
    ]
    record["prefix_variants"] = {}
    for candidate, encoded in candidates:
        report = retention_cohorts(record["annotations"], candidate["cutoff_char"])
        exclusions = list(candidate["length_exclusions"])
        if record["unresolved_identity"]:
            exclusions.append("article_identity_requires_review")
        if not record["evidence_complete"]:
            exclusions.append("original_evidence_not_fully_projected")
        eligible = {
            name: bool(value and not exclusions)
            for name, value in report["cohorts"].items()
        }
        candidate.update(
            retention=report, cohort_eligible=eligible, shared_exclusions=exclusions
        )
        candidate["alignment_length"] = (
            len(
                adapter.boundary_alignment(
                    encoded["source"]["offsets"], encoded["target"]["offsets"]
                )
            )
            if candidate["cutoff_char"]
            else 0
        )
        if candidate["alignment_length"] != len(encoded["target"]["ids"]):
            raise base.AuditError(
                "retained prefix does not have a complete target alignment"
            )
        for annotation, retained in zip(
            record["annotations"], report["annotations"], strict=True
        ):
            positions = list(
                zip(
                    annotation["short_projections"],
                    retained["short_spans"],
                    strict=True,
                )
            ) + [(annotation["long_projection"], retained["long_support"])]
            for projection, state in positions:
                if projection and projection.get("char_span"):
                    state["original_tokenizer_spans"] = {
                        name: base.tokenizer_span(
                            full[name]["offsets"], *projection["char_span"]
                        )
                        for name in runtimes
                    }
                    state["retained_tokenizer_spans"] = (
                        {
                            name: base.tokenizer_span(
                                encoded[name]["offsets"], *projection["char_span"]
                            )
                            for name in runtimes
                        }
                        if state["status"] == "complete"
                        else None
                    )
        record["prefix_variants"][str(candidate["budget"])] = candidate
    record["input_transform"] = (
        "deterministic initial whole-visible prefix; original full document and annotations preserved"
    )
    record["inference_document_scope"] = (
        "retained prefix only; original full provenance is audit/scoring metadata"
    )
    return record


def allocation_witness(membership, reserved, dev_required=24, final_required=64):
    """Exact two-budget allocation; cross-budget sharing only within a partition."""
    pools = {b: set(membership[b]) for b in BUDGETS}
    reserved = set(reserved)
    free = {b: pools[b] - reserved for b in BUDGETS}
    shared = sorted(free[16384] & free[32768])
    only = {b: sorted(free[b] - free[49152 - b]) for b in BUDGETS}
    deficits = {b: max(0, dev_required - len(pools[b] & reserved)) for b in BUDGETS}
    solutions = []
    for both in range(min(len(shared), max(deficits.values())) + 1):
        singles = {b: max(0, deficits[b] - both) for b in BUDGETS}
        if any(singles[b] > len(only[b]) for b in BUDGETS):
            continue
        chosen = (
            set(shared[:both])
            | set(only[16384][: singles[16384]])
            | set(only[32768][: singles[32768]])
        )
        remaining = {b: free[b] - chosen for b in BUDGETS}
        if any(len(remaining[b]) < final_required for b in BUDGETS):
            continue
        solutions.append((len(chosen), sorted(chosen), remaining))
    if not solutions:
        return dict(
            feasible_under_observed_grouping=False,
            dev_required_per_budget=dev_required,
            final_required_per_budget=final_required,
            eligible_cluster_counts={str(b): len(pools[b]) for b in BUDGETS},
            eligible_pilot_reserved_counts={
                str(b): len(pools[b] & reserved) for b in BUDGETS
            },
            eligible_nonpilot_counts={str(b): len(free[b]) for b in BUDGETS},
            allocation_is_adopted_split=False,
        )
    _, chosen, remaining = min(solutions, key=lambda s: (s[0], s[1]))
    devset = reserved | set(chosen)
    final_shared = sorted(remaining[16384] & remaining[32768])[:final_required]
    finals = {
        b: sorted(
            final_shared
            + sorted(remaining[b] - set(final_shared))[
                : final_required - len(final_shared)
            ]
        )
        for b in BUDGETS
    }
    devs = {b: sorted(pools[b] & devset)[:dev_required] for b in BUDGETS}
    finalset = set(finals[16384]) | set(finals[32768])
    if finalset & devset:
        raise AssertionError("development/final article leakage")
    return dict(
        feasible_under_observed_grouping=True,
        dev_required_per_budget=dev_required,
        final_required_per_budget=final_required,
        development_panels={str(b): devs[b] for b in BUDGETS},
        untouched_final_panels={str(b): finals[b] for b in BUDGETS},
        additional_development_clusters=chosen,
        development_cross_budget_overlap=len(set(devs[16384]) & set(devs[32768])),
        final_cross_budget_overlap=len(set(finals[16384]) & set(finals[32768])),
        development_final_overlap=0,
        pilot_final_overlap=len(finalset & reserved),
        allocation_is_adopted_split=False,
        near_duplicate_review_pending=True,
    )


def grouped_summary(db, total_rows, status, check=lambda **kw: None):
    parent, keys = {}, {}

    def find(value):
        parent.setdefault(value, value)
        while parent[value] != value:
            parent[value] = parent[parent[value]]
            value = parent[value]
        return value

    count = db.execute("SELECT COUNT(*) FROM records").fetchone()[0]
    for example, article, title, content in db.execute(
        "SELECT example_id,article,title,visible_sha FROM records"
    ):
        check()
        for kind, value in [
            ("article", article),
            ("article", title),
            ("content", content),
        ]:
            if value:
                key = (kind, value)
                if key in keys:
                    parent[find(example)] = find(keys[key])
                keys[key] = example
        find(example)
    groups = {}
    for example, article, title in db.execute(
        "SELECT example_id,article,title FROM records"
    ):
        check()
        group = groups.setdefault(
            find(example), dict(ids=[], articles=set(), titles=set())
        )
        group["ids"].append(example)
        group["articles"].add(article)
        group["titles"].add(title)
    cluster_ids = {
        root: base.sha("\n".join(sorted(g["ids"])).encode())
        for root, g in groups.items()
    }
    pools = {c: {b: set() for b in BUDGETS} for c in COHORTS}
    reserved, unresolved, errors = set(), set(), []
    exclusions = Counter()
    retentions = Counter()
    yesno = Counter()
    for shard, ordinal, example, payload in db.execute(
        "SELECT shard,ordinal,example_id,report FROM records"
    ):
        check()
        report = json.loads(payload)
        cluster = cluster_ids[find(example)]
        if shard == 0 and 0 <= ordinal < 200:
            reserved.add(cluster)
        if "error" in report:
            errors.append(
                dict(shard=shard, ordinal=ordinal, id=example, error=report["error"])
            )
        if report.get("unresolved_identity"):
            unresolved.add(cluster)
        for budget, candidate in report.get("prefix_variants", {}).items():
            b = int(budget)
            for cohort, eligible in candidate["cohort_eligible"].items():
                if eligible:
                    pools[cohort][b].add(cluster)
            exclusions.update(
                f"{b}:{reason}" for reason in candidate["shared_exclusions"]
            )
            for annotation in candidate["retention"]["annotations"]:
                retentions[f"{b}:short:{annotation['short_span_set_retention']}"] += (
                    int(annotation["positive_extractive"])
                )
                retentions[f"{b}:long:{annotation['long_support']['status']}"] += 1
            yesno.update(
                f"{b}:{r['label']}:{r['long_support']['status']}"
                for r in candidate["retention"]["yes_no_support"]
            )
    prior = verified_design()
    scanned_positions = set(
        (s, o) for s, o in db.execute("SELECT shard,ordinal FROM records")
    )
    expected_seen = [
        r for r in prior if (r["shard"], r["ordinal"]) in scanned_positions
    ]
    prior_ids = {r["id"] for r in prior}
    prior_observed = [r for r in errors if r["id"] in prior_ids]
    cohorts = {}
    for cohort in COHORTS:
        check()
        membership = {b: pools[cohort][b] - unresolved for b in BUDGETS}
        cohorts[cohort] = dict(
            provisional_eligible_clusters={str(b): len(membership[b]) for b in BUDGETS},
            cross_budget_overlap=len(membership[16384] & membership[32768]),
            allocation=allocation_witness(membership, reserved),
        )
    return dict(
        version="nq-prefix-eligibility-v003",
        status=status,
        scanned_records=count,
        expected_records=total_rows,
        unprocessed_records=total_rows - count,
        complete=count == total_rows,
        record_integrity_errors=len(errors),
        input_errors=errors,
        prior_seven_errors=prior,
        prior_errors_observed=prior_observed,
        prior_errors_preserved_for_scanned_positions=sorted(
            prior_observed, key=lambda r: r["id"]
        )
        == sorted(expected_seen, key=lambda r: r["id"]),
        all_seven_prior_errors_preserved=len(prior_observed) == 7
        and sorted(prior_observed, key=lambda r: r["id"])
        == sorted(prior, key=lambda r: r["id"]),
        new_input_errors=[r for r in errors if r["id"] not in prior_ids],
        cohorts=cohorts,
        shared_exclusions=dict(exclusions),
        retention_counts=dict(retentions),
        yes_no_support_counts=dict(yesno),
        pilot_reserved_cluster_ids=sorted(reserved),
        pilot_reservation="all whole-article clusters touched by shard0 rows0 through199 only",
        unresolved_identity_cluster_ids=sorted(unresolved),
        clusters=[
            dict(
                cluster_id=cluster_ids[root],
                example_ids=sorted(g["ids"]),
                articles=sorted(g["articles"]),
                titles=sorted(g["titles"]),
            )
            for root, g in groups.items()
        ],
        preferred_primary_cohort="strict_support",
        cohort_adopted=None,
        disjointness_certified=False,
        near_duplicate_review_pending=True,
        final_split_created=False,
        adequacy_claimed=False,
        model_pilot_admitted=False,
        ready_for_model_evaluation=False,
        model_outcomes_read=False,
        gpu_work_performed=False,
        scientific_gates=dict(
            final_documents_per_budget=64,
            native_headroom_percentage_points=15,
            mapped_fraction_of_native=0.9,
        ),
    )


def commit_record(db, shard, ordinal, row, record):
    prior = {r["id"]: r for r in verified_design()}
    if row["id"] in prior:
        observed = dict(
            shard=shard, ordinal=ordinal, id=row["id"], error=record.get("error")
        )
        if observed != prior[row["id"]]:
            raise base.AuditError(
                "original input error changed or disappeared: "
                + base.canonical_json(observed)
            )
    if "error" in record:
        # Preserve the parsing failure; only intact article identity is used to
        # quarantine related rows. Do not reinterpret broken byte/token spans.
        record["unresolved_identity"] = True
        try:
            article, title, _ = base.article_identity(
                row["document"]["url"], row["document"]["title"]
            )
            record.update(
                article=article,
                title=title,
                original_input_document_sha256=base.sha(
                    base.canonical_json(row["document"]).encode()
                ),
            )
        except (KeyError, TypeError, AttributeError, ValueError):
            record["article_identity_unavailable_after_input_failure"] = True
    return _ORIGINAL_COMMIT(db, shard, ordinal, row, record)


def reused_object(item, directory, budget, source_directory):
    source = Path(source_directory) / Path(item["path"]).name
    destination = directory / source.name
    budget.check()
    if (
        source.is_symlink()
        or not source.is_file()
        or source.stat().st_size != item["size_bytes"]
        or base.file_sha(source) != item["expected_content_sha256_from_lfs"]
    ):
        raise base.AuditError(
            "preverified source object missing or changed; downloads are not permitted by v003"
        )
    if destination.exists():
        if (
            destination.is_symlink()
            or not destination.is_file()
            or base.file_sha(destination) != item["expected_content_sha256_from_lfs"]
        ):
            raise base.AuditError("reused local object changed")
    else:
        budget.check(pending_disk=item["size_bytes"])
        os.link(source, destination)
    return dict(
        path=str(destination),
        source_path=str(source),
        bytes=item["size_bytes"],
        observed_sha256=base.file_sha(destination),
        expected_content_sha256_from_lfs=item["expected_content_sha256_from_lfs"],
        verified=True,
        reused_existing_local_object=True,
        new_download_bytes=0,
    )


def make_policy(identities, source_limit):
    verified_design()
    policy = _ORIGINAL_POLICY(identities, source_limit)
    policy.update(
        version="nq-prefix-eligibility-v003",
        parent_version="nq-eligibility-v002",
        implementation_sha256={
            n: base.file_sha(HERE / n)
            for n in (
                "audit_prefixes.py",
                "audit_full_documents.py",
                "lily_cpu_operator.py",
                "cpu_supervisor.py",
            )
        },
        design_sha256=DESIGN_SHA,
        preregistration_sha256=PREREG_SHA,
        prior_input_failures_sha256=ERRORS_SHA,
        pilot_reservation_sha256=RESERVATION_SHA,
        operator_sha256=base.file_sha(Path(__file__)),
        fixed_provisional_prompt_sha256=base.sha(base.PROMPT.encode()),
        no_truncation=False,
        framing="separately encoded retained initial prefix and unchanged query, pinned front/back",
        input_transform="deterministic initial visible prefix; no answer-directed cutoff or shifted window",
        cutoff_algorithm="minimum covered full-tokenizer original endpoint under both document allowances, last complete visible NQ token, reencode and shorten one visible token until both totals fit",
        cutoffs_constructed_before_retention_cohorts=True,
        globally_longest_prefix_claimed=False,
        cohorts=list(COHORTS),
        preferred_primary_cohort="strict_support",
        cohort_adoption_requires_review=True,
        all_original_annotations_remain_in_scoring=True,
        pilot_reserved_rows=dict(shard=0, ordinals_inclusive=[0, 199]),
        allocation_witness_only=True,
        development_documents_per_budget=24,
        final_documents_per_budget=64,
        cross_budget_sharing="permitted within one partition only; never DEV versus FINAL",
        local_objects_only=True,
        download_permitted=False,
    )
    return policy


def main(argv=None):
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--reuse-object-dir", type=Path, required=True)
    parser.add_argument("--stage", choices=("pilot", "full"), required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--pilot-review-sha256")
    args, remaining = parser.parse_known_args(argv)
    verified_design()
    if args.stage == "full" and not args.pilot_review_sha256:
        parser.error("full continuation requires the reviewed pilot SHA256")
    if args.stage == "pilot" and args.pilot_review_sha256:
        parser.error("a fresh pilot cannot reuse a prior review")
    original_runtime = base.load_runtime

    def load_runtime(*runtime_args):
        if args.stage == "full":
            review_path = HERE / "pilot-review.json"
            if base.file_sha(review_path) != args.pilot_review_sha256:
                raise base.AuditError("reviewed pilot receipt changed")
            review = json.loads(review_path.read_text())
            if (
                review.get("resume_approved") is not True
                or review.get("pilot_supervisor_returncode") != 0
            ):
                raise base.AuditError("pilot is not approved for full continuation")
            for name in (
                "terminal-status.json",
                "audit-policy.json",
                "prefix-feasibility.json",
                "dataset-object-manifest.json",
            ):
                if review.get("work_files_sha256", {}).get(name) != base.file_sha(
                    args.work_dir / name
                ):
                    raise base.AuditError(
                        "pilot work evidence changed before continuation"
                    )
            terminal = json.loads((args.work_dir / "terminal-status.json").read_text())
            if (
                terminal.get("status") != "pilot_complete"
                or terminal.get("summary_complete") is not True
            ):
                raise base.AuditError("complete bounded pilot summary is required")
        return original_runtime(*runtime_args)

    base.load_runtime = load_runtime
    base.analyze_record = analyze_record
    base.make_policy = make_policy
    base.commit_record = commit_record
    base.grouped_summary = grouped_summary
    base.download_object = lambda item, directory, budget: reused_object(
        item, directory, budget, args.reuse_object_dir
    )

    def save(path, value, check=None):
        path = Path(path)
        if path.name == "dev-full-document-eligibility.json":
            path = path.with_name("prefix-feasibility.json")
        return _ORIGINAL_ATOMIC(path, value, check)

    base.atomic_json = save
    return base.main(
        remaining + ["--stage", args.stage, "--work-dir", str(args.work_dir)]
    )


if __name__ == "__main__":
    raise SystemExit(main())
