"""Export only externally approved strict-support NQ DEV cases, never FINAL cases."""

from collections import Counter
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import sqlite3
import zlib

BUDGETS = (16384, 32768)
DEV_COUNT, FINAL_COUNT, RESERVE = 24, 64, 256
MAX_DOCUMENT_BYTES = 256 * 1024 * 1024
RAW_DISCLOSURE = (
    "All original per-annotation HF values from report.annotations[].original; "
    "the outer annotation container was already list-expanded by the audited parser. "
    "This hash is not the byte hash of the original outer columnar container; "
    "original_row_sha256 preserves that source-row binding."
)


class ExportError(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise ExportError(message)


def canonical(value):
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def sha(raw):
    return hashlib.sha256(raw.encode() if isinstance(raw, str) else raw).hexdigest()


def digest(value):
    return sha(canonical(value))


def file_sha(path, check=lambda: None):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while block := stream.read(1024 * 1024):
            check()
            result.update(block)
    return result.hexdigest()


def exact_file(reference, check=lambda: None):
    path = Path(reference["path"])
    require(
        path.is_absolute()
        and not any(p.is_symlink() for p in (path, *path.parents))
        and path.is_file(),
        "input must be an absolute nonsymlink regular file",
    )
    require(
        file_sha(path, check) == reference["sha256"],
        "source file hash mismatch: " + str(path),
    )
    return path


def load_contracts(path):
    spec = importlib.util.spec_from_file_location("nq_export_native_contracts", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def source_fingerprint(refs, check=lambda: None, *, verify=True):
    result = {}
    database = Path(refs["database"]["path"])
    require(
        not any(
            Path(str(database) + suffix).exists()
            for suffix in ("-wal", "-shm", "-journal")
        ),
        "readonly SQLite must have no live journal/WAL/SHM",
    )
    references = dict(refs)
    inventory_path = Path(refs["input_inventory"]["path"])
    inventory = json.loads(inventory_path.read_text())
    for item in inventory["sidecars"]:
        references["source_sidecar:" + item["path"]] = item
    for name, reference in references.items():
        path = Path(reference["path"])
        require(
            path.is_absolute()
            and not any(p.is_symlink() for p in (path, *path.parents))
            and path.is_file(),
            "input must be an absolute nonsymlink regular file",
        )
        checksum = file_sha(path, check)
        result[name] = dict(
            path=str(path), sha256=checksum, size_bytes=path.stat().st_size
        )
        if verify:
            require(
                checksum == reference["sha256"], "source file hash mismatch: " + name
            )
    return result


def write_json(path, value):
    with Path(path).open("x") as stream:
        stream.write(canonical(value) + "\n")


def copy_bound(reference, output, name):
    path = exact_file(reference)
    destination = Path(output) / name
    with destination.open("xb") as stream:
        stream.write(path.read_bytes())
    require(file_sha(destination) == reference["sha256"], "copied evidence differs")
    return dict(path=name, sha256=reference["sha256"])


def validate_approvals(refs, values):
    inventory, result, protocol = (
        values[name]
        for name in ("input_inventory", "grouping_result", "grouping_protocol")
    )
    database = refs["database"]
    expected = dict(
        grouping_result_sha256=refs["grouping_result"]["sha256"],
        grouping_protocol_sha256=refs["grouping_protocol"]["sha256"],
        input_database_sha256=database["sha256"],
        input_bindings_sha256=refs["input_inventory"]["sha256"],
    )
    require(
        inventory["database"]["path"] == database["path"]
        and inventory["database"]["sha256"] == database["sha256"],
        "source SQLite differs from grouping input inventory",
    )
    require(
        protocol.get("input_bindings_sha256") == refs["input_inventory"]["sha256"]
        and protocol.get("input_database_sha256") == database["sha256"],
        "grouping protocol input binding mismatch",
    )
    require(
        result.get("status") == "complete"
        and result.get("protocol_sha256") == refs["grouping_protocol"]["sha256"]
        and result.get("bindings_sha256") == refs["input_inventory"]["sha256"]
        and result.get("input_fingerprint", {})
        .get("files", {})
        .get(database["path"], {})
        .get("sha256")
        == database["sha256"],
        "reviewed grouping result provenance incomplete",
    )
    for item in inventory["sidecars"]:
        require(
            result.get("input_fingerprint", {})
            .get("files", {})
            .get(item["path"], {})
            .get("sha256")
            == item["sha256"],
            "grouping source-sidecar fingerprint differs from inventory",
        )
    for name in ("cohort_review", "grouping_review"):
        review = values[name]
        require(
            review.get("approved_for_native_dev") is True,
            name + " is not approved for native DEV",
        )
        require(
            all(review.get(key) == value for key, value in expected.items()),
            name + " does not bind exact grouping/source evidence",
        )
    require(
        values["cohort_review"].get("cohort") == "strict_support",
        "only externally adopted strict_support is allowed",
    )
    require(
        values["grouping_review"].get("dev_final_disjoint") is True
        and values["grouping_review"].get("near_duplicate_review_complete") is True,
        "grouping/split review incomplete",
    )
    policy = refs["audit_policy"]
    require(
        any(
            item["path"] == policy["path"] and item["sha256"] == policy["sha256"]
            for item in inventory["sidecars"]
        ),
        "original audit policy is not in reviewed input inventory",
    )


def select_panels(result, review, allocation):
    """Recompute existing witness; select solely lexicographic eligible example ID."""
    clusters, owners, membership, pilot = {}, {}, {b: set() for b in BUDGETS}, set()
    for cluster in result["clusters"]:
        identity, members = cluster["cluster_id"], cluster["example_ids"]
        require(
            type(members) is list and members and members == sorted(set(members)),
            "component members must be sorted and unique",
        )
        require(
            all(type(i) is str and str(int(i)) == i for i in members),
            "original example ID must remain exact decimal string",
        )
        require(
            identity == sha("\n".join(members)) and identity not in clusters,
            "component identity hash mismatch/duplicate",
        )
        require(
            not set(members) & owners.keys(),
            "example occurs in multiple document components",
        )
        owners.update((example, identity) for example in members)
        require(
            type(cluster.get("pilot_reserved")) is bool
            and type(cluster.get("quarantine_reasons")) is list,
            "component reservation/quarantine flags invalid",
        )
        eligible = cluster["eligible_case_ids_by_budget"]
        require(
            set(eligible) == {str(b) for b in BUDGETS},
            "component eligibility budgets incomplete",
        )
        for budget in BUDGETS:
            ids = eligible[str(budget)]
            require(
                type(ids) is list
                and ids == sorted(set(ids))
                and set(ids) <= set(members),
                "component eligible IDs invalid",
            )
            require(
                not cluster["quarantine_reasons"] or not ids,
                "quarantined component has eligible cases",
            )
            if ids:
                membership[budget].add(identity)
        require(
            cluster.get("strict_support_budgets")
            == [b for b in BUDGETS if eligible[str(b)]],
            "component strict-support flags disagree",
        )
        if cluster["pilot_reserved"]:
            pilot.add(identity)
        clusters[identity] = cluster
    require(
        len(owners) == result["source_records"],
        "component membership omits source rows",
    )
    witness = allocation(membership, pilot)
    require(
        witness == result["strict_support"]["allocation"]
        and witness.get("feasible_under_observed_grouping") is True,
        "existing deterministic strict-support allocation witness missing or changed",
    )
    dev_panels, final_panels = (
        witness["development_panels"],
        witness["untouched_final_panels"],
    )
    for budget in BUDGETS:
        for panels, count in ((dev_panels, DEV_COUNT), (final_panels, FINAL_COUNT)):
            ids = panels[str(budget)]
            require(
                len(ids) == count
                and len(set(ids)) == count
                and set(ids) <= membership[budget],
                "witness panel count/eligibility mismatch",
            )
    selected_dev = set().union(*(set(dev_panels[str(b)]) for b in BUDGETS))
    final = set().union(*(set(final_panels[str(b)]) for b in BUDGETS))
    dev = pilot | set(witness["additional_development_clusters"]) | selected_dev
    require(not dev & final, "whole-component DEV/FINAL leakage")
    require(
        type(review.get("dev_cluster_ids")) is list
        and review["dev_cluster_ids"] == sorted(dev),
        "review must approve the exact full DEV reservation",
    )
    require(
        type(review.get("final_cluster_ids")) is list
        and review["final_cluster_ids"] == sorted(final),
        "review must reserve the exact witness FINAL union",
    )
    chosen = [
        dict(
            example_id=min(clusters[c]["eligible_case_ids_by_budget"][str(b)]),
            budget=b,
            cluster_id=c,
        )
        for b in BUDGETS
        for c in dev_panels[str(b)]
    ]
    return dict(
        cases=chosen,
        owners=owners,
        clusters=clusters,
        dev=dev,
        final=final,
        pilot=pilot,
        witness=witness,
        final_panels=final_panels,
    )


def original_spans(value):
    required = {"start_token", "end_token", "start_byte", "end_byte"}
    if type(value) is dict:
        require(
            required <= value.keys() and all(type(v) is list for v in value.values()),
            "original short-answer columns invalid",
        )
        require(
            len({len(v) for v in value.values()}) == 1,
            "original short-answer column lengths differ",
        )
        result = [
            dict(zip(value, entry, strict=True))
            for entry in zip(*value.values(), strict=True)
        ]
    else:
        require(
            type(value) is list and all(type(span) is dict for span in value),
            "original short-answer list invalid",
        )
        result = copy.deepcopy(value)
    for span in result:
        require(
            required <= span.keys() and all(type(span[k]) is int for k in required),
            "original span coordinates missing or not exact integers",
        )
        require(
            0 <= span["start_token"] < span["end_token"]
            and 0 <= span["start_byte"] < span["end_byte"],
            "invalid original short span",
        )
        require(
            "text" not in span or type(span["text"]) is str,
            "original short text must be exact string",
        )
    return result


def annotations(report):
    records = report.get("annotations")
    require(
        type(records) is list
        and len(records) >= 2
        and all(type(r) is dict and type(r.get("original")) is dict for r in records),
        "complete original annotation records are required",
    )
    raw = [copy.deepcopy(record["original"]) for record in records]
    converted = []
    for annotation in raw:
        require(
            type(annotation.get("id")) is str
            and str(int(annotation["id"])) == annotation["id"],
            "original annotation ID invalid",
        )
        require(
            type(annotation.get("yes_no_answer")) is int
            and annotation["yes_no_answer"] in (-1, 0, 1),
            "original yes/no enum invalid",
        )
        long = annotation.get("long_answer")
        require(
            type(long) is dict
            and all(
                type(long.get(k)) is int
                for k in (
                    "start_token",
                    "end_token",
                    "start_byte",
                    "end_byte",
                    "candidate_index",
                )
            ),
            "original long-answer fields missing/invalid",
        )
        expanded = copy.deepcopy(annotation)
        expanded["short_answers"] = original_spans(annotation.get("short_answers"))
        converted.append(expanded)
    counts = dict(
        Counter({-1: "NONE", 0: "NO", 1: "YES"}[a["yes_no_answer"]] for a in raw)
    )
    require(
        report.get("yes_no_annotation_counts") == counts,
        "original annotation count/label ledger mismatch",
    )
    canonical(raw)
    canonical(converted)
    return raw, converted


def full_document(payload, expected):
    decoder = zlib.decompressobj()
    raw = decoder.decompress(payload, MAX_DOCUMENT_BYTES + 1)
    require(
        len(raw) <= MAX_DOCUMENT_BYTES
        and decoder.eof
        and not decoder.unused_data
        and not decoder.unconsumed_tail,
        "invalid/oversized original document payload",
    )
    data = json.loads(raw)
    require(
        digest(data["document"]) == expected, "original full-document hash mismatch"
    )
    tokens = data["document"]["tokens"]
    if type(tokens) is dict:
        require(
            tokens
            and all(type(v) is list for v in tokens.values())
            and len({len(v) for v in tokens.values()}) == 1,
            "original document-token columns invalid",
        )
        tokens = [
            dict(zip(tokens, row, strict=True))
            for row in zip(*tokens.values(), strict=True)
        ]
    require(type(tokens) is list, "original document tokens missing")
    mapping, pieces, offset = [], [], 0
    for token in tokens:
        require(
            type(token.get("is_html")) is bool and type(token.get("token")) is str,
            "original visible/HTML token invalid",
        )
        if token["is_html"]:
            mapping.append(None)
        else:
            require(bool(token["token"]), "empty original visible token")
            if pieces:
                offset += 1
            pieces.append(token["token"])
            mapping.append([offset, offset + len(token["token"])])
            offset += len(token["token"])
    require(
        data["text"] == " ".join(pieces) and data["token_to_character"] == mapping,
        "original full text/coordinate sidecar mismatch",
    )
    return data


def trim_sidecar(text, mapping, cutoff):
    require(type(cutoff) is int and 0 < cutoff <= len(text), "invalid retained cutoff")
    retained = [
        (i, span)
        for i, span in enumerate(mapping)
        if span is not None and span[1] <= cutoff
    ]
    require(
        retained and retained[-1][1][1] == cutoff,
        "cutoff fragments a visible token or separator",
    )
    index = retained[-1][0]
    result = copy.deepcopy(mapping[: index + 1])
    require(
        all(span is None or span[1] <= cutoff for span in result),
        "trim contains removed suffix span",
    )
    return result


def export_case(row, document, chosen, prompt):
    report = json.loads(row["report"])
    require(
        "error" not in report and report.get("unresolved_identity") is False,
        "selected input-failure/unresolved record is quarantined",
    )
    require(
        row["example_id"] == chosen["example_id"] == report.get("example_id")
        and row["raw_sha"] == report.get("original_row_sha256")
        and row["document_sha"] == report.get("document_sha256"),
        "original database row/report provenance mismatch",
    )
    require(
        row["visible_sha"]
        == report.get("visible_text_sha256")
        == sha(document["text"]),
        "complete visible-text hash mismatch",
    )
    candidate = report["prefix_variants"][str(chosen["budget"])]
    require(
        candidate.get("budget") == chosen["budget"]
        and candidate.get("cohort_eligible", {}).get("strict_support") is True
        and candidate.get("retention", {}).get("cohorts", {}).get("strict_support")
        is True
        and candidate.get("cutoff_uses_gold") is False
        and candidate.get("length_eligible") is True
        and candidate.get("shared_exclusions") == []
        and candidate.get("length_exclusions") == [],
        "selected prefix is not original strict_support",
    )
    cutoff = candidate["cutoff_char"]
    sidecar = trim_sidecar(document["text"], document["token_to_character"], cutoff)
    prefix, question = document["text"][:cutoff], report["question"]
    require(type(question) is str and bool(question), "original question missing")
    query = prompt.replace("{question}", question)
    require(
        candidate.get("prefix_sha256") == sha(prefix)
        and candidate.get("query_sha256") == sha(query),
        "unchanged prefix/query hash mismatch",
    )
    require(
        candidate.get("original_visible_characters") == len(document["text"])
        and candidate.get("original_visible_tokens")
        == sum(span is not None for span in document["token_to_character"])
        and candidate.get("retained_visible_tokens")
        == sum(span is not None for span in sidecar),
        "audited cutoff/token counts changed",
    )
    raw, converted = annotations(report)
    retention = candidate["retention"]["annotations"]
    require(
        len(retention) == len(raw)
        and [r["annotation_id"] for r in retention] == [a["id"] for a in raw]
        and [r["yes_no_label"] for r in retention] == [a["yes_no_answer"] for a in raw]
        and [r["original_short_span_count"] for r in retention]
        == [len(a["short_answers"]) for a in converted],
        "retention metadata omits/changes original annotations",
    )
    lengths = candidate["lengths"]
    for name in ("source", "target"):
        values = lengths[name]
        require(
            all(
                type(values.get(k)) is int and values[k] >= 0
                for k in (
                    "document_tokens",
                    "query_tokens",
                    "framed_input_tokens",
                    "total_with_reserve",
                )
            )
            and values["total_with_reserve"] == values["framed_input_tokens"] + RESERVE
            and values["document_tokens"] > 0
            and values["framed_input_tokens"]
            >= values["document_tokens"] + values["query_tokens"],
            "audited framed length/reserve mismatch",
        )
    target, source = (
        lengths["target"]["total_with_reserve"],
        lengths["source"]["total_with_reserve"],
    )
    require(
        chosen["budget"] * 9 <= target * 10
        and target <= chosen["budget"]
        and 0 < source <= 40960,
        "unchanged length band/source cap failed",
    )
    case = dict(
        chosen,
        id=f"nq-dev-b{chosen['budget']}-{chosen['example_id']}",
        split="dev",
        prefix=prefix,
        question=question,
        retained_token_to_character=sidecar,
        all_original_annotations=converted,
        raw_original_annotations=raw,
        raw_annotation_representation=RAW_DISCLOSURE,
        original_annotation_count=len(raw),
        raw_annotation_sha256=[digest(a) for a in raw],
        original_annotations_sha256=digest(converted),
        raw_original_annotations_sha256=digest(raw),
        original_row_sha256=row["raw_sha"],
        original_document_sha256=row["document_sha"],
        original_visible_text_sha256=row["visible_sha"],
        original_report_sha256=digest(report),
        prefix_sha256=sha(prefix),
        sidecar_sha256=digest(sidecar),
        audited_query_sha256=sha(query),
        audited_prefix_metadata=copy.deepcopy(candidate),
        audited_lengths=dict(
            source_total_with_reserve=source, target_total_with_reserve=target
        ),
    )
    return case


def build_bundle(
    refs,
    output,
    allocation,
    contracts,
    prompt_bytes,
    check=lambda: None,
    final_check=lambda: None,
):
    """Inputs must already be hash-bound and reviewed; output is a fresh directory."""
    output = Path(output)
    require(
        output.is_dir() and not any(output.iterdir()),
        "exclusive empty output directory required",
    )
    require(
        set(refs)
        == {
            "database",
            "input_inventory",
            "grouping_result",
            "grouping_protocol",
            "audit_policy",
            "cohort_review",
            "grouping_review",
        },
        "exact export input references required",
    )
    fingerprint_before, db = None, None
    try:
        fingerprint_before = source_fingerprint(refs, check)
        write_json(output / "input-before.json", fingerprint_before)
        values = {
            name: json.loads(Path(refs[name]["path"]).read_text())
            for name in refs
            if name != "database"
        }
        validate_approvals(refs, values)
        require(
            sha(prompt_bytes) == contracts.PROMPT_SHA, "frozen scorer prompt changed"
        )
        policy = values["audit_policy"]
        require(
            policy.get("reserve") == RESERVE
            and policy.get("source_limit") == 40960
            and policy.get("total_band_inclusive") == [0.9, 1.0]
            and policy.get("fixed_provisional_prompt_sha256") == contracts.PROMPT_SHA,
            "original framing/reserve/length policy changed",
        )
        selected = select_panels(
            values["grouping_result"], values["grouping_review"], allocation
        )
        database = Path(refs["database"]["path"])
        require(
            output.resolve() not in database.resolve().parents,
            "source database must be outside output",
        )
        db = sqlite3.connect(database.as_uri() + "?mode=ro&immutable=1", uri=True)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA query_only=ON")
        db.execute("PRAGMA cache_size=-16384")
        db.set_progress_handler(lambda: (check() or 0), 10000)
        positions = {
            r["example_id"]: (r["shard"], r["ordinal"])
            for r in db.execute("SELECT example_id,shard,ordinal FROM records")
        }
        require(
            set(positions) == set(selected["owners"])
            and len(positions) == values["grouping_result"]["source_records"],
            "grouping omits original database rows",
        )
        for identity, cluster in selected["clusters"].items():
            actual_pilot = any(
                positions[i][0] == 0 and 0 <= positions[i][1] < 200
                for i in cluster["example_ids"]
            )
            require(
                actual_pilot == cluster["pilot_reserved"],
                "pilot reservation changed during export",
            )
        (output / "cases").mkdir()
        entries = []
        for chosen in selected["cases"]:
            check()
            fetched = db.execute(
                "SELECT * FROM records WHERE example_id=?", (chosen["example_id"],)
            ).fetchall()
            require(len(fetched) == 1, "selected original record missing or duplicated")
            row = fetched[0]
            payload = db.execute(
                "SELECT payload FROM documents WHERE sha=?", (row["document_sha"],)
            ).fetchone()
            require(payload is not None, "selected original document payload missing")
            document = full_document(payload[0], row["document_sha"])
            case = export_case(row, document, chosen, prompt_bytes.decode())
            entry = {
                key: case[key] for key in ("id", "example_id", "budget", "cluster_id")
            }
            contracts.validate_case(case, entry)
            relative = "cases/" + case["id"] + ".json"
            write_json(output / relative, case)
            entries.append(
                dict(entry, path=relative, sha256=file_sha(output / relative))
            )
        manifest = dict(
            schema="nq-native-dev-manifest-v001",
            split="dev",
            cohort="strict_support",
            scoring_protocol_sha256=contracts.SCORING_PROTOCOL_SHA,
            prompt_sha256=contracts.PROMPT_SHA,
            source_database_sha256=refs["database"]["sha256"],
            cases=entries,
            grouping_limitations=dict(
                hashed_shingle_collision_risk=values["grouping_protocol"][
                    "collision_risk"
                ],
                external_redirect_resolution_performed=False,
                scope="Reviewed observed identity + exact hashed-shingle-set protocol; not omniscient semantic disjointness.",
            ),
        )
        for name in (
            "cohort_review",
            "grouping_review",
            "audit_policy",
            "grouping_result",
            "grouping_protocol",
            "input_inventory",
        ):
            manifest[name] = copy_bound(
                refs[name], output, name.replace("_", "-") + ".json"
            )
        (output / "prompt.txt").write_bytes(prompt_bytes)
        manifest["prompt"] = dict(path="prompt.txt", sha256=sha(prompt_bytes))
        partitions = dict(
            schema="nq-native-partition-metadata-v001",
            dev_cluster_ids=sorted(selected["dev"]),
            final_cluster_ids=sorted(selected["final"]),
            development_panels=selected["witness"]["development_panels"],
            final_panels=selected["final_panels"],
            development_final_overlap=0,
            pilot_final_overlap=0,
            components=[
                dict(
                    c,
                    partition="dev-reserved"
                    if c["cluster_id"] in selected["dev"]
                    else "final-reserved"
                    if c["cluster_id"] in selected["final"]
                    else "unused",
                )
                for c in values["grouping_result"]["clusters"]
            ],
            model_outcomes_seen=False,
        )
        final_metadata = dict(
            schema="nq-final-reservation-metadata-only-v001",
            model_cases_emitted=False,
            final_cluster_ids=sorted(selected["final"]),
            panels=selected["final_panels"],
            members={
                c: selected["clusters"][c]["example_ids"]
                for c in sorted(selected["final"])
            },
        )
        for key, value, name in (
            ("partition_metadata", partitions, "partition-metadata.json"),
            ("final_reservations", final_metadata, "final-reserved-metadata.json"),
        ):
            write_json(output / name, value)
            manifest[key] = dict(path=name, sha256=file_sha(output / name))
        write_json(output / "manifest.pending.json", manifest)
        manifest_sha = file_sha(output / "manifest.pending.json")
        contracts.load_manifest(output / "manifest.pending.json", manifest_sha)
        db.close()
        db = None
        fingerprint_after = source_fingerprint(refs, check, verify=False)
        write_json(output / "input-after.json", fingerprint_after)
        require(
            fingerprint_before == fingerprint_after,
            "source files changed during export",
        )
        final_check()
        (output / "manifest.pending.json").replace(output / "manifest.json")
        receipt = dict(
            status="complete",
            manifest_sha256=manifest_sha,
            cases=48,
            split="dev",
            cohort="strict_support",
            input_unchanged_verified=True,
            final_model_cases_emitted=False,
            model_outcomes_seen=False,
            approval_synthesized=False,
            selection="existing witness; smallest eligible original example ID lexicographically",
        )
        write_json(output / "export-status.json", receipt)
        return receipt
    except BaseException as exc:
        if db is not None:
            db.close()
        after = None
        finalization_error = None
        try:
            after = source_fingerprint(refs, check, verify=False)
            if not (output / "input-after.json").exists():
                write_json(output / "input-after.json", after)
        except BaseException as final_exc:
            finalization_error = type(final_exc).__name__ + ": " + str(final_exc)
        write_json(
            output / "export-status.json",
            dict(
                status="failed",
                error=type(exc).__name__ + ": " + str(exc),
                finalization_error=finalization_error,
                input_unchanged_verified=fingerprint_before is not None
                and fingerprint_before == after,
                final_model_cases_emitted=False,
                model_outcomes_seen=False,
                approval_synthesized=False,
            ),
        )
        raise
