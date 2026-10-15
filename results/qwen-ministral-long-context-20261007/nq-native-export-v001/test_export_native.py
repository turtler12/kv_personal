"""Synthetic inputs/reviews only; these fixtures never authorize a real corpus export."""

import copy
import importlib.util
import json
from pathlib import Path
import sqlite3
import zlib

import pytest

import export_native as e

HERE = Path(__file__).resolve().parent


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def fixture(tmp_path):
    contracts = e.load_contracts(HERE.parent / "nq-native-candidate-v001/contracts.py")
    grouping = load(
        HERE.parent / "nq-document-grouping-v001/grouping.py", "export_test_grouping"
    )
    allocate = grouping.pinned_helpers(HERE.parent / "nq-prefix-eligibility-v003")[0]
    prompt = (HERE.parent / "nq-scoring-adapter-v001/prompt.txt").read_bytes()
    source = tmp_path / "source"
    source.mkdir()
    database = source / "audit.sqlite"
    db = sqlite3.connect(database)
    db.execute("CREATE TABLE documents (sha TEXT PRIMARY KEY,payload BLOB)")
    db.execute(
        "CREATE TABLE records (shard INTEGER,ordinal INTEGER,example_id TEXT PRIMARY KEY,raw_sha TEXT,document_sha TEXT,article TEXT,title TEXT,visible_sha TEXT,report TEXT)"
    )
    raw_annotations = [
        dict(
            id=str(i),
            yes_no_answer=-1,
            long_answer=dict(
                start_token=1,
                end_token=4,
                start_byte=10,
                end_byte=40,
                candidate_index=0,
            ),
            short_answers=dict(
                start_token=[1, 1, 3, 1],
                end_token=[4, 2, 4, 4],
                start_byte=[10, 10, 30, 10],
                end_byte=[40, 20, 40, 40],
                text=["Alpha βeta", "Alpha", "βeta", "Alpha βeta"],
            ),
            extra_original_field="preserved",
        )
        for i in (1, 2)
    ]
    raw_annotations.append(
        dict(
            id="3",
            yes_no_answer=-1,
            long_answer=dict(
                start_token=-1,
                end_token=-1,
                start_byte=-1,
                end_byte=-1,
                candidate_index=-1,
            ),
            short_answers=dict(
                start_token=[], end_token=[], start_byte=[], end_byte=[], text=[]
            ),
        )
    )
    tokens = [
        dict(token=t, is_html=html, start_byte=i * 10, end_byte=i * 10 + 5)
        for i, (t, html) in enumerate(
            [
                ("<p>", True),
                ("Alpha", False),
                ("<b>", True),
                ("βeta", False),
                ("Gamma", False),
                ("Delta", False),
                ("</p>", True),
            ]
        )
    ]
    text = "Alpha βeta Gamma Delta"
    mapping = [None, [0, 5], None, [6, 10], [11, 16], [17, 22], None]
    clusters, report_template = [], None
    for index in range(88):
        example = str(10000 + index)
        document = dict(
            title=f"Document {index}",
            url=f"https://en.wikipedia.org/wiki/Document_{index}",
            html="original-" + example,
            tokens=tokens,
        )
        document_sha = e.digest(document)
        db.execute(
            "INSERT INTO documents VALUES (?,?)",
            (
                document_sha,
                zlib.compress(
                    e.canonical(
                        dict(document=document, text=text, token_to_character=mapping)
                    ).encode()
                ),
            ),
        )
        question = "Which words?"
        variants = {}
        for budget in e.BUDGETS:
            length = budget - 128
            variants[str(budget)] = dict(
                budget=budget,
                cutoff_char=10,
                retained_visible_tokens=2,
                original_visible_tokens=4,
                original_visible_characters=22,
                prefix_sha256=e.sha(text[:10]),
                query_sha256=e.sha(prompt.decode().replace("{question}", question)),
                cutoff_uses_gold=False,
                length_eligible=True,
                length_exclusions=[],
                shared_exclusions=[],
                cohort_eligible=dict(strict_support=True),
                retention=dict(
                    cohorts=dict(strict_support=True),
                    annotations=[
                        dict(
                            annotation_id=a["id"],
                            yes_no_label=a["yes_no_answer"],
                            original_short_span_count=len(a["short_answers"]["text"]),
                        )
                        for a in raw_annotations
                    ],
                ),
                lengths={
                    name: dict(
                        document_tokens=length - 400,
                        query_tokens=100,
                        framed_input_tokens=length - 256,
                        total_with_reserve=length,
                    )
                    for name in ("source", "target")
                },
            )
        raw_sha = e.sha("original raw source row " + example)
        report = dict(
            example_id=example,
            original_row_sha256=raw_sha,
            document_sha256=document_sha,
            visible_text_sha256=e.sha(text),
            unresolved_identity=False,
            evidence_complete=True,
            question=question,
            annotations=[dict(original=a) for a in raw_annotations],
            yes_no_annotation_counts={"NONE": 3},
            prefix_variants=variants,
        )
        db.execute(
            "INSERT INTO records VALUES (?,?,?,?,?,?,?,?,?)",
            (
                0 if index < 24 else 1,
                index,
                example,
                raw_sha,
                document_sha,
                "article" + example,
                "article" + example,
                e.sha(text),
                e.canonical(report),
            ),
        )
        identity = e.sha(example)
        clusters.append(
            dict(
                cluster_id=identity,
                example_ids=[example],
                articles=["article" + example],
                titles=["article" + example],
                pilot_reserved=index < 24,
                quarantine_reasons=[],
                strict_support_budgets=list(e.BUDGETS),
                eligible_case_ids_by_budget={str(b): [example] for b in e.BUDGETS},
            )
        )
        if index == 0:
            report_template = report
    db.commit()
    db.close()
    membership = {b: {c["cluster_id"] for c in clusters} for b in e.BUDGETS}
    pilot = {c["cluster_id"] for c in clusters if c["pilot_reserved"]}
    witness = allocate(membership, pilot)
    dev = (
        pilot
        | set(witness["additional_development_clusters"])
        | set().union(*map(set, witness["development_panels"].values()))
    )
    final = set().union(*map(set, witness["untouched_final_panels"].values()))
    policy = dict(
        reserve=256,
        source_limit=40960,
        total_band_inclusive=[0.9, 1.0],
        fixed_provisional_prompt_sha256=contracts.PROMPT_SHA,
    )

    def write(name, value):
        path = source / (name + ".json")
        path.write_text(e.canonical(value))
        return dict(path=str(path), sha256=e.file_sha(path))

    refs = dict(
        database=dict(path=str(database), sha256=e.file_sha(database)),
        audit_policy=write("policy", policy),
    )
    refs["input_inventory"] = write(
        "inventory", dict(database=refs["database"], sidecars=[refs["audit_policy"]])
    )
    refs["grouping_protocol"] = write(
        "grouping-protocol",
        dict(
            input_bindings_sha256=refs["input_inventory"]["sha256"],
            input_database_sha256=refs["database"]["sha256"],
            collision_risk="synthetic hashed-set fixture, collision risk retained",
        ),
    )
    result = dict(
        status="complete",
        source_records=88,
        protocol_sha256=refs["grouping_protocol"]["sha256"],
        bindings_sha256=refs["input_inventory"]["sha256"],
        input_fingerprint=dict(
            files={
                str(database): dict(sha256=refs["database"]["sha256"]),
                refs["audit_policy"]["path"]: dict(
                    sha256=refs["audit_policy"]["sha256"]
                ),
            }
        ),
        clusters=clusters,
        strict_support=dict(allocation=witness),
    )
    refs["grouping_result"] = write("grouping-result", result)
    common = dict(
        approved_for_native_dev=True,
        grouping_result_sha256=refs["grouping_result"]["sha256"],
        grouping_protocol_sha256=refs["grouping_protocol"]["sha256"],
        input_database_sha256=refs["database"]["sha256"],
        input_bindings_sha256=refs["input_inventory"]["sha256"],
    )
    refs["cohort_review"] = write(
        "cohort-review",
        dict(common, cohort="strict_support", synthetic_test_fixture=True),
    )
    refs["grouping_review"] = write(
        "grouping-review",
        dict(
            common,
            dev_final_disjoint=True,
            near_duplicate_review_complete=True,
            dev_cluster_ids=sorted(dev),
            final_cluster_ids=sorted(final),
            synthetic_test_fixture=True,
        ),
    )
    output = tmp_path / "bundle"
    output.mkdir()
    return dict(
        refs=refs,
        output=output,
        contracts=contracts,
        allocate=allocate,
        prompt=prompt,
        result=result,
        report=report_template,
        raw=raw_annotations,
        source=source,
    )


def run(f):
    return e.build_bundle(
        f["refs"], f["output"], f["allocate"], f["contracts"], f["prompt"]
    )


def alter_reference(f, name, mutate):
    reference = f["refs"][name]
    path = Path(reference["path"])
    value = json.loads(path.read_text())
    mutate(value)
    path.write_text(e.canonical(value))
    reference["sha256"] = e.file_sha(path)


def test_full_dev48_bundle_passes_native_contracts_without_final_cases(fixture):
    f = fixture
    status = run(f)
    assert status["status"] == "complete" and status["input_unchanged_verified"]
    manifest, cases = f["contracts"].load_manifest(
        f["output"] / "manifest.json", status["manifest_sha256"]
    )
    assert len(cases) == 48 and {c["split"] for c in cases} == {"dev"}
    assert all(
        c["retained_token_to_character"] == [None, [0, 5], None, [6, 10]] for c in cases
    )
    assert all(
        c["prefix"] == "Alpha βeta" and c["raw_original_annotations"] == f["raw"]
        for c in cases
    )
    assert all(
        c["raw_annotation_sha256"] == [e.digest(a) for a in f["raw"]] for c in cases
    )
    assert (
        cases[0]["all_original_annotations"][0]["short_answers"][0]
        == cases[0]["all_original_annotations"][0]["short_answers"][3]
    )
    assert "text" in cases[0]["all_original_annotations"][0]["short_answers"][0]
    assert len(cases[0]["all_original_annotations"]) == 3
    final = json.loads((f["output"] / "final-reserved-metadata.json").read_text())
    assert all(len(v) == 64 for v in final["panels"].values())
    assert not final["model_cases_emitted"] and "cases" not in final
    assert len(list((f["output"] / "cases").glob("*.json"))) == 48
    assert (
        Path(f["refs"]["audit_policy"]["path"]).read_bytes()
        == (f["output"] / manifest["audit_policy"]["path"]).read_bytes()
    )


@pytest.mark.parametrize(
    "name,key,value",
    [
        ("cohort_review", "approved_for_native_dev", False),
        ("cohort_review", "cohort", "strict_short"),
        ("grouping_review", "approved_for_native_dev", False),
        ("grouping_review", "near_duplicate_review_complete", False),
        ("grouping_review", "grouping_result_sha256", "0" * 64),
        ("cohort_review", "input_database_sha256", "0" * 64),
    ],
)
def test_missing_or_unbound_external_approval_fails_closed(fixture, name, key, value):
    alter_reference(fixture, name, lambda v: v.update({key: value}))
    with pytest.raises(e.ExportError):
        run(fixture)
    assert not (fixture["output"] / "manifest.json").exists()
    assert (
        json.loads((fixture["output"] / "export-status.json").read_text())["status"]
        == "failed"
    )


def test_final_cluster_overlap_is_rejected(fixture):
    alter_reference(
        fixture,
        "grouping_review",
        lambda v: v["final_cluster_ids"].append(v["dev_cluster_ids"][0]),
    )
    with pytest.raises(e.ExportError, match="FINAL"):
        run(fixture)


def test_grouping_provenance_mutation_not_repaired(fixture):
    Path(fixture["refs"]["grouping_result"]["path"]).write_text("{}")
    with pytest.raises(e.ExportError, match="hash mismatch"):
        run(fixture)
    assert not (fixture["output"] / "manifest.json").exists()


def test_selected_quarantined_or_overlapping_component_rejected(fixture):
    result = copy.deepcopy(fixture["result"])
    result["clusters"][0]["quarantine_reasons"] = ["unresolved_identity"]
    review = json.loads(Path(fixture["refs"]["grouping_review"]["path"]).read_text())
    with pytest.raises(e.ExportError, match="quarantined"):
        e.select_panels(result, review, fixture["allocate"])
    result = copy.deepcopy(fixture["result"])
    result["clusters"][1]["example_ids"] = result["clusters"][0]["example_ids"]
    with pytest.raises(e.ExportError):
        e.select_panels(result, review, fixture["allocate"])


def test_selection_uses_lexicographic_ids_only(fixture):
    result = copy.deepcopy(fixture["result"])
    component = result["clusters"][0]
    old = component["cluster_id"]
    component["example_ids"] = ["10000", "999"]
    component["cluster_id"] = e.sha("\n".join(component["example_ids"]))
    component["eligible_case_ids_by_budget"] = {
        str(b): ["10000", "999"] for b in e.BUDGETS
    }
    result["source_records"] += 1
    pools = {b: {c["cluster_id"] for c in result["clusters"]} for b in e.BUDGETS}
    pilot = {c["cluster_id"] for c in result["clusters"] if c["pilot_reserved"]}
    result["strict_support"]["allocation"] = fixture["allocate"](pools, pilot)
    review = json.loads(Path(fixture["refs"]["grouping_review"]["path"]).read_text())
    review["dev_cluster_ids"] = sorted(
        (set(review["dev_cluster_ids"]) - {old}) | {component["cluster_id"]}
    )
    chosen = e.select_panels(result, review, fixture["allocate"])["cases"]
    assert all(
        c["example_id"] == "10000"
        for c in chosen
        if c["cluster_id"] == component["cluster_id"]
    )


@pytest.mark.parametrize("cutoff", [0, 1, 4, 6, 7, 9, 11, 23, True])
def test_cutoff_must_end_exact_whole_visible_token(cutoff):
    with pytest.raises(e.ExportError):
        e.trim_sidecar(
            "Alpha βeta Gamma Delta",
            [None, [0, 5], None, [6, 10], [11, 16], [17, 22], None],
            cutoff,
        )


def test_raw_annotations_preserve_overlap_order_duplicates_and_all_fields(fixture):
    raw, converted = e.annotations(fixture["report"])
    assert raw == fixture["raw"]
    assert converted == fixture["contracts"].canonical_annotations(raw)
    assert converted[0]["extra_original_field"] == "preserved"
    assert [s["start_token"] for s in converted[0]["short_answers"]] == [1, 1, 3, 1]


@pytest.mark.parametrize(
    "mutation",
    [
        lambda r: r["annotations"].pop(),
        lambda r: r["annotations"][0].pop("original"),
        lambda r: r["annotations"][0]["original"]["short_answers"]["text"].pop(),
        lambda r: r["annotations"][0]["original"]["short_answers"][
            "start_token"
        ].__setitem__(0, True),
        lambda r: r["annotations"][0]["original"]["short_answers"].pop("end_byte"),
        lambda r: r["annotations"][0]["original"].update(yes_no_answer=False),
    ],
)
def test_missing_annotations_and_lossy_column_conversion_rejected(fixture, mutation):
    report = copy.deepcopy(fixture["report"])
    mutation(report)
    with pytest.raises(e.ExportError):
        e.annotations(report)


def selected_record(f):
    db = sqlite3.connect(f["refs"]["database"]["path"])
    db.row_factory = sqlite3.Row
    row = dict(
        db.execute("SELECT * FROM records WHERE example_id=?", ("10000",)).fetchone()
    )
    payload = db.execute(
        "SELECT payload FROM documents WHERE sha=?", (row["document_sha"],)
    ).fetchone()[0]
    db.close()
    return (
        row,
        e.full_document(payload, row["document_sha"]),
        dict(example_id="10000", budget=16384, cluster_id=e.sha("10000")),
    )


@pytest.mark.parametrize(
    "mutation",
    [
        lambda r: r.update(original_row_sha256="0" * 64),
        lambda r: r.update(document_sha256="0" * 64),
        lambda r: r.update(visible_text_sha256="0" * 64),
        lambda r: r.update(question="Changed question"),
        lambda r: r.update(unresolved_identity=True),
        lambda r: r["prefix_variants"]["16384"].update(prefix_sha256="0" * 64),
        lambda r: r["prefix_variants"]["16384"].update(query_sha256="0" * 64),
        lambda r: r["prefix_variants"]["16384"].update(cutoff_char=9),
        lambda r: r["prefix_variants"]["16384"].update(retained_visible_tokens=3),
        lambda r: r["prefix_variants"]["16384"].update(cutoff_uses_gold=True),
        lambda r: r["prefix_variants"]["16384"]["lengths"]["target"].update(
            total_with_reserve=16385
        ),
        lambda r: r["prefix_variants"]["16384"]["retention"]["annotations"].pop(),
    ],
)
def test_original_row_prefix_and_annotation_provenance_mutation_rejected(
    fixture, mutation
):
    row, document, chosen = selected_record(fixture)
    report = json.loads(row["report"])
    mutation(report)
    row["report"] = e.canonical(report)
    with pytest.raises(e.ExportError):
        e.export_case(row, document, chosen, fixture["prompt"].decode())


@pytest.mark.parametrize(
    "mutation",
    [
        lambda d: d.update(text="Altered visible text"),
        lambda d: d["token_to_character"].__setitem__(0, [0, 1]),
        lambda d: d["document"].update(title="Altered original title"),
    ],
)
def test_document_hash_and_coordinate_mutation_rejected(fixture, mutation):
    row, document, _ = selected_record(fixture)
    mutation(document)
    with pytest.raises(e.ExportError):
        e.full_document(
            zlib.compress(e.canonical(document).encode()), row["document_sha"]
        )


def test_nonempty_output_and_live_database_journal_rejected(fixture):
    (fixture["output"] / "existing").write_text("preserve")
    with pytest.raises(e.ExportError, match="empty output"):
        run(fixture)
    assert (fixture["output"] / "existing").read_text() == "preserve"
    (fixture["output"] / "existing").unlink()
    Path(fixture["refs"]["database"]["path"] + "-wal").write_bytes(b"live")
    with pytest.raises(e.ExportError, match="journal"):
        run(fixture)
    assert not (fixture["output"] / "manifest.json").exists()


def test_unchanged_input_check_detects_mid_export_mutation(fixture):
    original = fixture["contracts"].load_manifest

    def mutate_after_validation(*args):
        result = original(*args)
        Path(fixture["refs"]["grouping_review"]["path"]).write_text("{}")
        return result

    fixture["contracts"].load_manifest = mutate_after_validation
    with pytest.raises(e.ExportError, match="changed during export"):
        run(fixture)
    receipt = json.loads((fixture["output"] / "export-status.json").read_text())
    assert (
        receipt["status"] == "failed" and receipt["input_unchanged_verified"] is False
    )
    assert not (fixture["output"] / "manifest.json").exists()
    assert (fixture["output"] / "manifest.pending.json").is_file()


def test_unselected_source_sidecar_is_still_hashed(fixture):
    extra = fixture["source"] / "source-ledger.json"
    extra.write_text("{}")
    alter_reference(
        fixture,
        "input_inventory",
        lambda v: v["sidecars"].append(dict(path=str(extra), sha256=e.file_sha(extra))),
    )
    extra.write_text('{"changed":true}')
    with pytest.raises(e.ExportError, match="source_sidecar"):
        run(fixture)
    assert not (fixture["output"] / "manifest.json").exists()


def test_external_input_reference_finalization_failure_never_promotes(fixture):
    def changed():
        raise e.ExportError("external input references changed")

    with pytest.raises(e.ExportError, match="external input references"):
        e.build_bundle(
            fixture["refs"],
            fixture["output"],
            fixture["allocate"],
            fixture["contracts"],
            fixture["prompt"],
            final_check=changed,
        )
    assert not (fixture["output"] / "manifest.json").exists()
    assert (fixture["output"] / "manifest.pending.json").is_file()


def test_worker_fixture_exports_only_with_explicit_test_resource_substitution(
    fixture, monkeypatch
):
    import run_export as runner
    import time
    from types import SimpleNamespace

    inputs = fixture["source"] / "export-inputs.json"
    inputs.write_text(e.canonical(fixture["refs"]))
    monkeypatch.setattr(
        runner,
        "verify_bundle",
        lambda _: dict(
            input_database_sha256=fixture["refs"]["database"]["sha256"],
            input_inventory_sha256=fixture["refs"]["input_inventory"]["sha256"],
        ),
    )

    class FixtureBudget:
        def __init__(self, *_):
            pass

        def check(self):
            pass

    monkeypatch.setattr(
        runner,
        "grouping_runtime",
        lambda: SimpleNamespace(
            restrict_worker=lambda: None,
            Budget=FixtureBudget,
            grouping=SimpleNamespace(pinned_helpers=lambda _: (fixture["allocate"],)),
        ),
    )
    code = runner.worker(
        dict(
            output_dir=str(fixture["output"]),
            inputs=str(inputs),
            inputs_sha256=e.file_sha(inputs),
            protocol_sha256="synthetic-test-only",
            started_monotonic=time.monotonic(),
        )
    )
    assert code == 0
    assert (
        json.loads((fixture["output"] / "worker-status.json").read_text())["status"]
        == "complete"
    )
    assert (fixture["output"] / "bundle/manifest.json").is_file()


def test_protocol_mutation_rejected_before_dependency_import(tmp_path, monkeypatch):
    import run_export as runner

    monkeypatch.setattr(runner, "HERE", tmp_path)
    (tmp_path / "protocol.json").write_text("{}")
    with pytest.raises(e.ExportError, match="protocol hash"):
        runner.verify_bundle("0" * 64)


def test_supervisor_refuses_existing_output_without_mutation(fixture):
    import run_export as runner
    from types import SimpleNamespace

    marker = fixture["output"] / "preserved"
    marker.write_text("existing output")
    with pytest.raises(FileExistsError):
        runner.supervise(SimpleNamespace(output_dir=fixture["output"]))
    assert marker.read_text() == "existing output"
