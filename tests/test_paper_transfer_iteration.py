"""Offline data isolation and reporting contracts for transfer iteration."""
import io
import json
from pathlib import Path
import sys
import tarfile
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "research" / "paper_replication"))
import benchmark_qa as qa
import iterate_transfer as iteration
import iteration_data as data


def case(dataset="qasper", identifier="new", context=None, question="How does it work?"):
    return data.make_case(dataset, identifier, context or "A novel context. " * 20,
                          question, ["ANSWER_SENTINEL"], "revision", "article")


def test_normalization_and_exclusion_reason_precedence():
    calibration = [{"source_id": "seen", "text": "Old calibration material. " * 20,
                    "question": "What is this mechanism?"}]
    benchmark = [case(identifier="oldbenchmark", context="Previous benchmark paper. " * 20)]
    excluded = data.Exclusions(calibration, benchmark)
    novel = "Never encountered material. " * 20
    assert data.fingerprint("Mixed CASE, punctuation!") == data.fingerprint("mixed case punctuation")
    assert excluded.reason("seen", novel, "new question") == "source_id"
    assert excluded.reason("oldbenchmark", novel, "new question") == "source_id"
    assert excluded.reason("new", novel, "WHAT is this MECHANISM!") == "calibration_question"
    assert excluded.reason("new", "OLD CALIBRATION material " * 20, "new") == "normalized_context"
    assert excluded.reason("new", "PREVIOUS BENCHMARK paper " * 20, "new") == "normalized_context"
    assert excluded.reason("new", novel, "new question") is None


def test_shared_span_rejects_containment_even_after_candidate_prefix_shift():
    old = " ".join(f"oldword{i}" for i in range(128))
    excluded = data.Exclusions([{"source_id": "old", "text": old, "question": "old question"}], [])
    shared = " ".join(f"oldword{i}" for i in range(32, 96))
    candidate = "novel prefix token " + shared + " novel tail"
    assert excluded.reason("new", candidate, "new question") == "shared_64_word_span"


@pytest.mark.parametrize("length", [99, 48001])
def test_unused_context_bounds_reject_extremes(length):
    assert data.Exclusions([], []).reason("new", "x" * length, "q") == "context_character_bound"


@pytest.mark.parametrize("answer,expected", [
    ({"unanswerable": True, "yes_no": True}, "unanswerable"),
    ({"yes_no": True}, "yes"),
    ({"yes_no": False}, "no"),
    ({"yes_no": None, "free_form_answer": "a mechanism"}, "a mechanism"),
    ({"free_form_answer": "", "extractive_spans": ["first", "second"]}, "first, second"),
    ({"extractive_spans": []}, ""),
])
def test_qasper_answer_types_and_precedence(answer, expected):
    assert data.qasper_answer(answer) == expected


@pytest.mark.parametrize("dataset", ["qasper", "hotpotqa"])
def test_case_prompt_partition_roundtrip_and_no_gold_in_model_inputs(dataset):
    context = "Distinctive scientific paragraph. " * 10
    question = "What causes the effect?"
    prepared = case(dataset, context=context, question=question)
    assert data.context_from_case(prepared) == context
    converted = iteration.qa_rows(prepared)
    full = converted[0]["text"] + "\n\n" + converted[0]["question"]
    assert full == qa.PROMPTS[dataset].format(context=context, input=question)
    assert "ANSWER_SENTINEL" not in full
    assert prepared["max_new_tokens"] == qa.MAX_NEW_TOKENS[dataset]
    assert prepared["context_sha256"] == data.fingerprint(context)
    modified = data.make_case(dataset, "new", context, question, ["another answer"],
                              "revision", "article")
    assert prepared["id"] == modified["id"]
    assert prepared["case_sha256"] != modified["case_sha256"]


def test_prompt_helpers_reject_unknown_framing_or_missing_separator():
    prepared = case()
    prepared["shared_text"] = "unexpected wrapper"
    with pytest.raises(ValueError, match="unknown frozen prompt"):
        data.context_from_case(prepared)
    prepared = case()
    prepared["question_suffix"] = prepared["question_suffix"].lstrip()
    with pytest.raises(ValueError, match="expected separator"):
        iteration.qa_rows(prepared)


def test_quality_macro_is_task_balanced_and_bootstrap_is_in_percentage_points():
    rows = [{"dataset": "qasper", "scores": {"native": .6, "base": .2, "anchor32": .3}}]
    rows.extend({"dataset": "hotpotqa", "scores": {"native": .8, "base": .4, "anchor32": .5}}
                for _ in range(3))
    report = iteration.report_quality(rows, ["base", "anchor32"])
    assert report["count"] == 4
    assert report["macro_f1"] == pytest.approx({"native": 70, "base": 30, "anchor32": 40})
    assert report["interval_units"] == "F1 percentage points"
    for dataset in ("qasper", "hotpotqa"):
        assert report["by_dataset"][dataset]["paired_delta_vs_base_ci"]["anchor32"] == pytest.approx([10, 10])
    # Pairing matters: equal improvements yield a degenerate interval even when
    # the individual left/right scores differ considerably across questions.
    assert qa.paired_bootstrap_ci([.2, .9], [.1, .8], samples=100, seed=17) == pytest.approx([10, 10])


def test_selection_maximizes_development_macro_then_minimizes_recomputed_tokens():
    report = {"macro_f1": {name: 40 for name in iteration.VARIANTS}}
    assert iteration.select_variant(report, list(iteration.VARIANTS)) == "base"
    report["macro_f1"]["replay256"] = 40.01
    assert iteration.select_variant(report, list(iteration.VARIANTS)) == "replay256"
    report["macro_f1"]["anchor32"] = 40.01
    assert iteration.select_variant(report, list(iteration.VARIANTS)) == "anchor32"


def test_selection_final_tie_is_deterministic_name_order(monkeypatch):
    monkeypatch.setattr(iteration, "VARIANTS", {"beta": (1, 1), "alpha": (2, 0)})
    report = {"macro_f1": {"beta": 40, "alpha": 40}}
    assert iteration.select_variant(report, ["beta", "alpha"]) == "alpha"


def qasper_archive():
    papers = {}
    for i in range(4):
        papers[f"paper{i}"] = {
            "title": f"Title{i}", "abstract": f"uniqueabstract{i} " * 20,
            "full_text": [{"section_name": "Introduction", "paragraphs": [f"uniquecontent{i} " * 20]}],
            "qas": [{"question_id": f"paper{i}-q{j}", "question": f"Explain contribution {i} number {j}",
                     "answers": [{"answer": {"yes_no": True}}]} for j in range(2)],
        }
    payload = json.dumps(papers).encode()
    stream = io.BytesIO()
    with tarfile.open(fileobj=stream, mode="w:gz") as archive:
        member = tarfile.TarInfo("qasper-train-v0.3.json")
        member.size = len(payload)
        archive.addfile(member, io.BytesIO(payload))
    return stream.getvalue()


def test_offline_prepare_freezes_disjoint_splits_one_question_per_article_and_provenance(tmp_path, monkeypatch):
    calibration = tmp_path / "calibration.jsonl"
    benchmark = tmp_path / "benchmark.jsonl"
    qa.write_jsonl(calibration, [])
    qa.write_jsonl(benchmark, [])
    archive = qasper_archive()
    monkeypatch.setattr(data.urllib.request, "urlopen", lambda *_args, **_kwargs: io.BytesIO(archive))
    hotpot = [{"id": f"hp{i}", "question": f"Where was location {i}?", "answer": f"Location{i}",
               "context": {"title": [f"hotpottitle{i}"], "sentences": [[f"hotpotunique{i} " * 20]]}}
              for i in range(4)]
    calls = []

    def load_dataset(*args, **kwargs):
        calls.append((args, kwargs))
        return iter(hotpot)

    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(load_dataset=load_dataset))
    args = SimpleNamespace(calibration=calibration, benchmark=benchmark,
                           output_dir=tmp_path / "frozen", dev_per_task=1, confirm_per_task=1)
    data.prepare(args)
    development = qa.read_jsonl(args.output_dir / "dev.jsonl")
    confirmation = qa.read_jsonl(args.output_dir / "confirmation.jsonl")
    assert len(development) == len(confirmation) == 2
    assert {row["dataset"] for row in development} == {"qasper", "hotpotqa"}
    assert {row["dataset"] for row in confirmation} == {"qasper", "hotpotqa"}
    assert not {row["id"] for row in development} & {row["id"] for row in confirmation}
    assert not {row["context_sha256"] for row in development} & {row["context_sha256"] for row in confirmation}
    qasper = [row for row in development + confirmation if row["dataset"] == "qasper"]
    assert len({row["group"] for row in qasper}) == len(qasper)
    manifest = json.loads((args.output_dir / "manifest.json").read_text())
    assert manifest["qasper_archive"]["sha256"] == qa.sha256_bytes(archive)
    assert manifest["files"]["dev"]["sha256"] == qa.file_metadata(args.output_dir / "dev.jsonl")["sha256"]
    assert calls[0][1] == {"revision": data.HOTPOT_REVISION, "split": "train", "streaming": True}
    with pytest.raises(ValueError, match="overwrite"):
        data.prepare(args)


def freeze_selection(tmp_path, development, *, complete=True, selected="anchor32"):
    path = tmp_path / "development.jsonl"
    qa.write_jsonl(path, development)
    report_path = tmp_path / "development-report.json"
    qa._atomic_json(report_path, {
        "complete": complete,
        "binding": {"cases": qa.file_metadata(path), "variants": {"base": [0, 0], "anchor32": [32, 0]}},
        "macro_f1": {"base": 30, "anchor32": 35},
    })
    return {"selected": selected, "development_report": qa.file_metadata(report_path)}


def test_confirmation_accepts_distinct_frozen_cases(tmp_path):
    development = [case(identifier="dev", context="Development article text. " * 20)]
    confirmation = [case(identifier="confirm", context="Confirmation source material. " * 20)]
    confirmation[0]["group"] = "new-article"
    selection = freeze_selection(tmp_path, development)
    iteration.validate_confirmation(confirmation, selection)


@pytest.mark.parametrize("reuse", ["id", "context_sha256", "group"])
def test_confirmation_rejects_reused_development_case_context_or_article(tmp_path, reuse):
    development = [case(identifier="dev", context="Development article text. " * 20)]
    confirmation = [case(identifier="confirm", context="Confirmation source material. " * 20)]
    confirmation[0]["group"] = "new-article"
    confirmation[0][reuse] = development[0][reuse]
    selection = freeze_selection(tmp_path, development)
    with pytest.raises(ValueError, match="overlaps development"):
        iteration.validate_confirmation(confirmation, selection)


@pytest.mark.parametrize("tamper", ["report", "cases"])
def test_confirmation_rejects_modified_frozen_artifacts(tmp_path, tamper):
    development = [case(identifier="dev", context="Development article text. " * 20)]
    selection = freeze_selection(tmp_path, development)
    path = tmp_path / ("development-report.json" if tamper == "report" else "development.jsonl")
    path.write_text(path.read_text() + "\n")
    with pytest.raises(ValueError, match="hash mismatch"):
        iteration.validate_confirmation([], selection)


@pytest.mark.parametrize("complete,selected", [(False, "anchor32"), (True, "base")])
def test_confirmation_rejects_incomplete_development_or_wrong_winner(tmp_path, complete, selected):
    selection = freeze_selection(tmp_path, [], complete=complete, selected=selected)
    with pytest.raises(ValueError, match="complete development report"):
        iteration.validate_confirmation([], selection)
