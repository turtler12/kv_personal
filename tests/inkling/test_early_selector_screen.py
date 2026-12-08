import copy

import pytest
from test_selective_donor import Tokenizer, original

from kvt_vllm.inkling_compact_memory import salience_spans
from kvt_vllm.inkling_evidence_replay import select_spans
from kvt_vllm.inkling_transfer import digest
from scripts import inkling_early_selector_screen as s


def fixture():
    job = original(2048)
    h, end = 12, job["prefix_length"]
    selection = select_spans(job["boundary"]["input_ids"], h, end, Tokenizer(), budget=8192)
    selection["budget_tokens"] = 1024
    masses = [
        [0.05, 0.1, 0.1, 0.15, 0.2, 0.1, 0.1, 0.2],
        [0.1, 0.1, 0.1, 0.1, 0.1, 0.2, 0.2, 0.1],
        [0.2, 0.2, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1],
        [0.1] * 7 + [0.3],
    ]
    return (
        job,
        selection,
        dict(
            head=h,
            end=end,
            chunk=256,
            mass=masses,
            visits=s.EARLY_VISITS,
            q_positions=list(range(end, len(job["boundary"]["input_ids"]))),
            original_ids_sha256=digest(job["boundary"]["input_ids"]),
            actual_steps=[
                dict(tokens=1024, visits=24),
                dict(tokens=len(job["boundary"]["input_ids"]) - 1024, visits=24),
            ],
        ),
    )


def test_generalized_four_probe_selection_matches_existing_policy():
    job, selection, probe = fixture()
    h, end = probe["head"], probe["end"]
    assert s.choose(selection, probe["mass"], h, end) == salience_spans(selection, probe, h, end)
    one = s.choose(selection, [probe["mass"][0]], h, end)
    assert one == salience_spans(selection, dict(probe, mass=[probe["mass"][0]] * 4), h, end)
    for n in range(1, 5):
        spans = s.choose(selection, probe["mass"][:n], h, end)
        assert sum(b - a for a, b in spans) <= 1024 and all(h <= a < b <= end for a, b in spans)


def test_actual_source_probe_provenance_and_full_input_coverage_required():
    job, _, probe = fixture()
    s.validate_probe(job, probe, s.EARLY_VISITS, early=True)
    for key, value in [
        ("original_ids_sha256", "foreign"),
        ("visits", [5, 11, 17, 24]),
        ("q_positions", []),
        ("actual_steps", [dict(tokens=12, visits=24)]),
    ]:
        changed = copy.deepcopy(probe)
        changed[key] = value
        with pytest.raises(ValueError):
            s.validate_probe(job, changed, s.EARLY_VISITS, early=True)
    changed = copy.deepcopy(probe)
    changed["mass"][0][0] = -1
    with pytest.raises(ValueError, match="probability"):
        s.validate_probe(job, changed, s.EARLY_VISITS, early=True)


def test_mass_and_overlap_are_on_exact_original_half_open_spans():
    probe = dict(head=0, end=20, chunk=10, mass=[[0.2, 0.8], [0.4, 0.6]])
    assert s.mass_in([[5, 15]], probe) == pytest.approx(0.5)
    assert s.mass_in([[0, 10]], probe) == pytest.approx(0.3)
    overlap = s.overlap([[0, 10], [15, 20]], [[5, 15]])
    assert overlap == dict(intersection_tokens=5, jaccard=0.25, reference_recall=0.5, selected_precision=1 / 3)
