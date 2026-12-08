import copy
import sys
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch
from test_early_selector_screen import fixture
from test_selective_donor import Tokenizer

from kvt_vllm import inkling_skim_donor as s
from kvt_vllm.inkling_transfer import digest


def steps(length, visits, world=1):
    return [
        dict(
            rank=r,
            native_loop_sha256=s.LOOP_SHA,
            steps=[
                dict(
                    tokens=min(1024, length - a),
                    positions=[a, min(a + 1024, length)],
                    visits=visits,
                    logical_visits=list(range(visits)),
                )
                for a in range(0, length, 1024)
            ],
        )
        for r in range(world)
    ]


@pytest.mark.parametrize("fault", ["rank", "length", "depth", "replay", "skip", "logical", "loop"])
def test_actual_visit_proof_rejects_incomplete_or_foreign_execution(fault):
    proof = steps(2080, 12, 4)
    assert s.verify_steps(proof, 2080, 12, 4) == proof
    if fault == "rank":
        proof.pop()
    elif fault == "length":
        proof[0]["steps"].pop()
    elif fault == "depth":
        proof[0]["steps"][0]["visits"] = 48
    elif fault == "replay":
        proof[0]["steps"].insert(1, copy.deepcopy(proof[0]["steps"][0]))
    elif fault == "skip":
        proof[0]["steps"][1]["positions"][0] += 1
    elif fault == "logical":
        proof[0]["steps"][0]["logical_visits"][-1] = 12
    else:
        proof[0]["native_loop_sha256"] = "wrong"
    with pytest.raises(ValueError):
        s.verify_steps(proof, 2080, 12, 4)


def test_two_rank_mass_merge_checks_actual_original_geometry():
    job, _, probe = fixture()
    probe = {k: v for k, v in probe.items() if k != "actual_steps"}
    probe.update(
        visits=[5, 11],
        mass=probe["mass"][:2],
        verify_feature_samples=True,
        sampled_kv_sha256={"5": {"k": "a", "v": "b"}, "11": {"k": "c", "v": "d"}},
    )
    replies = [dict(probe, rank=i) for i in range(4)]
    merged = s.merge_probes(replies, job)
    assert merged["mass"] == probe["mass"] and len(merged["rank_proofs"]) == 4
    for field, value in [("original_ids_sha256", "bad"), ("visits", [5, 17]), ("sampled_kv_sha256", {})]:
        bad = copy.deepcopy(replies)
        bad[1][field] = value
        with pytest.raises(ValueError):
            s.merge_probes(bad, job)


def test_runtime_selection_is_exact_and_charges_both_real_forwards():
    original, _, probe = fixture()
    job = s.selected(original, Tokenizer(), probe["mass"][:2])
    job["skim"] = {"policy": s.POLICY}
    assert s.check_runtime_selection(job, original, Tokenizer(), dict(mass=probe["mass"][:2]))[
        "all_donor_receiver_control_ids_and_spans_exact"
    ]
    ids = original["boundary"]["input_ids"]
    donor = job["selective"]["donor_input_ids"]
    skim = dict(
        input_ids=ids,
        input_ids_sha256=digest(ids),
        input_tokens=len(ids),
        actual_visits=12,
        rank_visit_proofs=steps(len(ids), 12),
    )
    rec = dict(
        skim=skim,
        input_ids=donor,
        input_ids_sha256=digest(donor),
        input_tokens=len(donor),
        rank_receipts=[{"rank": 0}],
        full_depth_rank_visit_proofs=steps(len(donor), 48),
        actual_qkv_rank_proofs=[],
    )
    receipt = s.source_cost_receipt(job, rec, s.POLICY)
    assert receipt["source_total_forward_tokens"] == len(ids) + len(donor) > 2048
    assert receipt["source_visit_tokens"] == 12 * len(ids) + 48 * len(donor)
    assert receipt["target_native_total_prefill_tokens"] == 12 + len(job["replay"]["compressed_input_ids"]) - 12
    assert receipt["source_full_original_context_forwarded"]
    changed = copy.deepcopy(job)
    changed["boundary"]["input_ids"][-1] += 1
    with pytest.raises(ValueError):
        s.check_runtime_selection(changed, original, Tokenizer(), dict(mass=probe["mass"][:2]))
    rec["skim"]["input_tokens"] -= 1
    with pytest.raises(ValueError):
        s.source_cost_receipt(job, rec, s.POLICY)


def test_native_hook_really_stops_at_twelve_and_restores_all_fortyeight(monkeypatch):
    calls = []

    class Inkling2LoopModel:
        aux_hidden_state_layers = []

        def _run_layer(self, i, p, x):
            calls.append(i)
            return x + 1

        def forward(self, positions, inputs_embeds):
            for i in range(48):
                inputs_embeds = self._run_layer(i, 0, inputs_embeds)
            return inputs_embeds

    inner = Inkling2LoopModel()
    model = SimpleNamespace(model=inner, text_config=SimpleNamespace(layer_visit_ids=lambda i: [i]))
    worker = s.SkimWorker.__new__(s.SkimWorker)
    worker.model_runner = SimpleNamespace(get_model=lambda: model)
    monkeypatch.setattr(s, "file_digest", lambda path: s.LOOP_SHA)
    monkeypatch.setitem(sys.modules, "vllm.utils.gpu_sync_debug", SimpleNamespace(gpu_sync_allowed=nullcontext))
    worker.inkling_skim_mode(True)
    x = torch.zeros(4, 3)
    assert torch.equal(inner.forward(torch.arange(4), x), x)
    assert calls == list(range(12))
    assert worker.skim_steps[0]["logical_visits"] == list(range(12))
    calls.clear()
    worker.inkling_skim_mode(False)
    assert torch.equal(inner.forward(torch.arange(4), x), x + 48)
    assert calls == list(range(48))
    with pytest.raises(ValueError, match="noncontiguous"):
        inner.forward(torch.tensor([0, 2, 3, 4]), x)


def test_fresh_source_directory_exists_before_native_engine_initialization(tmp_path, monkeypatch):
    expected = tmp_path / "mini"
    called = []

    class LLM:
        def __init__(self, **settings):
            assert expected.is_dir()
            called.append(settings)

        def collective_rpc(self, method, args):
            return [dict(rank=0, identity=dict(model_revision="revision"))]

    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(LLM=LLM))
    monkeypatch.setattr(s.importlib.metadata, "version", lambda name: s.VERSION)
    monkeypatch.setattr(s.pilot, "engine_kwargs", lambda a, path, plan: {"directory": str(path)})
    plan = dict(quality=dict(config=dict(arms=dict(small=dict(revision="revision")))))
    a = SimpleNamespace(tp=1, revision="revision")
    s.open_source(a, tmp_path, plan, [])
    assert called and (expected / "engine.json").exists()
