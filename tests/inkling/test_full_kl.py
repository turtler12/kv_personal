"""CPU proofs for exact output objective, finite optimization and native load guard."""

import copy
from pathlib import Path

import pytest
import torch

from kvt_vllm.inkling_full_kl import extended
from kvt_vllm.inkling_full_kl_worker import full_metrics
from scripts.inkling_full_kl_policy import SETTINGS, qualified, update
from scripts.inkling_full_kl_run import command


def test_exact_full_kl_matches_distribution_and_has_non_topk_mass():
    teacher = torch.tensor([[2.0, 1.0, -1.0, 0.0], [-1.0, 3.0, 2.0, 1.0]])
    student = torch.tensor([[2.0, 1.0, 2.0, 0.0], [0.0, 3.0, 2.0, 1.0]])
    result = full_metrics(teacher, student, [2, 1])
    p, q = teacher.double().softmax(-1), student.double().softmax(-1)
    expected = (p * (p.log() - q.log())).sum(-1).mean()
    assert result["mean_kl"] == pytest.approx(float(expected), abs=2e-7)
    assert result["continuation_nll"] == pytest.approx(float(-student.log_softmax(-1)[[0, 1], [2, 1]].mean()))
    assert full_metrics(teacher, teacher, [2, 1])["mean_kl"] == 0
    assert result["rows"] == 2 and result["full_vocabulary"] == 4


def test_nonfinite_or_misaligned_vectors_rejected():
    with pytest.raises((ValueError, RuntimeError, AssertionError)):
        full_metrics(torch.zeros(2, 3), torch.zeros(2, 4), [0, 0])
    with pytest.raises((ValueError, RuntimeError, AssertionError)):
        full_metrics(torch.zeros(2, 3), torch.full((2, 3), float("nan")), [0, 0])


def test_antithetic_update_uses_real_objective_difference():
    theta = [0.0] * 16
    direction = [1.0, -1.0] * 8
    next_theta = update(theta, 2.0, 1.0, direction, 1)
    assert next_theta[0] < 0 < next_theta[1]
    assert update(theta, 1.0, 1.0, direction, 1) == theta
    assert max(abs(x) for x in next_theta) <= 0.05
    with pytest.raises(ValueError):
        update(theta, float("nan"), 1.0, direction, 1)


def test_budget_and_heldout_qualification_are_frozen():
    assert SETTINGS["updates"] * SETTINGS["batch_documents"] * 2 == SETTINGS["fit_requests"] == 216
    assert sum(SETTINGS[k] for k in ["teacher_requests", "fit_requests", "tune_requests", "excluded_requests"]) == 282
    baseline = dict(mean_kl=0.5, top1_disagreement=0.2, continuation_nll=2.0)
    good = dict(mean_kl=0.48, top1_disagreement=0.2, continuation_nll=1.99)
    assert qualified(baseline, good)
    assert not qualified(baseline, baseline)
    assert not qualified(baseline, good | {"top1_disagreement": 0.21})
    assert not qualified(baseline, good | {"continuation_nll": 2.01})


def test_extension_preserves_source_and_causal_prefix():
    job = dict(
        prefix_length=44,
        boundary=dict(input_ids=list(range(100)), native_suffix_tokens=56),
        selective=dict(donor_input_ids=[1, 2, 3]),
    )
    original = copy.deepcopy(job)
    result = extended(job, list(range(100, 164)))
    assert job == original and result["selective"] == original["selective"]
    assert result["boundary"]["input_ids"] == list(range(164))
    assert result["boundary"]["native_suffix_tokens"] == 120
    # causal row99 predicts first held-out token100, row162 predicts163.
    assert len(result["boundary"]["input_ids"]) - 65 == 99


def test_container_and_candidate_hook_do_not_bypass_loads():
    config = {
        k: "/tmp/" + k
        for k in ["root", "code", "basis", "prior", "linked", "checkpoint", "models", "engine_config", "kernel_cache"]
    }
    config.update(image="pinned-image", small_revision="pinned-revision")
    cmd = command(config, "parity", True)
    assert cmd[cmd.index("--entrypoint") + 1] == "python3"
    assert cmd[cmd.index("--gpus") + 1] == "all"
    assert "kvt_vllm.inkling_full_kl" in cmd
    source = Path("kvt_vllm/inkling_full_kl.py").read_text()
    assert "prompt_logprobs=" not in source and "prompt_logprob_token_ids=" not in source
    assert "pilot.verify_loaded" in source
    assert 'inkling_action="load"' in source
    worker = Path("kvt_vllm/inkling_full_kl_worker.py").read_text()
    assert "compute_logits(hidden)" in worker
    assert "logits_sha256" not in worker  # no per-trial full-logit CPU streaming


def test_native_final_hidden_capture_crosses_chunks_and_scores_in_worker(tmp_path, monkeypatch):
    import contextlib
    import sys
    from types import SimpleNamespace

    from kvt_vllm.inkling_full_kl_worker import FullKLWorker
    from kvt_vllm.inkling_transfer import file_digest

    monkeypatch.setitem(
        sys.modules,
        "vllm.distributed",
        SimpleNamespace(get_tensor_model_parallel_rank=lambda: 0, get_tensor_model_parallel_world_size=lambda: 8),
    )
    monkeypatch.setitem(
        sys.modules, "vllm.utils.gpu_sync_debug", SimpleNamespace(gpu_sync_allowed=contextlib.nullcontext)
    )

    class Inner(torch.nn.Module):
        def forward(self, positions, hidden):
            return hidden

    model = type("Inkling2ForConditionalGeneration", (), {})()
    model.model = Inner()
    model.compute_logits = lambda hidden: hidden.float() @ torch.tensor([[1.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
    worker = FullKLWorker()
    worker.model_runner = SimpleNamespace(get_model=lambda: model)
    spec = dict(uid="fixture", nonce="teacher", input_ids_sha256="ids", length=97, start=32, stop=96)
    path = tmp_path / "teacher.pt"
    for save in (True, False):
        worker.inkling_full_kl_begin(spec)
        for start, stop in [(0, 64), (64, 97)]:
            model.model(torch.arange(start, stop), torch.ones(stop - start, 2, dtype=torch.bfloat16))
        receipt = worker.inkling_full_kl_end(str(path), None if save else file_digest(path), save, [1] * 64)
        assert receipt["positions"] == list(range(32, 96))
        assert receipt["metrics"]["mean_kl"] == 0 and receipt["metrics"]["rows"] == 64
        assert receipt["hidden_dtype"] == "torch.bfloat16"
        assert "logits" not in receipt and worker.kl_spec is None
    worker.inkling_full_kl_begin(spec)
    model.model(torch.arange(32, 95), torch.ones(63, 2))
    with pytest.raises(ValueError, match="missing/replayed"):
        worker.inkling_full_kl_end(str(path), file_digest(path), False, [1] * 64)


@pytest.mark.parametrize("coefficient", [0.0, 0.5])
def test_corrected_cache_preserves_native_head_and_all_other_six_state_groups(tmp_path, monkeypatch, coefficient):
    import json

    from kvt_vllm import inkling_full_kl as run
    from kvt_vllm.inkling_question_residual import QuestionAffine
    from kvt_vllm.inkling_transfer import file_digest

    for name in ("features", "small", "adapter"):
        (tmp_path / name).mkdir()
    (tmp_path / "adapter/index.json").write_text("{}")
    models = {
        v: torch.nn.ModuleDict({s: QuestionAffine(3, 3, 16) for s in ("cached_k", "cached_v")}) for v in run.VISITS
    }
    for pair in models.values():
        for m in pair.values():
            with torch.no_grad():
                m.bias.fill_(2)
    monkeypatch.setattr(run.basis, "load_models", lambda _: models)
    feat = {
        f"{v}.{s}": dict(features=torch.ones(32, 3), question=torch.ones(3), baseline=torch.ones(32, 16))
        for v in run.VISITS
        for s in ("cached_k", "cached_v")
    }
    torch.save(dict(maps=feat), tmp_path / "features/f.pt")
    (tmp_path / "features/index.json").write_text(
        json.dumps(dict(records={"x": dict(file="f.pt", sha256=file_digest(tmp_path / "features/f.pt"))}))
    )
    entry = dict(artifact="base", translation={}, rank_receipts=[dict(rank=i, identity={}) for i in range(8)])
    (tmp_path / "mapping.json").write_text(json.dumps(dict(items={"x": entry})))
    states = [
        dict(
            groups={
                s: torch.full((44, 1, 2), float(i), dtype=torch.bfloat16)
                for s in ("cached_k", "cached_v", "conv_k", "conv_v", "conv_hidden", "conv_gate")
            }
        )
        for i in range(48)
    ]
    monkeypatch.setattr(run, "load_rank", lambda *args: copy.deepcopy(dict(states=states)))
    saved = []

    def save(*args):
        saved.append(args[2])
        return dict(rank=len(saved) - 1)

    monkeypatch.setattr(run, "save_rank", save)
    job = dict(
        uid="x", selective=dict(donor_input_ids=[1, 2]), prefix_length=44, boundary=dict(input_ids=list(range(70)))
    )
    run.corrected(tmp_path, {}, job, [coefficient] * 16)
    assert len(saved) == 8
    for rank in saved:
        for visit, before in enumerate(states):
            for state, original in before["groups"].items():
                value = rank["states"][visit]["groups"][state]
                expected = original.clone()
                if visit in run.VISITS and state in ("cached_k", "cached_v"):
                    expected[12:] += coefficient * 2
                assert torch.equal(value, expected)


def test_fixed_black_box_steps_reduce_true_multitoken_full_kl():
    torch.manual_seed(73)
    base = torch.randn(64, 7)
    basis = torch.randn(16, 64, 7) * 0.3
    target = base + basis.sum(0) * 0.2
    theta = [0.0] * 16

    def loss(x):
        student = base + torch.einsum("i,ijk->jk", torch.tensor(x), basis)
        return full_metrics(target, student, [1] * 64)["mean_kl"]

    initial = loss(theta)
    generator = torch.Generator().manual_seed(7316)
    for step in range(1, 19):
        direction = torch.randint(0, 2, (16,), generator=generator).mul(2).sub(1).tolist()
        plus = [t + 0.1 * d for t, d in zip(theta, direction, strict=True)]
        minus = [t - 0.1 * d for t, d in zip(theta, direction, strict=True)]
        theta = update(theta, loss(plus), loss(minus), direction, step)
    assert loss(theta) < initial


def test_interrupted_request_cannot_be_automatically_retried(tmp_path):
    import json

    from kvt_vllm.inkling_full_kl import Experiment
    from kvt_vllm.inkling_transfer import digest

    (tmp_path / "requests").mkdir()
    path = tmp_path / "requests" / (digest(["x", "fit1-plus"]) + ".json")
    path.write_text(json.dumps(dict(status="attempting")))
    experiment = object.__new__(Experiment)
    experiment.root = tmp_path
    with pytest.raises(ValueError, match="attempt already"):
        experiment.request("x", "fit1-plus", theta=[0.1] * 16)


def test_offline_audit_rejects_partial_objective_population(tmp_path):
    import json

    from scripts.inkling_full_kl_audit import audit
    from scripts.inkling_full_kl_policy import SETTINGS_SHA

    (tmp_path / "requests").mkdir()
    (tmp_path / "registration.json").write_text(json.dumps(dict(settings_sha256=SETTINGS_SHA)))
    (tmp_path / "excluded-verdict.json").write_text("{}")
    with pytest.raises(ValueError, match="285"):
        audit(tmp_path)


def test_public_score_join_requires_verified_same_evidence_and_budgets(tmp_path, monkeypatch):
    import hashlib
    import json

    from scripts import inkling_full_kl_score as scorer

    refs, qa = tmp_path / "refs", tmp_path / "qa"
    refs.mkdir()
    (qa / "replay-responses/mapped_replay").mkdir(parents=True)
    items, source, completion = [], [], {}
    for i in range(4):
        uid, ids = str(i), list(range(60))
        job = dict(uid=uid)
        items.append(job)
        answer = dict(score=1.0, score_status="scored", actual_input_ids=ids, generation={"max_tokens": 2048})
        source.append(
            dict(
                uid=uid,
                question="q",
                gold="a",
                answers={
                    "small": copy.deepcopy(answer),
                    "big": copy.deepcopy(answer),
                    "mapped": copy.deepcopy(answer),
                    "evidence_only": {**answer, "actual_input_ids": ids[:12] + ids[44:]},
                },
            )
        )
        record = dict(
            actual_input_ids=ids,
            generation=answer["generation"],
            mapping_receipt=dict(translation=dict(mapper_sha256="mapper")),
        )
        path = qa / "replay-responses/mapped_replay" / (scorer.plan_digest(uid) + ".json")
        path.write_text(json.dumps(record))
        completion[uid] = scorer.sha(path)
    (qa / "plan.json").write_text(json.dumps(dict(items=items, plan_sha256="plan")))
    (qa / "completion.json").write_text(
        json.dumps(
            dict(
                complete=True,
                n=4,
                plan_sha256="plan",
                records=completion,
                mapper_sha256="mapper",
                locked_sha256="locked",
            )
        )
    )
    paired = refs / "all-long-paired.jsonl"
    paired.write_text("".join(json.dumps(r) + "\n" for r in source))
    (refs / "status.json").write_text('{"stage":"complete"}')
    verified = refs / "verified.json"
    verified.write_text(json.dumps(dict(readback_verified=True, files={"all-long-paired.jsonl": scorer.sha(paired)})))
    monkeypatch.setattr(scorer, "REFERENCE_RECEIPT", hashlib.sha256(verified.read_bytes()).hexdigest())
    monkeypatch.setattr(
        scorer,
        "export_records",
        lambda *a, **k: [dict(uid=str(i), question="q", gold="a", score_status="scored", score=0.5) for i in range(4)],
    )
    report = scorer.score(qa, refs, {})
    assert report["means"]["full_kl"] == 0.5 and report["means"]["big"] == 1
    assert not report["promotion_authorized"] and report["n"] == 4
    (refs / "status.json").write_text('{"stage":"running"}')
    with pytest.raises(ValueError, match="receipt differs"):
        scorer.score(qa, refs, {})


@pytest.mark.parametrize("stage", ["model_complete", "negative_stop", "not_triggered", "failed"])
def test_terminal_rank16_without_basis_releases_downstream(tmp_path, monkeypatch, stage):
    from scripts import inkling_full_kl_run as host

    upstream = tmp_path / "rank16"
    upstream.mkdir()
    host.save(upstream / "status.json", {"stage": stage})
    config = {"root": str(tmp_path / "full-kl"), "basis": str(upstream / "results"), "source_sha256": {}}
    published = []
    monkeypatch.setattr(host, "freeze", lambda _: None)
    monkeypatch.setattr(host, "publish", lambda c: published.append(c))
    monkeypatch.setattr(host.time, "sleep", lambda _: pytest.fail("terminal basis must not wait"))
    monkeypatch.setattr(host, "phase", lambda *_: pytest.fail("missing basis must not launch"))
    host.run(config)
    result = host.read(Path(config["root"]) / "status.json")
    assert result["stage"] == "negative_stop" and result["public_requests"] == 0
    assert result["upstream_status_sha256"] == host.sha(upstream / "status.json")
    assert published == [config]
