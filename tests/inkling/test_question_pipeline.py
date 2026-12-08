import copy
import json

import pytest
import torch

from kvt_vllm import inkling_question_pipeline as pipeline
from kvt_vllm.inkling_question_capture import unshear_bias
from kvt_vllm.inkling_question_residual import QuestionAffine, attention_readout_loss
from kvt_vllm.inkling_transfer import digest, file_digest
from scripts import inkling_question_residual_run as runner


def test_exact_sheared_bias_across_tile_boundary_and_causal_mask():
    n, past, extent = 180, 1024, 64
    relative = torch.arange((n + 128) * (extent + 256), dtype=torch.float32).reshape(n + 128, 1, extent + 256)
    rows = torch.tensor([0, 127, 128, 179])
    actual = unshear_bias(relative, rows, past, n, past + n)
    for i, row in enumerate(rows.tolist()):
        for key in range(past + n):
            distance = past + row - key
            if distance < 0:
                assert torch.isneginf(actual[i, key])
            elif distance >= extent:
                assert actual[i, key] == 0
            else:
                tile_end = min((row // 128 + 1) * 128, n)
                base = ((past + tile_end + 127) // 128) * 128 - (extent + 256)
                assert actual[i, key] == relative[row, 0, key - base]


def test_cached_evidence_loss_and_gradient_equal_full_attention():
    torch.manual_seed(3)
    q = torch.randn(1, 7, 8, 4)
    key = torch.randn(1, 32, 8, 4, requires_grad=True)
    value = torch.randn(1, 32, 8, 4, requires_grad=True)
    ek, ev = torch.randn(1, 19, 8, 4), torch.randn(1, 19, 8, 4)
    bias = torch.randn(1, 8, 7, 51)
    bias[:, :, :, -3:] = float("-inf")
    sinks = torch.randn(1, 7, 8)
    target = torch.randn_like(q)
    loss, full = attention_readout_loss(q, key, value, ek, ev, bias, sinks, target)
    grad = torch.autograd.grad(loss, (key, value), retain_graph=True)
    fixed = pipeline.fixed_evidence(q, ek, ev, bias[:, :, :, 32:], sinks)
    compact = pipeline.combined_readout(q, key, value, bias[:, :, :, :32], fixed)
    other = (compact - target).square().mean() / target.square().mean().clamp_min(1e-5)
    got = torch.autograd.grad(other, (key, value))
    torch.testing.assert_close(compact, full, rtol=2e-5, atol=2e-6)
    for a, b in zip(got, grad, strict=True):
        torch.testing.assert_close(a, b, rtol=3e-5, atol=2e-6)


def test_fit_never_uses_excluded_normalization_and_allows_zero_checkpoint():
    torch.set_num_threads(1)
    rows = []
    for uid, scale in [("fit", 1.0), ("tune", 10.0), ("excluded", 1000.0)]:
        f = {
            s: dict(features=torch.full((32, 3), scale), question=torch.full((3,), scale), baseline=torch.zeros(32, 16))
            for s in ("cached_k", "cached_v")
        }
        rows.append(
            dict(
                uid=uid,
                features=f,
                q=torch.zeros(1, 2, 8, 2),
                bias=torch.zeros(1, 8, 2, 32),
                fixed=dict(logmass=torch.zeros(1, 8, 2), readout=torch.zeros(1, 2, 8, 2)),
                target=torch.zeros(1, 2, 8, 2),
            )
        )
    models, report = pipeline.fit_visit(
        rows,
        dict(fit=["fit"], tune=["tune"], excluded=["excluded"]),
        dict(seed=73, learning_rate=0.001, weight_decay=0.005, max_epochs=2, max_grad_norm=1.0),
    )
    assert report["selected_epoch"] == 0
    for m in models.values():
        assert torch.equal(m.feature_mean, torch.ones(3))
        assert torch.equal(m.question_mean, torch.ones(3))
        assert torch.count_nonzero(m.output) == 0


def fixture_gate(tmp_path):
    rows = []
    for i in range(32):
        answer = dict(
            score=1.0, score_status="scored", source_plan_sha256=runner.LINKED, generation={"max_tokens": 2048}
        )
        rows.append(dict(uid=str(i), answers={a: copy.deepcopy(answer) for a in ["big", "mapped", "evidence_only"]}))
    rows[0]["answers"]["mapped"]["score"] = 0
    (tmp_path / "all-long-paired.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    (tmp_path / "status.json").write_text(json.dumps(dict(stage="complete")))
    (tmp_path / "verified.json").write_text(
        json.dumps(
            dict(
                readback_verified=True, files={"all-long-paired.jsonl": file_digest(tmp_path / "all-long-paired.jsonl")}
            )
        )
    )
    return rows


def test_trigger_requires_complete_verified32_and_specific_retention_failure(tmp_path):
    assert runner.trigger(tmp_path, []) is None
    rows = fixture_gate(tmp_path)
    verdict = runner.trigger(tmp_path, list(map(str, range(32))))
    assert verdict["passed"] and verdict["matched_information_preserving_failure_uids"] == ["0"]
    rows[0]["answers"]["evidence_only"]["score"] = 0
    (tmp_path / "all-long-paired.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    with pytest.raises(ValueError, match="SHA"):
        runner.trigger(tmp_path, list(map(str, range(32))))
    (tmp_path / "verified.json").write_text(
        json.dumps(
            dict(
                readback_verified=True, files={"all-long-paired.jsonl": file_digest(tmp_path / "all-long-paired.jsonl")}
            )
        )
    )
    assert not runner.trigger(tmp_path, list(map(str, range(32))))["passed"]


def test_partial_unscored_or_wrong_plan_cannot_trigger(tmp_path):
    rows = fixture_gate(tmp_path)
    for key, value in [("score_status", "not_scored"), ("source_plan_sha256", "wrong")]:
        original = rows[1]["answers"]["mapped"][key]
        rows[1]["answers"]["mapped"][key] = value
        (tmp_path / "all-long-paired.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
        (tmp_path / "verified.json").write_text(
            json.dumps(
                dict(
                    readback_verified=True,
                    files={"all-long-paired.jsonl": file_digest(tmp_path / "all-long-paired.jsonl")},
                )
            )
        )
        with pytest.raises(ValueError):
            runner.trigger(tmp_path, list(map(str, range(32))))
        rows[1]["answers"]["mapped"][key] = original


def test_terminal_gate_uses_document_balancing_and_actual_greedy_disagreement():
    rows = [
        dict(
            status="ok",
            uid=str(i),
            arm=arm,
            boundary=b,
            kl=0.2 if arm == "baseline" else 0.1,
            teacher_top1_disagreement=False,
        )
        for i in range(6)
        for arm in ("baseline", "candidate")
        for b in (0, 1)
    ]
    result = pipeline.terminal_summary(rows)
    assert result["strict_kl_improvement"] and result["no_top1_regression"]
    rows[2]["teacher_top1_disagreement"] = True
    assert not pipeline.terminal_summary(rows)["no_top1_regression"]
    with pytest.raises(ValueError):
        pipeline.terminal_summary(rows[:-1])


def test_physical_tensor_hash_checked_before_load(tmp_path):
    path = tmp_path / "x.pt"
    torch.save({"a": torch.ones(3)}, path)
    expected = file_digest(path)
    assert pipeline.checked_tensor(path, expected)["a"].sum() == 3
    torch.save({"a": torch.zeros(3)}, path)
    with pytest.raises(ValueError, match="digest"):
        pipeline.checked_tensor(path, expected)


def test_affine_apply_preserves_head_local_and_all_convolution_states(tmp_path, monkeypatch):
    root = tmp_path
    (root / "features").mkdir()
    (root / "small").mkdir()
    adapter = root / "adapter"
    adapter.mkdir()
    (adapter / "index.json").write_text("{}")
    models = {
        v: torch.nn.ModuleDict({s: QuestionAffine(3, 3, 16, rank=16) for s in ("cached_k", "cached_v")})
        for v in pipeline.VISITS
    }
    for pair in models.values():
        for m in pair.values():
            with torch.no_grad():
                m.bias.fill_(2)
    monkeypatch.setattr(pipeline, "load_models", lambda _: models)
    feat = {
        f"{v}.{s}": dict(features=torch.ones(32, 3), question=torch.ones(3), baseline=torch.ones(32, 16))
        for v in pipeline.VISITS
        for s in ("cached_k", "cached_v")
    }
    path = root / "features/f.pt"
    torch.save(dict(maps=feat), path)
    (root / "features/index.json").write_text(
        json.dumps(dict(plan_sha256="test", records={"x": dict(file="f.pt", sha256=file_digest(path))}))
    )
    entry = dict(artifact="base", translation={}, rank_receipts=[dict(rank=i) for i in range(8)])
    (root / "mapping.json").write_text(
        json.dumps(
            dict(plan_sha256="test", mapper_digest=digest([pipeline.POLICY, pipeline.BASE_INDEX]), items={"x": entry})
        )
    )
    (root / "small/engine.json").write_text(json.dumps(dict(identity={})))
    states = [
        dict(
            groups={
                s: torch.full((44, 1, 2), float(i))
                for s in ("cached_k", "cached_v", "conv_k", "conv_v", "conv_hidden", "conv_gate")
            }
        )
        for i in range(48)
    ]
    snap = dict(states=states)
    monkeypatch.setattr(pipeline, "load_rank", lambda *a: copy.deepcopy(snap))
    saved = []

    def save(*args):
        saved.append(args[2])
        return dict(rank=len(saved) - 1)

    monkeypatch.setattr(pipeline, "save_rank", save)
    job = dict(
        uid="x", selective={"donor_input_ids": [1, 2]}, prefix_length=44, boundary={"input_ids": list(range(50))}
    )
    pipeline.apply(root, dict(plan_sha256="test", items=[job]), adapter)
    assert len(saved) == 8
    for rank in saved:
        for i, (before, after) in enumerate(zip(states, rank["states"], strict=True)):
            for s, t in before["groups"].items():
                got = after["groups"][s]
                if i in pipeline.VISITS and s in ("cached_k", "cached_v"):
                    assert torch.equal(got[:12], t[:12])
                    assert torch.all(got[12:] == 3)
                else:
                    assert torch.equal(got, t)
    assert snap["states"][5]["groups"]["cached_k"][20, 0, 0] == 5


def test_priorities_block_active_and_allow_unused_waiter_only_explicitly(tmp_path):
    path = tmp_path / "status.json"
    cfg = {"priority_gates": [dict(path=str(path), allowed_stages=["complete", "waiting_eligibility"])]}
    assert not runner.priorities_ready(cfg)
    path.write_text('{"stage":"running"}')
    assert not runner.priorities_ready(cfg)
    path.write_text('{"stage":"complete"}')
    assert runner.priorities_ready(cfg)


def test_native_readout_hook_keeps_final64_across_chunks_and_no_decode(tmp_path, monkeypatch):
    import contextlib
    import sys
    from types import SimpleNamespace

    from kvt_vllm import inkling_question_capture as capture

    monkeypatch.setitem(
        sys.modules,
        "vllm.distributed",
        SimpleNamespace(get_tensor_model_parallel_rank=lambda: 0, get_tensor_model_parallel_world_size=lambda: 8),
    )
    monkeypatch.setitem(
        sys.modules, "vllm.utils.gpu_sync_debug", SimpleNamespace(gpu_sync_allowed=contextlib.nullcontext)
    )
    monkeypatch.setattr(capture, "verify_source", lambda *args: None)
    monkeypatch.setattr(
        capture.importlib.metadata, "distribution", lambda name: SimpleNamespace(locate_file=lambda _: tmp_path)
    )

    def attention():
        att = SimpleNamespace(is_local=False, num_kv_heads=1)
        key = torch.randn(9, 16, 1, 2)
        value = torch.randn_like(key)
        att._split_kv_cache = lambda cache: (key, value)

        def kernel(md, cache, q, rel, out, lse, *args):
            out.fill_(3)
            lse.zero_()

        att._fa4_attention = kernel

        def pre(pos, q, r, gate, sinks, k, v, kd, vd, tau, output, pass_idx):
            md = SimpleNamespace(
                seq_lens=torch.tensor([int(pos[-1]) + 1]),
                num_actual_tokens=len(pos),
                block_table=torch.arange(1, 9)[None],
            )
            out = torch.empty(len(pos), 1, 2)
            lse = torch.empty(1, len(pos))
            att._fa4_attention(md, torch.empty(0), q, torch.zeros(len(pos) + 128, 1, 512), out, lse, 1, False, 0)

        att._attention = pre
        return att

    model = type("Inkling2ForConditionalGeneration", (), {})()
    model.model = SimpleNamespace(layers=[SimpleNamespace(attn=attention()) for _ in range(48)])
    worker = capture.ResidualReadouts()
    worker.model_runner = SimpleNamespace(get_model=lambda: model)
    worker.inkling_residual_begin("doc", "hash", 96, True)
    for start, stop in [(0, 64), (64, 96)]:
        for visit in capture.VISITS:
            n = stop - start
            model.model.layers[visit].attn._attention(
                torch.arange(start, stop),
                torch.zeros(n, 1, 2),
                None,
                None,
                torch.zeros(n, 1),
                None,
                None,
                None,
                None,
                None,
                None,
            )
    receipt = worker.inkling_residual_end(str(tmp_path))
    assert receipt["sha256"] == file_digest(tmp_path / receipt["file"])
    result = torch.load(tmp_path / receipt["file"], weights_only=True)
    for row in result["visits"].values():
        assert torch.equal(row["positions"], torch.arange(32, 96))
        assert torch.all(row["target"] == 1.5)
        assert row["bias"].shape == (64, 96)
        assert torch.isneginf(row["bias"][:32, 64:]).all()
        assert row["key"].shape == (96, 2)
    assert worker.residual_spec is None
