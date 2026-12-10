from types import SimpleNamespace

import pytest
import torch

from kvt_vllm.inkling_hidden5_service import HiddenCapture
from kvt_vllm.inkling_layer_stitch import MODEL_SHA
from kvt_vllm.inkling_worker import SOURCE_HASHES
from scripts.inkling_hidden5_fit import load_hidden, predict_reduced, reduced_factors


def test_feature_controls_keep_identical_lexical_and_native_kv_inputs():
    from scripts.inkling_hidden5_fit import assemble_features

    kv = torch.tensor([[1, 2], [3, 4]])
    hidden = torch.tensor([[5, 6, 7], [8, 9, 10]])
    embedding = torch.tensor([[11, 12], [13, 14]])
    assert torch.equal(assemble_features("qkv", kv, hidden, embedding), hidden)
    assert assemble_features("kv-embedding", kv, hidden, embedding).tolist() == [[1, 2, 11, 12], [3, 4, 13, 14]]
    assert assemble_features("qkv-embedding", kv, hidden, embedding).tolist() == [[5, 6, 7, 11, 12], [8, 9, 10, 13, 14]]
    both = assemble_features("kv-qkv-embedding", kv, hidden, embedding)
    assert torch.equal(both[:, :2], kv) and torch.equal(both[:, 2:5], hidden) and torch.equal(both[:, 5:], embedding)


def test_full_rank_factors_recover_ridge_solution():
    torch.manual_seed(1)
    x, y = torch.randn(53, 9, dtype=torch.float64), torch.randn(53, 7, dtype=torch.float64)
    gram = x.T @ x + 0.25 * torch.eye(9)
    chol, cross = torch.linalg.cholesky(gram), x.T @ y
    a, b = reduced_factors(chol, cross, 7)
    expected = torch.cholesky_solve(cross, chol)
    assert torch.allclose(a.double() @ b.double(), expected, atol=1e-7, rtol=1e-5)
    a, b = reduced_factors(chol, cross, 2)
    assert a.shape == (9, 2) and b.shape == (2, 7)
    assert torch.linalg.matrix_rank(a @ b, atol=1e-5).item() == 2


def test_reduced_prediction_matches_deployed_bf16_rounding():
    torch.manual_seed(2)
    x = torch.randn(4, 9).bfloat16()
    obj = dict(loc=torch.randn(9), inv=torch.rand(9), A=torch.randn(9, 3), B=torch.randn(3, 7), mean_y=torch.randn(7))
    expected = (((x.float() - obj["loc"]) * obj["inv"]).bfloat16() @ obj["A"].bfloat16()) @ obj["B"].bfloat16() + obj[
        "mean_y"
    ].bfloat16()
    assert torch.equal(predict_reduced(x, obj), expected)


def hidden_fixture(tmp_path):
    capture = HiddenCapture("uid", 6, "prompt", 4, 0, 8)
    values = tuple(torch.full((6, 4), float(i)).bfloat16() for i in range(3))
    capture.append(torch.arange(6), values, actual_tokens=6, sequence_length=6)
    ref = capture.finish(
        tmp_path / "local-hidden5" / "unit",
        dict(model_sha256=MODEL_SHA, attention_sha256=SOURCE_HASHES["models/inkling2/nvidia/attention.py"]),
    )
    ref["path"] = "/result/local-hidden5/unit/rank0.pt"
    return (
        SimpleNamespace(artifact_root=tmp_path),
        dict(local_hidden=ref, input_ids_sha256="prompt"),
        dict(token_ids=list(range(6)), prefix_length=4, prompt_sha256="prompt"),
    )


def test_hidden_loader_excludes_teacher_question_rows(tmp_path):
    args, doc, kv = hidden_fixture(tmp_path)
    hidden = load_hidden(args, doc, kv)
    assert hidden.shape == (4, 3, 4)
    assert (hidden[:, 2] == 2).all()


@pytest.mark.parametrize("bad", ["hash", "prompt", "outside-root"])
def test_hidden_loader_rejects_wrong_artifacts(tmp_path, bad):
    args, doc, kv = hidden_fixture(tmp_path)
    if bad == "hash":
        doc["local_hidden"]["sha256"] = "wrong"
    elif bad == "prompt":
        kv["prompt_sha256"] = "wrong"
    else:
        doc["local_hidden"]["path"] = "/result/other/rank0.pt"
    with pytest.raises(AssertionError):
        load_hidden(args, doc, kv)


def test_hidden_overlay_keeps_native_opening_and_other_state_groups(tmp_path):
    from kvt_vllm.inkling_hidden5_map import apply_hidden_globals

    args, doc, kv = hidden_fixture(tmp_path)
    tensors = {
        f"target/{rank}/{visit}/{state}": torch.full((6, 128), -7.0, dtype=torch.bfloat16)
        for rank in range(8)
        for visit in range(5, 48, 6)
        for state in ("cached_k", "cached_v", "conv_k")
    }
    arena = SimpleNamespace(
        config=dict(length=6, prefix_sha256="prompt", source_visit_limit=6, target=dict(identity=dict(world=8))),
        tensor=tensors.__getitem__,
        buffers={f"target/{rank}": torch.empty(1) for rank in range(8)},
    )
    weights = SimpleNamespace(
        w=torch.empty(1),
        hidden_width=12,
        hidden_kind="reduced_rank",
        hidden_sha256="pinned",
        hidden_weights=dict(
            loc=torch.zeros(12),
            inv=torch.ones(12),
            A=torch.ones(12, 1),
            B=torch.ones(1, 14336),
            mean_y=torch.zeros(14336),
        ),
    )
    result = apply_hidden_globals(arena, weights, dict(local_hidden=doc["local_hidden"]), args.artifact_root, 2)
    assert result["all_original_prefix_positions"] and result["source_visit_limit"] == 6
    for key, tensor in tensors.items():
        _, _, visit, state = key.split("/")
        assert (tensor[:2] == -7).all()
        assert (tensor[2:] == (12 if int(visit) > 5 and state != "conv_k" else -7)).all()


def test_runtime_loads_rank_checkpoint_with_json_recipe_normalization(tmp_path, monkeypatch):
    import json

    from kvt_vllm.inkling_hidden5_map import AuxWeights, BaseWeights
    from kvt_vllm.inkling_transfer import file_digest
    from scripts.inkling_hidden5_fit import FORMAT
    from scripts.inkling_hybrid_anchor_fit import ORDER

    def base_init(self, directory, device, **kwargs):
        self.anchor, self.sha256 = 5, "base-pin"

    monkeypatch.setattr(BaseWeights, "__init__", base_init)
    recipe = dict(
        format=FORMAT,
        feature_source="qkv",
        source_visit_limit=6,
        small_aux_anchor=5,
        input_width=12,
        output_order=ORDER,
    )
    obj = dict(
        format=FORMAT,
        rank=1,
        recipe=recipe,
        A=torch.ones(12, 1),
        B=torch.ones(1, 14336),
        loc=torch.zeros(12),
        inv=torch.ones(12),
        mean_y=torch.zeros(14336),
    )
    path = tmp_path / "rank.pt"
    torch.save(obj, path)
    (tmp_path / "index.json").write_text(
        json.dumps(
            dict(
                complete=True,
                recipe=recipe,
                native_anchor_base_sha256="base-pin",
                selected=dict(kind="reduced_rank", rank=1, path="rank.pt", sha256=file_digest(path)),
            )
        )
    )
    weights = AuxWeights(tmp_path, torch.device("cpu"))
    assert weights.hidden_kind == "reduced_rank" and weights.hidden_width == 12
    assert weights.hidden_weights["A"].dtype == torch.bfloat16


def test_low_rank_kv_control_uses_no_hidden_capture_and_preserves_native_bank(tmp_path):
    from kvt_vllm.inkling_hidden5_map import apply_hidden_globals

    tensors = {
        f"target/{rank}/{visit}/{state}": torch.full((3, 128), -7.0, dtype=torch.bfloat16)
        for rank in range(8)
        for visit in range(5, 48, 6)
        for state in ("cached_k", "cached_v")
    }
    tensors["embeddings"] = torch.ones(3, 4608, dtype=torch.bfloat16)
    arena = SimpleNamespace(
        config=dict(length=3, source_visit_limit=6, target=dict(identity=dict(world=8))),
        tensor=tensors.__getitem__,
        buffers={f"target/{r}": torch.empty(1) for r in range(8)},
    )
    weights = SimpleNamespace(
        w=torch.empty(1),
        hidden_feature_source="kv-embedding",
        hidden_width=0,
        hidden_kind="reduced_rank",
        hidden_sha256="control",
        hidden_weights=dict(
            loc=torch.zeros(6656),
            inv=torch.ones(6656),
            A=torch.ones(6656, 1),
            B=torch.ones(1, 14336),
            mean_y=torch.zeros(14336),
        ),
    )
    result = apply_hidden_globals(arena, weights, {}, tmp_path, 1)
    assert result["hidden_capture_sha256"] is None and not result["cpu_hidden_export_included"]
    assert (tensors["target/0/5/cached_k"] == -7).all()
    assert (tensors["target/0/11/cached_k"][:1] == -7).all()
    assert (tensors["target/0/11/cached_k"][1:] == -9728).all()
