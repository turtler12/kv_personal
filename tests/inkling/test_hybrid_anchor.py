from types import SimpleNamespace

import pytest
import torch

from scripts.inkling_hybrid_anchor_fit import features, split_docs


def test_feature_contract_uses_contextual_mini11_not_mini5():
    x = torch.cat([torch.full((2, 1024), float(i)) for i in range(4)] + [torch.full((2, 4608), 9.0)], 1)
    y = torch.stack([torch.full((2, 1024), float(i + 20)) for i in range(16)], 1)
    z = features(x, y)
    assert z.shape == (2, 8704)
    assert [z[0, i * 1024].item() for i in range(4)] == [20, 21, 1, 3]
    assert torch.equal(z[:, 4096:], x[:, 4096:])
    baseline = features(x, y, contextual_mini=False)
    assert baseline.shape == (2, 6656)
    assert torch.equal(baseline, torch.cat([z[:, :2048], z[:, 4096:]], 1))


def test_split_rejects_shared_source_and_accepts_variable_membership():
    docs = [
        dict(
            id=str(i),
            split="fit" if i < 3 else "calibration",
            **{k: str(i) for k in ("source_prompt_sha256", "context_sha256", "text_sha256", "input_ids_sha256")},
        )
        for i in range(5)
    ]
    assert list(map(len, split_docs(docs))) == [3, 2]
    docs[-1]["source_prompt_sha256"] = "0"
    with pytest.raises(AssertionError):
        split_docs(docs)


def test_overlay_preserves_head_early_banks_and_all_non_global_states():
    from kvt_vllm.inkling_hybrid_anchor_map import apply_hybrid_globals

    tensors = {
        f"target/{r}/{v}/{s}": torch.full((5, 512), -3.0, dtype=torch.bfloat16)
        for r in range(2)
        for v in range(5, 48, 6)
        for s in ("cached_k", "cached_v", "conv_k")
    }
    tensors.update(
        {
            f"source/{r}/11/{s}": torch.full((5, 512), float(r + 1), dtype=torch.bfloat16)
            for r in range(2)
            for s in ("cached_k", "cached_v")
        }
    )
    tensors["embeddings"] = torch.ones(5, 4608, dtype=torch.bfloat16)
    arena = SimpleNamespace(
        config={
            "length": 5,
            "source_visit_limit": 12,
            "source": {"identity": {"world": 2}},
            "target": {"identity": {"world": 2}},
        },
        tensor=tensors.__getitem__,
        buffers={"target/0": torch.empty(1), "target/1": torch.empty(1)},
    )

    class Matrix:
        device = torch.device("cpu")

        def __rmatmul__(self, x):
            return x[:, 2048:2049].expand(len(x), 14336)

    weights = SimpleNamespace(hybrid_w=Matrix(), hybrid_bias=torch.zeros(14336), hybrid_sha256="pin")
    result = apply_hybrid_globals(arena, weights, 2)
    assert result["source_visit_limit"] == 12
    for key, value in tensors.items():
        if key.startswith("target"):
            _, _, visit, state = key.split("/")
            assert (value[:2] == -3).all()
            assert (value[2:] == (1 if int(visit) > 5 and state != "conv_k" else -3)).all()
    arena.config["source_visit_limit"] = 6
    with pytest.raises(Exception, match="not Mini12"):
        apply_hybrid_globals(arena, weights, 2)
