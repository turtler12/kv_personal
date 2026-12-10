import torch

from scripts.inkling_hidden5_fit import predict_reduced
from scripts.inkling_hidden5_query_fit import HiddenFactors, restrict_queries
from scripts.inkling_query_position_sidecar import contained_positions


def test_factors_start_at_exact_deployed_bf16_prediction():
    torch.manual_seed(7)
    obj = dict(
        loc=torch.randn(12),
        inv=torch.rand(12),
        A=torch.randn(12, 4),
        B=torch.randn(4, 14336),
        mean_y=torch.randn(14336),
    )
    model = HiddenFactors(obj)
    x = torch.randn(9, 12).bfloat16()
    expected = predict_reduced(x, obj).reshape(9, 7, 2, 1024)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        h = model.encode(x)
        for group in (1, 3, 7):
            for rank in (0, 4, 7):
                actual = model.correction(h, group, rank)
                assert torch.equal(actual, expected[:, group - 1, :, rank * 128 : (rank + 1) * 128])
        objective = model.correction(h, 1, 0).float().square().mean()
    objective.backward()
    assert model.A.grad.isfinite().all() and model.A.grad.abs().sum() > 0
    assert model.B.grad.isfinite().all() and model.B.grad.abs().sum() > 0


def test_query_categories_keep_actual_positions_bias_and_readouts():
    row = dict(positions=torch.tensor([10, 11, 12, 13]))
    for key in ("q", "bias_rows", "bias_key_origins", "sinks", "target"):
        row[key] = torch.arange(12).reshape(4, 3)
    queries = {0: dict(visits={5: row}, uid="same")}
    selected = restrict_queries(queries, [11, 13])
    assert selected[0]["visits"][5]["positions"].tolist() == [11, 13]
    assert torch.equal(selected[0]["visits"][5]["target"], row["target"][[1, 3]])
    assert queries[0]["visits"][5]["positions"].tolist() == [10, 11, 12, 13]


def test_character_boundary_crossing_tokens_are_excluded():
    offsets = [(0, 3), (3, 5), (5, 8), (8, 8), (8, 9), (9, 12)]
    assert contained_positions(offsets, 4, 10) == [2, 4]
    assert contained_positions(offsets, 9, 12) == [5]
    assert contained_positions(offsets, 12, 12) == []


def test_balanced_categories_get_equal_loss_and_uncovered_rows_use_original(monkeypatch):
    import scripts.inkling_hidden5_query_fit as trainer

    calls = []

    def fake_loss(model, doc, slots, query_positions):
        calls.append((doc["queries"], query_positions))
        return torch.tensor(float(doc["queries"])), torch.full((3,), float(doc["queries"]))

    monkeypatch.setattr(trainer, "readout_loss", fake_loss)
    objective, metrics = trainer.loss(None, dict(queries=9, balanced=[2, 6]), [8])
    assert objective.item() == 4 and metrics.tolist() == [4, 4, 4]
    assert calls == [(2, 4), (6, 4)]
    calls.clear()
    objective, _ = trainer.loss(None, dict(queries=9, balanced=[]), [8])
    assert objective.item() == 9 and calls == [(9, 8)]


def test_query_chunk_exception_requires_same_full_input_and_original_suffix_positions():
    import pytest

    from kvt_vllm.inkling_transfer import digest
    from scripts.inkling_query_position_sidecar import capture_positions

    ids = list(range(4104))
    job = dict(uid="fixed", prefix_length=3900, boundary=dict(input_ids=ids))
    override = dict(
        input_ids_sha256=digest(ids),
        prompt_tokens=4104,
        positions=list(range(4064, 4096)),
        reason="native query probe does not capture the final8-token kernel",
    )
    assert capture_positions(job, {}) == list(range(4072, 4104))
    assert capture_positions(job, {"fixed": override}) == list(range(4064, 4096))
    for changed in (
        dict(override, input_ids_sha256="wrong"),
        dict(override, positions=[4104]),
        dict(override, positions=[3899]),
        dict(override, positions=[4064, 4064]),
    ):
        with pytest.raises(AssertionError):
            capture_positions(job, {"fixed": changed})
