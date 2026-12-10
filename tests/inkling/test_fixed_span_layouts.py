import pytest
import torch

from kvt_vllm.inkling_periodic_aux import layout_positions, positions
from scripts.inkling_fixed_span_development import span_groups


@pytest.mark.parametrize("n", [13, 69, 70, 75, 76, 1000, 1036, 1100, 16385])
@pytest.mark.parametrize("layout", ["bookends8", "span128"])
def test_fixed_layouts_hold_native_cost_and_cover_original_in_order(n, layout):
    head = 12
    pos = layout_positions(n, head, layout)
    assert len(pos) == len(positions(n, head))
    assert pos == sorted(set(pos)) and pos[:head] == list(range(head))
    assert max(pos) < n
    if len(pos) > head:
        grouped = span_groups(n, head, torch.tensor(pos), layout)
        assert grouped.shape == (n,)
        assert grouped[:head].tolist() == list(range(head))
        assert sorted(set(grouped.tolist())) == list(range(len(pos)))


def test_bookends_and_spans_keep_contiguous_native_text():
    n = 2060
    h = 12
    assert layout_positions(n, h, "bookends8") == list(range(140)) + list(range(1932, 2060))
    assert layout_positions(n, h, "span128") == list(range(12)) + list(range(908, 1036)) + list(range(1932, 2060))
    with pytest.raises(ValueError):
        layout_positions(n, h, "semantic")


def test_native_fraction_uses_passage_length_and_preserves_question_and_generation():
    from kvt_vllm.inkling_pilot import freeze_plan
    from kvt_vllm.inkling_transfer import digest
    from scripts.inkling_fixed_span_development import fractional_tail

    ids = list(range(1212))
    boundary = dict(
        native_head_tokens=12,
        mapped_token_slice=[12, 1012],
        mapped_context_tokens=800,
        native_suffix_tokens=400,
        input_ids=ids,
        input_ids_sha256=digest(ids),
    )
    job = dict(
        uid="a",
        boundary=boundary,
        generation={"max_tokens": 128},
        prefix_length=812,
        repair={"native_recomputed_original_tokens": 200},
    )
    original = freeze_plan(dict(items=[job], quality={"ledger": {}}))
    for denominator, expected in ((2, 500), (4, 250), (8, 200)):
        plan = fractional_tail(original, 1, denominator)
        row = plan["items"][0]
        assert row["boundary"]["input_ids"] == ids and row["generation"] == job["generation"]
        assert row["repair"]["native_recomputed_original_tokens"] == expected
        assert row["prefix_length"] == 1012 - expected
        assert row["source_artifact"] == "mini-" + digest(ids[: 1012 - expected])
    assert original["items"][0]["prefix_length"] == 812


def test_timing_tail_uses_same_original_ids_names_and_native_control():
    from kvt_vllm.inkling_pilot import freeze_plan
    from kvt_vllm.inkling_transfer import digest
    from scripts.inkling_fraction_speed_plan import plan_for_fraction

    ids = list(range(65536))
    boundary = dict(input_ids=ids, input_ids_sha256=digest(ids), native_head_tokens=12, native_suffix_tokens=1025)
    p = freeze_plan(
        dict(
            kind="latency",
            items=[
                dict(
                    uid="same-fixture", boundary=boundary, prefix_length=len(ids) - 1025, generation=dict(max_tokens=1)
                )
            ],
        )
    )
    for d in (2, 4):
        j = plan_for_fraction(p, d)["items"][0]
        assert j["uid"] == "same-fixture" and j["boundary"]["input_ids"] == ids
        assert j["prefix_length"] == len(ids) - 1 - (len(ids) - 13) // d
        assert j["boundary"]["mapped_context_tokens"] + 12 + j["boundary"]["native_suffix_tokens"] == len(ids)


def test_fractional_routes_decode_the_published_arm_directories(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from scripts import inkling_fixed_span_development as experiment
    from scripts.inkling_official_inventory import save, sha

    orig = dict(plan_sha256="unchanged", items=[{}])
    save(tmp_path / "plan.json", orig)
    torch.save({"key": torch.zeros(1)}, tmp_path / "weights.pt")
    save(tmp_path / "index.json", {"weights_sha256": sha(tmp_path / "weights.pt")})
    save(
        tmp_path / "manifest.json",
        dict(complete=True, plan_sha256="unchanged", weight_index=sha(tmp_path / "index.json")),
    )
    monkeypatch.setattr(experiment.pilot, "check_plan", lambda p: None)
    monkeypatch.setattr(experiment.pilot, "open_engine", lambda *args: object())
    monkeypatch.setattr(experiment, "fractional_tail", lambda *args: orig)

    def prepare(*args, label, **kwargs):
        assert args[3] == "periodic8"
        roots = [tmp_path / (label + "-" + arm) for arm in ("native", "value")]
        for r in roots:
            save(r / "plan.json", orig)
        return roots

    got = []

    def decode(args, engine):
        assert (args.root / "plan.json").is_file()
        got.append(args.root.name)
        save(args.root / "summary.json", dict(complete=True, rows=[{"scoring": {"score": 1}}]))

    monkeypatch.setattr(experiment, "prepare", prepare)
    monkeypatch.setattr(experiment, "decode", decode)
    experiment.run(
        SimpleNamespace(
            plan=tmp_path / "plan.json",
            features=tmp_path,
            weights=tmp_path,
            output=tmp_path,
            fractional=True,
            combined=False,
            model="/models/Small",
            revision="test",
            engine_config=None,
            minimum=0,
            deadline=float("inf"),
        )
    )
    assert got == ["tail-2-native", "tail-2-value", "tail-4-native", "tail-4-value"]
