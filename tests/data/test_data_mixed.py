from __future__ import annotations

from kvt.data.base import Example
from kvt.data.examples import mixed_data, stage2_data


def _example(row_id: str) -> Example:
    return Example(id=row_id, prefix=(1,), cont=(2,), thinking=False, group=None, loss_rows=(True,), head=0)


def test_mixed_data_keeps_component_splits_and_provenance() -> None:
    generic = stage2_data("selfstudy", [_example("g-train")], [_example("g-eval")], {"prompts": "p"}, {"p": 1})
    code = stage2_data("traces", [_example("same")], [_example("same")],
                       {"train": "task-train-key", "val": "task-val-key"}, {"split": "frozen"})
    got = mixed_data((("generic", generic), ("deveval", code)))

    assert [e.id for e in got.train] == ["generic:g-train", "deveval:same"]
    assert [e.id for e in got.heldout] == ["generic:g-eval", "deveval:same"]
    assert got.notes["split_rule"] == "component train -> train; component heldout -> heldout"
    assert got.notes["components"]["deveval"]["sha"] == code.sha
    assert "task-train-key" in got.inputs_key and "task-val-key" in got.inputs_key
