"""D27 native head on a hybrid receiver: an eval decoder runs with DeltaNet input recording off
(kvt.evals.run), yet ``native_head_slots`` must still read the head prefill back through ``to_slots``."""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("transformers")

from kvt.maps import bridge  # noqa: E402

from tests.models_qwen35.q35_tiny import tiny_adapter  # noqa: E402


def test_native_head_slots_with_recording_off(tmp_path: Path) -> None:
    rec = tiny_adapter(tmp_path, blocks=1, hidden=48, seed=3, name="tiny-q35-head")
    head = [5, 9, 13]
    rec.record_inputs = False                       # what kvt.evals.run sets on hybrid decoders
    off = bridge.native_head_slots(rec, head)
    assert rec.record_inputs is False                # restored
    bridge._HEADS.pop(rec, None)
    rec.record_inputs = True
    on = bridge.native_head_slots(rec, head)
    for name, per in on.items():
        for a, b in zip(per, off[name], strict=True):
            assert (a is None) == (b is None)
            if a is not None:
                assert a.shape[1] == len(head) and (a == b).all(), name
