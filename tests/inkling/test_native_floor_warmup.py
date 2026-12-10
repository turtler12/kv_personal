import json
import sys
from types import SimpleNamespace

import pytest

from scripts import inkling_native_floor as floor


@pytest.mark.parametrize("warmup,expected", [(None, 128), (200, 200), (500, 200)])
def test_native_warmup_is_separate_uncached_and_default_stays128(tmp_path, monkeypatch, warmup, expected):
    inputs, output = tmp_path / "inputs.json", tmp_path / "out"
    original = list(range(200))
    inputs.write_text(json.dumps([dict(id="prompt", input_ids=original)]))
    calls = []

    class Engine:
        def collective_rpc(self, name):
            assert name == "inkling_placement"
            return [dict(actual_enable_prefix_caching=False, actual_max_num_batched_tokens=1024)]

    monkeypatch.setattr(floor.pilot, "prepare_raw", lambda rows, kind, window: rows)
    monkeypatch.setattr(floor.pilot, "open_engine", lambda *_: (Engine(), {"mock": True}))

    def generate(engine, ids, generation):
        assert generation == dict(max_tokens=1, temperature=0, seed=42)
        calls.append(list(ids))
        return SimpleNamespace(outputs=[SimpleNamespace(token_ids=[1])])

    monkeypatch.setattr(floor.pilot, "native_generate", generate)
    monkeypatch.setattr(floor, "engine_timing", lambda *_: {})
    args = ["native", "--model", "fixture", "--revision", "fixture", "--role", "small", "--tp", "8",
            "--output", str(output), "--inputs", str(inputs)]
    if warmup is not None:
        args += ["--warmup-tokens", str(warmup)]
    monkeypatch.setattr(sys, "argv", args)
    floor.main()
    assert calls == [original[:expected], original]
    summary = json.loads((output / "summary.json").read_text())
    assert summary["cells"][0]["n"] == 1
    assert summary["warmup"]["tokens"] == expected
    assert summary["warmup"]["input_ids_sha256"] == floor.digest(original[:expected])
    assert summary["warmup"]["included_in_measured_calls"] is False


@pytest.mark.parametrize("length", [524288, 1048575])
def test_overnight_native_inputs_use_existing_exact_length_policy(length):
    rows = [dict(id="long", input_ids=[42] * length)]
    with pytest.raises(ValueError, match="daytime"):
        floor.pilot.prepare_raw(rows, kind="latency")
    plan = floor.pilot.prepare_raw(rows, kind="latency", window="overnight")
    assert plan["window"] == "overnight"
    assert len(plan["items"][0]["boundary"]["input_ids"]) == length
