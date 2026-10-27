"""A live vLLM server's GPU share does not mark its GPUs busy for the runner (dead servers do not count)."""

import json
import os

from kvt.pipeline import runner


def test_served_gb_counts_live_servers_only(tmp_path, monkeypatch) -> None:  # noqa: ANN001
    monkeypatch.setenv("KVT_VLLM_RUN", str(tmp_path))
    monkeypatch.setattr(runner, "smi", lambda fields: [("0", "1000"), ("1", "1000"), ("2", "1000")])
    for name, pid, devices in (("live", os.getpid(), "0,1"), ("dead", 0, "2")):
        (tmp_path / name).mkdir()
        (tmp_path / name / "served.json").write_text(json.dumps({"pid": str(pid), "devices": devices,
                                                                 "gpu_memory_utilization": "0.85"}))
    got = runner.served_gb()
    assert set(got) == {0, 1}
    assert abs(got[0] - 0.85 * 1000 / 1024) < 1e-6
