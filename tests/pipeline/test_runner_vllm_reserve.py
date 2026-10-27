"""A live vLLM server's GPU memory (its process group, per nvidia-smi) does not mark its GPUs busy; dead servers and
other processes do not count."""

import json
import os

from kvt.gen import vllm as V
from kvt.pipeline import runner


def test_served_gb_counts_the_live_server_group_only(tmp_path, monkeypatch) -> None:  # noqa: ANN001
    monkeypatch.setenv("KVT_VLLM_RUN", str(tmp_path))
    me = os.getpid()
    for name, pid in (("live", me), ("dead", 0)):
        (tmp_path / name).mkdir()
        (tmp_path / name / "served.json").write_text(json.dumps({"pid": str(pid)}))
    assert V.served_pgids() == {os.getpgid(me)}

    def smi(fields, timeout=10, what="gpu"):  # noqa: ANN001, ANN202
        if what == "gpu":
            return [["0", "GPU-a"], ["1", "GPU-b"]]
        return [["GPU-a", str(me), "1024"], ["GPU-a", str(me), "512"], ["GPU-b", "999999999", "2048"]]

    monkeypatch.setattr(runner, "smi", smi)
    assert runner.served_gb() == {0: 1.5}   # GPU-b's process is not the server's
