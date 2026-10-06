from __future__ import annotations
import importlib.util
import json
import os
from pathlib import Path
import pytest

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location(
    "qgg_launch_test", HERE / "launch_evaluation.py"
)
assert spec and spec.loader
launch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(launch)


def test_launcher_constants_are_new_root_and_evaluation_bound():
    assert launch.TIMEOUT_SECONDS == 1800
    assert launch.REMOTE_ROOT.endswith("/qwen-granite-generalization-v1")
    assert launch.GPU_UUID == "GPU-6921986c-762e-7cca-b03f-abc354e13109"
    assert (launch.LOCK_DEVICE, launch.LOCK_INODE) == (64769, 19190451)


def test_execute_rejects_replaced_lock(tmp_path: Path):
    lock = tmp_path / "lock"
    lock.write_text("x")
    st = lock.stat()
    with pytest.raises(RuntimeError, match="lock identity"):
        launch.execute(
            ["/bin/true"],
            tmp_path / "out",
            {},
            lock,
            st.st_dev,
            st.st_ino + 1,
            timeout_seconds=0.1,
        )


def test_execute_records_clean_child_exit(tmp_path: Path):
    lock = tmp_path / "lock"
    lock.write_text("x")
    st = lock.stat()
    out = tmp_path / "out"
    env = dict(os.environ)
    env["PROBE_CONFIG_SHA256"] = "abc"
    result = launch.execute(
        ["/usr/bin/true"], out, env, lock, st.st_dev, st.st_ino, timeout_seconds=2
    )
    assert (
        result["returncode"] == 0
        and result["child_reaped"] is True
        and result["signals_sent"] == []
    )
    assert json.loads((out / "exit.json").read_text())["pid"] == result["pid"]
