"""The pod scripts: syntax, what env.sh exports, pod_setup argument handling, watch.sh alert analysis, board.py."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"


@pytest.mark.parametrize("name", ["env.sh", "pod_setup.sh", "watch.sh", "pod.sh"])
def test_bash_syntax(name: str) -> None:
    subprocess.run(["bash", "-n", str(SCRIPTS / name)], check=True)


def _source_env(tmp_path: Path, **env: str) -> subprocess.CompletedProcess[str]:
    base = {"PATH": os.environ["PATH"], "HOME": str(tmp_path / "home"), **env}
    (tmp_path / "home").mkdir(exist_ok=True)
    return subprocess.run(["bash", "-c", f"source {SCRIPTS / 'env.sh'} && env"], env=base, capture_output=True,
                          text=True, check=False)


def test_env_sh_exports(tmp_path: Path) -> None:
    hot, dur = tmp_path / "hot", tmp_path / "dur"
    key = tmp_path / "home" / ".openrouter_key"
    key.parent.mkdir(parents=True)
    key.write_text("sk-secret-value")
    r = _source_env(tmp_path, KVT_HOT=str(hot), KVT_DURABLE=str(dur))
    assert r.returncode == 0, r.stderr
    env = dict(line.split("=", 1) for line in r.stdout.splitlines() if "=" in line)
    assert env["KVT_HOT"] == str(hot) and env["KVT_DURABLE"] == str(dur)
    assert env["HF_DATASETS_OFFLINE"] == "1"
    assert env["PYTORCH_CUDA_ALLOC_CONF"] == "expandable_segments:True"
    for var in ("TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR", "HF_HOME", "HF_HUB_CACHE", "UV_PROJECT_ENVIRONMENT"):
        assert env[var].startswith(str(hot / "_hot")), var
    assert env["OMP_NUM_THREADS"] == "8"
    assert "sk-secret-value" not in r.stdout.replace(env.get("OPENROUTER_API_KEY", "\0"), "")
    assert "OPENROUTER_API_KEY" not in env
    assert oct(key.stat().st_mode)[-3:] == "600"
    assert not (dur / "WRITERS").exists()


def test_env_sh_refuses_relative_roots(tmp_path: Path) -> None:
    r = _source_env(tmp_path, KVT_HOT="relative/hot", KVT_DURABLE=str(tmp_path / "dur"))
    assert r.returncode != 0 and "absolute" in r.stderr


def test_pod_setup_needs_a_pipeline() -> None:
    r = subprocess.run(["bash", str(SCRIPTS / "pod_setup.sh")], capture_output=True, text=True, check=False)
    assert r.returncode == 2 and "usage" in r.stderr


def _analyzer(tmp_path: Path) -> Path:
    text = (SCRIPTS / "watch.sh").read_text()
    body = text.split("<<'ANALYZE'\n", 1)[1].split("\nANALYZE\n", 1)[0]
    p = tmp_path / "analyze.py"
    p.write_text(body)
    return p


def _probe(status: dict, gpu: str = "0, 90\n1, 0", ram: int = 50, disk: int = 40, probe: str = "ok") -> str:
    return (f"@@status\n{json.dumps(status)}\n@@gpu\n{gpu}\n@@ram\n{ram}\n@@disk\n{disk}\n@@shm\n10\n"
            f"@@probe\n{probe}\n")


def test_watch_alerts(tmp_path: Path) -> None:
    an = _analyzer(tmp_path)
    status = {"runner_alive": True, "counts": {"running": 2, "pending": 3}, "stale_after_s": 300,
              "gpus": {"total": 4, "busy": [0, 1]},
              "steps": [{"key": "fit-a", "label": "fit p m", "status": "running", "gpus": [0], "heartbeat_age_s": 10},
                        {"key": "eval-b", "label": "eval", "status": "running", "gpus": [1],
                         "heartbeat_age_s": 900}]}

    def run(inp: str) -> list[str]:
        r = subprocess.run(["python3", str(an), "12:00Z", str(tmp_path)], input=inp, capture_output=True, text=True,
                           check=True)
        return r.stdout.splitlines()

    first = run(_probe(status, ram=5, disk=90, probe="fail"))
    text = "\n".join(first)
    assert "ALERT stale heartbeat 900s: eval-b" in text
    assert "ALERT host RAM available 5%" in text and "ALERT disk 90%" in text
    assert "ALERT /workspace probe failed" in text and "idle" not in text      # idle needs two probes in a row
    second = "\n".join(run(_probe(status)))
    assert "ALERT GPUs [1] held by running steps are idle" in second
    assert "EVENT GPUs [2, 3] free while 3 steps pend" in second
    dead = {**status, "runner_alive": False, "counts": {"pending": 3, "failed": 1}, "steps": []}
    third = "\n".join(run(_probe(dead)))
    assert "ALERT runner not running" in third and "ALERT failed steps 0 -> 1" in third


def test_board_reads_runs_and_survives_unreachable_pods(tmp_path: Path) -> None:
    conf, bin_, hot = tmp_path / "home" / ".config" / "kvt", tmp_path / "bin", tmp_path / "hot"
    conf.mkdir(parents=True)
    bin_.mkdir()
    (conf / "pods").write_text("# name args\nup -p 1 root@a\ndown -p 2 root@b\n")
    (conf / "runs").write_text(f"up configs/pipelines/p.toml {hot}\ndown configs/pipelines/q.toml /root/kvt\n"
                               f"up configs/pipelines/none.toml {hot}\n")
    snap = {"pipeline": "p", "pod": "pod-a", "time": time.time(), "runner_alive": True, "runner_pid": os.getpid(),
            "total": 2, "counts": {"done": 1, "running": 1},
            "steps": [{"key": "eval-x", "label": "eval map:a mrcr screen n=9", "status": "running", "gpus": [0],
                       "elapsed_s": 70, "rows_done": 3, "rows_total": 9, "eta_s": 120}],
            "table": [], "alerts": ["disk hot: 1 GB free"]}
    (hot / "runs" / "p").mkdir(parents=True)
    (hot / "runs" / "p" / "status.json").write_text(json.dumps(snap))
    ssh = bin_ / "ssh"     # runs the remote command here (its last argument)
    ssh.write_text("#!/bin/bash\ncase \"$*\" in *root@b*) echo 'connect timed out' >&2; exit 255 ;; esac\n"
                   'exec bash -c "${@: -1}"\n')
    ssh.chmod(0o755)
    env = {"PATH": f"{bin_}:{os.environ['PATH']}", "HOME": str(tmp_path / "home")}
    board = [sys.executable, str(SCRIPTS / "board.py")]
    r = subprocess.run(board, env=env, capture_output=True, text=True, check=True)
    assert "up/p on pod-a: 1/2 done, 1 running | runner alive" in r.stdout
    assert "3/9" in r.stdout and "eta 2m00s" in r.stdout
    assert "down/q: ERROR unreachable: connect timed out" in r.stdout
    assert "up/none: ERROR no status.json" in r.stdout
    r = subprocess.run([*board, "--alerts"], env=env, capture_output=True, text=True, check=False)
    assert r.returncode == 1 and [x.split(" ", 2)[2] for x in r.stdout.splitlines()] == [
        "up/p: disk hot: 1 GB free", "down/q: unreachable: connect timed out",
        "up/none: no status.json (no runner has written one)"]
