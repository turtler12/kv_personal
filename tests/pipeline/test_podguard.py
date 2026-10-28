"""The pod guard: scripts/podguard.py decisions, and scripts/pod.sh / board.py over a fake ssh that runs the remote
command locally (a tmp hot root, a tmp git checkout, a fake ``python`` for ``kvt up`` / ``kvt wait``)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
sys.path.insert(0, str(SCRIPTS))
import podguard as G  # noqa: E402

NOW = 1_000_000.0


def lease(owner: str = "GLM session", *, pid: int = 4242, age: float = 10.0, checkout: str = "/root/kvc") -> dict:
    return {"owner": owner, "pipelines": ["reason4-glm"], "checkout": checkout, "pid": pid, "heartbeat": NOW - age,
            "eta_s": 3600}


def probe(lease_: dict | None = None, procs: list[tuple[int, str, str]] = ()) -> dict:
    return {"now": NOW, "lease": lease_, "procs": list(procs)}


def why(action: str = "deploy", *, tags: dict | None = None, pr: dict | None = None, co: str = "/root/kvc",
        me: str = "Hy session") -> list[str]:
    return G.reasons(action, pod="b300", tags=tags or {}, probe=probe() if pr is None else pr, checkout=co, me=me)


def test_free_pod_is_allowed() -> None:
    assert why() == [] and why("up") == [] and why("setup") == []


def test_live_process_on_the_checkout_refuses() -> None:
    pr = probe(procs=[(77, "/root/kvc", "python -m kvt run /root/kvc/configs/pipelines/x.toml")])
    got = why(pr=pr)
    assert len(got) == 1 and "live pid 77 runs from /root/kvc" in got[0] and "deploy would change the code" in got[0]
    assert "a runner already runs" in why("up", pr=pr)[0]
    assert why(pr=pr, co="/root/kvc-hy3") == []          # another checkout: free (no lease)


def test_foreign_lease_fresh_or_alive_refuses_own_or_expired_does_not() -> None:
    got = why(pr=probe(lease()))
    assert len(got) == 1 and "leased by 'GLM session'" in got[0] and "pid 4242 gone" in got[0] and "ETA 60 min" in got[0]
    assert why(pr=probe(lease()), me="glm SESSION") == []                        # owners compare case-insensitively
    assert why(pr=probe(lease(age=900))) == []                                   # stale and its pid gone
    alive = probe(lease(age=900), procs=[(4242, "/root/kvc-glm", "python -m kvt run x")])
    assert "pid 4242 alive" in why(pr=alive)[0]                                  # stale heartbeat, live runner
    assert why(pr=probe(lease("")), me="")[0].startswith("pod b300 is leased by 'an unnamed session'")
    assert why("status", pr=probe(lease())) == [] and why("stop", pr=probe(lease())) == []   # not probed


def test_deploy_ignores_another_checkouts_lease_setup_and_up_do_not() -> None:
    alive = probe(lease(checkout="/root/kvc-r4"), procs=[(4242, "/root/kvc-r4", "python -m kvt run x")])
    assert why("deploy", pr=alive, me="") == [] and why("deploy", pr=probe(lease(checkout="/root/kvc-r4/"))) == []
    assert "leased by 'GLM session'" in why("up", pr=alive)[0] and "leased by" in why("setup", pr=alive)[0]
    assert "leased by" in why("deploy", pr=probe(lease(checkout="/root/kvc/")))[0]   # its own checkout: held


def test_lease_of_a_live_runner_on_the_checkout_refuses_even_its_owner() -> None:
    pr = probe(lease(), procs=[(4242, "/elsewhere", "python -m kvt run x")])
    assert any("uses /root/kvc" in w for w in why(pr=pr, me="GLM session"))


def test_pod_tags() -> None:
    assert G.split_tags(["-p", "1", "banned=flaky disk", "reserved=GLM", "root@a"]) == (
        ["-p", "1", "root@a"], {"banned": "flaky disk", "reserved": "GLM"})
    assert "banned" in why("deploy", tags={"banned": ""})[0] and why("status", tags={"banned": ""}) == []
    assert why("ssh", tags={"banned": "x"})[0] == "pod b300 is banned in " + str(G.CONF / "pods") + " (x)"
    assert "reserved for 'GLM'" in why("up", tags={"reserved": "GLM"})[0]
    assert why("up", tags={"reserved": "GLM"}, me="glm") == [] and why("ssh", tags={"reserved": "GLM"}) == []
    assert "could not read the lease" in G.reasons("deploy", pod="b300", tags={}, probe=None, checkout="/x", me="m")[0]


def test_owner_from_env_or_runs_comment(tmp_path: Path) -> None:
    (tmp_path / "runs").write_text("# pod pipeline hot [checkout]   # owner\n"
                                   "b300 configs/pipelines/reason4-glm.toml /root/kvt /root/kvc   # GLM session: r4\n"
                                   "b300 configs/pipelines/gemma4.toml /root/kvt   # E2B last evals\n")
    assert G.owner("b300", ["reason4-glm"], tmp_path, env={}) == "GLM session"
    assert G.owner("b300", ["configs/pipelines/gemma4.toml"], tmp_path, env={}) == "E2B last evals"
    assert G.owner("b300", ["reason4-glm"], tmp_path, env={"KVT_OWNER": "me"}) == "me"
    assert G.owner("h200", ["reason4-glm"], tmp_path, env={}) == ""


def fake_runner(cwd: Path, argv0: str = "python -m kvt run /x/p.toml") -> subprocess.Popen:
    """A process whose command line looks like a runner's, running from ``cwd``."""
    p = subprocess.Popen(["bash", "-c", f'exec -a "{argv0}" sleep 60'], cwd=cwd)
    time.sleep(0.2)
    return p


def test_probe_lists_kvt_processes_but_not_itself(tmp_path: Path) -> None:
    hot = tmp_path / "hot"
    (hot / "_hot").mkdir(parents=True)
    (hot / "_hot" / "LEASE").write_text(json.dumps(lease()) + "\n")
    co = tmp_path / "co"
    co.mkdir()
    p = fake_runner(co)
    try:
        out = subprocess.run(["bash", "-c", G.probe_cmd(str(hot))], capture_output=True, text=True, check=True).stdout
    finally:
        p.kill()
    got = G.parse_probe(out)
    assert got is not None and got["lease"]["owner"] == "GLM session" and abs(got["now"] - time.time()) < 5
    mine = [x for x in got["procs"] if x[1] == str(co.resolve())]
    assert [x[0] for x in mine] == [p.pid] and mine[0][2].startswith("python -m kvt run /x/p.toml")
    assert G.parse_probe("") is None


# ------------------------------------------------------------------------------------------------- pod.sh, board.py
class Pod:
    """A fake pod: HOME with the registry, a bin dir (ssh runs the command locally), hot root, git checkout."""

    def __init__(self, root: Path) -> None:
        root = root.resolve()
        self.root, self.home, self.bin, self.hot = root, root / "home", root / "bin", root / "hot"
        self.conf = self.home / ".config" / "kvt"
        for d in (self.conf, self.bin, self.hot / "_hot"):
            d.mkdir(parents=True)
        (self.bin / "ssh").write_text('#!/bin/bash\nexec bash -c "${@: -1}"\n')
        (self.bin / "ssh-add").write_text("#!/bin/bash\nexit 0\n")
        venv = root / "venv" / "bin"
        venv.mkdir(parents=True)
        (venv / "python").write_text('#!/bin/bash\necho "PY owner=$KVT_OWNER hot=$KVT_HOT args=$*"\n'
                                     'exit "${FAKE_RC:-0}"\n')   # never a real kvt: no runner can start
        for f in (self.bin / "ssh", self.bin / "ssh-add", venv / "python"):
            f.chmod(0o755)
        self.origin, self.co = root / "origin.git", root / "co"
        git = ["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "init.defaultBranch=lily"]
        subprocess.run([*git, "init", "-q", "--bare", str(self.origin)], check=True)
        subprocess.run([*git, "clone", "-q", str(self.origin), str(self.co)], check=True, capture_output=True)
        self.git = [*git, "-C", str(self.co)]
        subprocess.run([*self.git, "commit", "-q", "--allow-empty", "-m", "first"], check=True)
        subprocess.run([*self.git, "push", "-q", "origin", "HEAD:lily"], check=True, capture_output=True)
        (self.co / "scripts").mkdir()
        (self.co / "scripts" / "env.sh").write_text(f"export UV_PROJECT_ENVIRONMENT={root / 'venv'}\n"
                                                    f"export PATH={venv}:$PATH\n")
        (self.conf / "pods").write_text("pa -p 1 root@a\nbad -p 2 banned=broken root@b\nres -p 3 reserved=GLM root@c\n")
        (self.conf / "runs").write_text(f"pa configs/pipelines/p.toml {self.hot} {self.co}   # Hy session: natives\n")

    def advance_origin(self) -> str:
        """A new commit on origin/lily (from a second clone); returns its short sha."""
        other = self.root / "other"
        if not other.exists():
            subprocess.run(["git", "clone", "-q", str(self.origin), str(other)], check=True, capture_output=True)
        g = ["git", "-c", "user.name=t", "-c", "user.email=t@t", "-C", str(other)]
        subprocess.run([*g, "pull", "-q", "origin", "lily"], check=True, capture_output=True)
        subprocess.run([*g, "commit", "-q", "--allow-empty", "-m", "next"], check=True)
        subprocess.run([*g, "push", "-q", "origin", "HEAD:lily"], check=True, capture_output=True)
        return subprocess.run([*g, "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()

    def head(self) -> str:
        return subprocess.run([*self.git, "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()

    def put_lease(self, owner: str, age: float = 5.0, pid: int = 999_999, checkout: str = "/root/elsewhere") -> None:
        (self.hot / "_hot" / "LEASE").write_text(json.dumps(
            {"owner": owner, "pipelines": ["p"], "checkout": checkout, "pid": pid,
             "heartbeat": time.time() - age}) + "\n")

    def sh(self, *args: str, **env: str) -> subprocess.CompletedProcess[str]:
        base = {"PATH": f"{self.bin}:{os.environ['PATH']}", "HOME": str(self.home), **env}
        return subprocess.run(["bash", str(SCRIPTS / "pod.sh"), *args], env=base, capture_output=True, text=True,
                              timeout=60, check=False)


@pytest.fixture
def pod(tmp_path: Path) -> Pod:
    return Pod(tmp_path)


def test_deploy_keeps_its_cli_and_is_refused_under_a_live_runner(pod: Pod) -> None:
    new = pod.advance_origin()
    p = fake_runner(pod.co)
    try:
        r = pod.sh("pa", "deploy", "lily", "--checkout", str(pod.co), "--hot", str(pod.hot))
        assert r.returncode == 3 and "REFUSED deploy on pa" in r.stderr and f"live pid {p.pid} runs from" in r.stderr
        assert pod.head() != new
        r = pod.sh("pa", "deploy", "--force", "lily", "--checkout", str(pod.co), "--hot", str(pod.hot))
        assert r.returncode == 0, r.stderr
        assert "--force: going ahead" in r.stderr and r.stdout.startswith(new) and pod.head() == new
    finally:
        p.kill()
    new = pod.advance_origin()
    r = pod.sh("pa", "deploy", "lily", "--checkout", str(pod.co), "--hot", str(pod.hot))
    assert r.returncode == 0 and r.stderr == "" and pod.head() == new


def test_deploy_refused_by_another_owners_fresh_lease_on_its_checkout(pod: Pod) -> None:
    pod.put_lease("GLM session", checkout=str(pod.co))
    args = ("pa", "deploy", "--checkout", str(pod.co), "--hot", str(pod.hot))
    r = pod.sh(*args)
    assert r.returncode == 3 and "leased by 'GLM session'" in r.stderr and "--force overrides" in r.stderr
    assert pod.sh(*args, KVT_OWNER="GLM session").returncode == 0
    pod.put_lease("GLM session", age=600, checkout=str(pod.co))   # stale, pid gone: free
    assert pod.sh(*args).returncode == 0


def test_deploy_to_a_checkout_without_a_runner_is_free_under_another_checkouts_lease(pod: Pod) -> None:
    """The lead deploys to a checkout no runner uses while another owner's runner (live, its lease fresh) runs from
    another checkout of the same hot root: allowed; ``up`` (one runner per hot root) is still refused."""
    p = fake_runner(pod.root)                                 # a live kvt run whose cwd is not the target checkout
    try:
        pod.put_lease("GLM session", pid=p.pid, checkout=str(pod.root))
        new = pod.advance_origin()
        r = pod.sh("pa", "deploy", "lily", "--checkout", str(pod.co), "--hot", str(pod.hot))
        assert r.returncode == 0 and r.stderr == "" and pod.head() == new, r.stderr
        r = pod.sh("pa", "up", "p")
        assert r.returncode == 3 and "leased by 'GLM session'" in r.stderr
    finally:
        p.kill()


def test_up_passes_the_registry_owner_and_honours_the_lease(pod: Pod) -> None:
    r = pod.sh("pa", "up", "p")
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == f"PY owner=Hy session hot={pod.hot} args=-m kvt up configs/pipelines/p.toml"
    pod.put_lease("GLM session")
    r = pod.sh("pa", "up", "p", "configs/pipelines/q.toml")
    assert r.returncode == 3 and "REFUSED up on pa" in r.stderr and "PY" not in r.stdout
    r = pod.sh("pa", "up", "p", "configs/pipelines/q.toml", "--force")
    assert r.returncode == 0 and r.stdout.strip().endswith("-m kvt up configs/pipelines/p.toml configs/pipelines/q.toml")


def test_banned_and_reserved_pods(pod: Pod) -> None:
    r = pod.sh("bad", "ssh", "true")
    assert r.returncode == 3 and "pod bad is banned" in r.stderr and "(broken)" in r.stderr
    (pod.bin / "ssh").write_text('#!/bin/bash\nprintf "%s\\n" "$@"\n')   # prints its argv
    r = pod.sh("pa", "ssh", "rm", "--force", "x")                   # the remote command keeps its own --force
    assert r.returncode == 0 and r.stdout.split()[-3:] == ["rm", "--force", "x"], r.stderr
    r = pod.sh("bad", "ssh", "--force", "true")                    # a leading --force is the guard's
    assert r.returncode == 0 and r.stdout.split()[-1] == "true" and "--force" not in r.stdout.split()
    r = pod.sh("res", "stop", "p")
    assert r.returncode == 3 and "reserved for 'GLM'" in r.stderr


def test_wait_wrapper_runs_kvt_wait_and_keeps_its_exit_code(pod: Pod) -> None:
    r = pod.sh("pa", "wait", "p", "--until", "eval-*", "--stall", "5", FAKE_RC="4")
    assert r.returncode == 4
    assert r.stdout.strip() == f"PY owner= hot={pod.hot} args=-m kvt wait configs/pipelines/p.toml --until eval-* --stall 5"


def test_board_shows_pod_tags_and_the_lease(pod: Pod) -> None:
    pod.put_lease("GLM session", pid=os.getpid())
    snap = {"pipeline": "p", "pod": "pod-a", "time": time.time(), "runner_alive": True, "runner_pid": os.getpid(),
            "total": 1, "counts": {"running": 1}, "steps": [], "table": [], "alerts": []}
    (pod.hot / "runs" / "p").mkdir(parents=True)
    (pod.hot / "runs" / "p" / "status.json").write_text(json.dumps(snap))
    env = {"PATH": f"{pod.bin}:{os.environ['PATH']}", "HOME": str(pod.home)}
    r = subprocess.run([sys.executable, str(SCRIPTS / "board.py"), "--brief"], env=env, capture_output=True,
                       text=True, check=True)
    assert "pods: bad banned=broken  res reserved=GLM" in r.stdout
    assert f"lease: GLM session | p | /root/elsewhere | pid {os.getpid()} alive | heartbeat" in r.stdout
