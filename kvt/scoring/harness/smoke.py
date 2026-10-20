"""Pod smokes of the scorer environments (never run by the CPU test suite: they need the built harnesses and the data
pins). Each builds the environment if needed (:func:`kvt.scoring.harness.ensure`), runs a few REFERENCE solutions
through the real harness and returns a small report; a reference that does not pass means the environment is broken.

    python -c "from kvt.scoring.harness.smoke import run_all; print(run_all())"
"""

from __future__ import annotations

from pathlib import Path

from kvt.scoring.harness import default_env, ensure

__all__ = ["bcb_smoke", "deveval_smoke", "math500_smoke", "run_all"]


def deveval_smoke(n: int = 3, env: Path | None = None) -> dict[str, object]:
    """The first ``n`` DevEval namespaces' own reference bodies through pass_k.py (expect ``Pass``)."""
    from kvt.scoring import deveval

    env = Path(env) if env is not None else default_env("deveval")
    lock = ensure("deveval", env)
    h = env / "harness"
    rows = list(deveval.data_rows(h).values())[:n]
    by_repo: dict[str, list[dict[str, str]]] = {}
    for r in rows:
        lines = (h / "Source_Code" / r["completion_path"]).read_text().splitlines(keepends=True)
        s, e = r["body_position"]
        by_repo.setdefault(r["project_path"], []).append({"namespace": r["namespace"],
                                                          "completion": "".join(lines[s - 1:e])})
    res: dict[str, str] = {}
    with deveval.HarnessLock(h):
        deveval.restore_source(env)
        for repo, comps in by_repo.items():
            res.update(deveval.run_pass_k(env, deveval._tag("smoke", repo, comps), comps, repo))
        deveval.restore_source(env)
    return {"lock": lock, "results": res, "ok": bool(res) and all(v == "Pass" for v in res.values())}


def bcb_smoke(n: int = 3, env: Path | None = None) -> dict[str, object]:
    """The first ``n`` BigCodeBench reference programs through the worker (expect ``pass``)."""
    from kvt.scoring import bcb

    env = Path(env) if env is not None else default_env("bcb")
    lock = ensure("bcb", env)
    tasks = list(bcb.tasks().values())[:n]
    res = bcb.run_worker([{"mode": "gold", "task_id": t["task_id"],
                           "program": str(t["complete_prompt"]) + "\n" + str(t["canonical_solution"])}
                          for t in tasks], env, workers=min(n, bcb.WORKERS))
    status = {str(t["task_id"]): str(r["status"]) for t, r in zip(tasks, res, strict=True)}
    return {"lock": lock, "results": status, "ok": all(v == "pass" for v in status.values())}


def math500_smoke(env: Path | None = None) -> dict[str, object]:
    """math_verify on a known-equivalent and a known-different pair."""
    from kvt.scoring import math500
    from kvt.scoring.harness import python_of

    env = Path(env) if env is not None else default_env("math500")
    lock = ensure("math500", env)
    res = math500.verify_pairs([("\\frac{1}{2}", "0.5"), ("3", "4")], python_of(env), workers=2)
    return {"lock": lock, "results": res, "ok": [r["ok"] for r in res] == [True, False]}


def run_all() -> dict[str, dict[str, object]]:
    return {"deveval": deveval_smoke(), "bcb": bcb_smoke(), "math500": math500_smoke()}
