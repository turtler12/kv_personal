"""Screen driver (pod, branch qwen35-mapper): run + score evals for arms of the Qwen3.5 pair, the first n eval items,
through the same code the pipeline's eval / score steps run (``kvt.evals.run.run_eval``, ``kvt.scoring.score``).

    python scratchpads/qwen35/decode/run_screen.py --evals quality_off,deveval --arms native:source,native:receiver
    python scratchpads/qwen35/decode/run_screen.py --evals quality_off --arms map:sup1k --map-key <run_key>
    python scratchpads/qwen35/decode/run_screen.py --restore     # copy the eval data pins from durable once

Mapped arms read the map at ``maps/<pair>/<run_key>/`` on hot (its digest from the SlotMap file). Prints one
``SCREEN {json}`` line per (eval, arm) with the score file's summary.
"""

from __future__ import annotations

import argparse
import json
import time

PAIR = "qwen3.5-0.8b__qwen3.5-4b"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--evals", default="quality_off,deveval")
    ap.add_argument("--arms", default="native:source,native:receiver")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--map-key", help="run key of map:sup1k (maps/<pair>/<run_key>/ on hot)")
    ap.add_argument("--restore", action="store_true", help="copy data/eval-raw + data/eval-hf-datasets to hot")
    ap.add_argument("--no-score", action="store_true")
    a = ap.parse_args()

    if a.restore:
        from kvt.store.sync import restore_report

        rep = restore_report(["data/eval-raw", "data/eval-hf-datasets"])
        print(f"restore: {len(rep.copied)} copied, {rep.skipped} up to date, {len(rep.refused)} refused")
        return

    from kvt import paths
    from kvt.config import load
    from kvt.config.schema import BackendId, SpeedConfig
    from kvt.evals.base import ArmId
    from kvt.evals.benches import bench
    from kvt.evals.benches.sources import filter_tokenizer
    from kvt.evals.protocol import eval_items
    from kvt.evals.run import run_eval, wanted_items
    from kvt.maps.artifact import SlotMap

    pair = load.load_pair(PAIR)
    evals, rules = load.load_evals(), load.load_globals()
    for eid in a.evals.split(","):
        spec = evals.evals[eid]
        ftok = filter_tokenizer(rules) if bench(spec.bench).uses_filter else None
        items = wanted_items(eid, eval_items(spec, bench(spec.bench), "eval", ftok, rules=rules), a.n, shard=None,
                             n_shards=1)
        for label in a.arms.split(","):
            kind, name = label.split(":", 1)
            if kind == "map":
                if not a.map_key:
                    raise SystemExit("map arms need --map-key")
                sm = SlotMap.load(paths.hot(paths.map_file_rel(pair.name, a.map_key)))
                arm = ArmId(kind="mapped", label=label, model=pair.receiver, backend=BackendId(kind="hf"),
                            source=pair.source, pair=pair.name, map_digest=sm.digest(), map_dtype=spec.map_dtype,
                            map_run_key=a.map_key)
            else:
                model = {"source": pair.source, "receiver": pair.receiver}[name]
                arm = ArmId(kind=kind, label=label, model=model, backend=BackendId(kind="hf"))   # type: ignore[arg-type]
            t0 = time.time()
            base = run_eval(spec, arm, pair, n=a.n, items="eval", shard=None, n_shards=1, speed=SpeedConfig(),
                            rules=rules, code_commit="qwen35-mapper-worktree")
            res: dict[str, object] = {"eval": eid, "arm": label, "n": a.n, "result": str(base),
                                      "run_s": round(time.time() - t0, 1)}
            if not a.no_score and spec.scorer is not None:
                from kvt.scoring.score import score_result

                s = score_result(spec, base, items={it.id: it for it in items}, rules=rules,
                                 ids={it.id for it in items})
                res["score"] = {k: v for k, v in vars(s).items() if not k.startswith("_")} if hasattr(s, "__dict__") \
                    else str(s)
            else:
                from kvt.analysis.results import read_result

                _h, rows = read_result(base)
                got = [r for r in rows.values() if r.pass_ == "first" and r.id in {it.id for it in items}]
                res["accuracy"] = sum(bool(r.correct) for r in got) / max(1, len(got))
                res["rows"] = len(got)
            print("SCREEN " + json.dumps(res, default=str), flush=True)


if __name__ == "__main__":
    main()
