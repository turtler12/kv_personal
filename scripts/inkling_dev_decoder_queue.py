"""Share one pinned Small decoder across independently frozen development interventions."""

import argparse
import os
import time
from pathlib import Path
from types import SimpleNamespace

from kvt_vllm import inkling_pilot as pilot
from kvt_vllm.inkling_transfer import artifact_name, digest, rank_paths
from scripts.inkling_native_tail_control import run as native_tail
from scripts.inkling_official_dev_screen import decode
from scripts.inkling_official_inventory import read, save, sha


def matched_evaluation(original, candidate):
    """Check source prompts and budgets, including explicitly shortened receiver layouts."""
    assert digest(original["quality"]["manifest"]) == digest(candidate["quality"]["manifest"])
    grid = "compact_memory_route" in candidate
    if grid:
        from kvt_vllm.inkling_periodic_aux import layout_positions

        if candidate["parent_plan_sha256"] != original["plan_sha256"]:
            from scripts.inkling_fixed_span_development import fractional_tail

            assert candidate["prior_tail_plan_sha256"] == original["plan_sha256"]
            rule = candidate["repair_policy"]
            assert rule["keep_existing_tail"] is True
            original = fractional_tail(original, rule["numerator"], rule["denominator"])
        assert candidate["parent_plan_sha256"] == original["plan_sha256"]
    for job, trial in zip(original["items"], candidate["items"], strict=True):
        assert job["uid"] == trial["uid"] and job["generation"] == trial["generation"]
        ids = job["boundary"]["input_ids"]
        assert digest(ids) == job["boundary"]["input_ids_sha256"]
        if grid:
            h, n = job["boundary"]["native_head_tokens"], job["prefix_length"]
            pos = layout_positions(n, h, candidate.get("fixed_layout", "periodic8"))
            assert trial["original_input_ids_sha256"] == digest(ids) and trial["original_positions"] == pos
            assert trial["prefix_length"] == len(pos) and trial["original_prefix_length"] == n
            ids = [ids[i] for i in pos] + ids[n:]
        assert ids == trial["boundary"]["input_ids"] and digest(ids) == trial["boundary"]["input_ids_sha256"]


def stage(a):
    config = read(a.config)
    assert 1 <= len(config["cases"]) <= 32 and not a.output.exists()
    common = a.output / "small"
    common.mkdir(parents=True)
    rows = []
    existing = set()
    for i, c in enumerate(config["cases"]):
        case = a.output / f"case-{i:02}"
        p = read(Path(c["plan"]))
        pilot.check_plan(p)
        assert p["plan_sha256"] == c["plan_sha256"] and len(p["items"]) > 0
        save(case / "plan.json", p)
        name = c["name"]
        assert name not in existing and name == Path(name).name
        existing.add(name)
        if c["kind"] == "mapped":
            v = Path(c["variant"])
            m = read(v / "mapping.json")
            assert m["plan_sha256"] == p["plan_sha256"] and read(v / "plan.json") == p
            assert set(m["items"]) == {j["uid"] for j in p["items"]}
            receiver = Path(c["receiver"])
            for job in p["items"]:
                row = m["items"][job["uid"]]
                art = artifact_name({"inkling_artifact": row["artifact"]})
                for r in range(8):
                    pair = rank_paths(receiver, art, r)
                    receipt = read(pair[1])
                    assert (
                        receipt["rank"] == r
                        and receipt["world"] == 8
                        and receipt["prefix_length"] == job["prefix_length"]
                    )
                    assert receipt["prefix_sha256"] == digest(job["boundary"]["input_ids"][: job["prefix_length"]])
                    for src in pair:
                        dest = common / src.name
                        if dest.exists():
                            assert dest.samefile(src)
                        else:
                            os.link(src, dest)
            oracle = read(v / "variant.json")
            assert bool(oracle.get("oracle_only", False)) == c.get("oracle_only", False)
            if oracle.get("oracle_only"):
                assert oracle.get("deployable") is False
            for f in ("plan.json", "variant.json", "mapping.json"):
                save(case / name / f, read(v / f))
            save(case / "mapping-complete.json", dict(n=len(p["items"]), variants=[name]))
        else:
            assert c["kind"] in ("native-fixed-tail-only", "native-full")
        rows.append(
            dict(
                name=name,
                kind=c["kind"],
                root=case.name,
                plan_sha256=p["plan_sha256"],
                oracle_only=c.get("oracle_only", False),
                mapping_sha256=sha(case / name / "mapping.json") if c["kind"] == "mapped" else None,
            )
        )
    save(a.output / "queue.json", dict(cases=rows, config_sha256=sha(a.config), complete=True))


def run(a):
    q = read(a.output / "queue.json")
    plan = read(a.output / q["cases"][0]["root"] / "plan.json")
    common = a.output / "small"
    s = SimpleNamespace(
        arm="big",
        tp=8,
        batch_tokens=2048,
        gpu_memory_utilization=0.96,
        quality_batch=a.quality_batch,
        model=str(a.model),
        revision=a.revision,
        engine_config=a.engine_config,
        max_model_len=None,
    )
    assert time.time() < a.deadline
    engine = pilot.open_engine(s, common, plan)
    rows = []
    for c in q["cases"]:
        path = a.output / c["root"]
        p = read(path / "plan.json")
        assert p["plan_sha256"] == c["plan_sha256"]
        matched_evaluation(plan, p)
        out = path / "summary.json"
        if not out.exists():
            if a.deadline - time.time() < a.min_case_seconds:
                print("yielding before", c["name"], flush=True)
                break
            if c["kind"] in ("native-fixed-tail-only", "native-full"):
                native_tail(engine, p, out, a.revision, full=c["kind"] == "native-full", width=a.quality_batch)
            else:
                assert sha(path / c["name"] / "mapping.json") == c["mapping_sha256"]
                decode(
                    SimpleNamespace(
                        root=path,
                        receiver_root=common,
                        model=a.model,
                        revision=a.revision,
                        engine_config=a.engine_config,
                        followup_root=None,
                        quality_batch=a.quality_batch,
                    ),
                    engine,
                )
        o = read(out)
        assert o["complete"] and len(o["rows"]) == len(p["items"])
        if c["oracle_only"]:
            o.update(oracle_only=True, deployable=False)
            for row in o["rows"]:
                row.update(oracle_only=True, deployable=False)
            save(out, o)
        rows.append(
            dict(
                name=c["name"],
                oracle_only=c["oracle_only"],
                scores=[r["scoring"]["score"] for r in o["rows"]],
                summary_sha256=sha(out),
            )
        )
        save(a.output / "progress.json", dict(rows=rows, complete=len(rows) == len(q["cases"])))
        print(c["name"], rows[-1]["scores"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("stage", "run"))
    for name in ("config", "model", "engine-config", "output"):
        p.add_argument("--" + name, type=Path, required=name == "output")
    p.add_argument("--revision")
    p.add_argument("--quality-batch", type=int, choices=(4, 8), default=4)
    p.add_argument("--deadline", type=float)
    p.add_argument("--min-case-seconds", type=int, default=160)
    a = p.parse_args()
    (stage if a.action == "stage" else run)(a)
