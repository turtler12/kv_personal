"""Make the branch-era Qwen3.5 screen6 results readable by the merged (lily) code: COPY each result RowLog (+ shards
+ score RowLogs) that configs/pipelines/qwen3.5.toml's pair plot reads from the branch root (DECODE, eval ids
``arc`` / ``quality_off`` / ...) to its merged-code path ``results/<eval@think>/<arm_seg>/<result_key>.jsonl`` under
KVT_HOT (the MERGE root). The originals are only read.

Each copy is refused unless the branch header's keyed payload (protocol, arm fields, globals, bench + version, item
set) equals what the merged code hashes for that (eval, arm): only the eval id may differ (the dataset x think rename),
so the copy's key is the key the merged code would have written for the same rows. Rows are byte-identical; the
header gets the new ``result_key`` / ``eval_id`` and a ``notes`` line naming the original (the plot JSON carries it).

Also checks the map run keys: the merged code's ``fit_inputs(...).run_key`` of every Qwen3.5 recipe vs the branch's.

    python scratchpads/qwen35/merge/rekey_results.py --old /root/kvt-q35/DECODE [--dry]
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

OLD_ID = {"arc@off": "arc", "math500@off": "math500", "zebralogic@on": "zebralogic", "quality@off": "quality_off",
          "longbench2@off": "longbench2_off", "deveval@off": "deveval"}
BRANCH_RUN_KEYS = {"sup1k_s1_nu2": "39aa08c0bb4c5ba7", "sup1k_s2": "2cee080e56b9482b",
                   "sup1k_s2_nu3": "f70a54dc9b47a00f", "sup1k_s2_lr1e3": "5293914b42207f58"}
PIPE = Path(__file__).resolve().parents[3] / "configs" / "pipelines" / "qwen3.5.toml"
PLOT = "qwen3.5-0.8b_qwen3.5-4b"


def first_line(path: Path) -> tuple[dict, bytes]:
    raw = path.read_bytes()
    head, _, rest = raw.partition(b"\n")
    return json.loads(head), rest


def write_with_header(src: Path, dst: Path, edit: dict) -> None:
    head, rest = first_line(src)
    h = head["header"]
    h.update({k: v for k, v in edit.items() if k != "notes"})
    if "notes" in edit:
        h["notes"] = [*(h.get("notes") or []), *edit["notes"]]
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp")
    tmp.write_bytes(json.dumps(head, separators=(",", ":")).encode() + b"\n" + rest)
    tmp.rename(dst)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--old", required=True, help="branch-era KVT_HOT root holding results/<old eval id>/...")
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    old_root = Path(a.old)

    from kvt import paths
    from kvt.analysis.plot import PairArtifacts, _arm_specs, job_evals, merged_job
    from kvt.analysis.results import result_base
    from kvt.config.keys import arm_fields, plain, result_globals
    from kvt.evals.arms import ArtifactRef
    from kvt.evals.benches import bench
    from kvt.fit import fit_inputs, map_ref
    from kvt.pipeline.dag import load_context

    ctx = load_context(PIPE)
    pair = next(iter(ctx.pairs.values()))
    print("map run keys (merged code vs branch):")
    for name, want in BRANCH_RUN_KEYS.items():
        sub = load_context(PIPE)
        from kvt.config.load import load_pair

        sub.pairs[pair.name] = load_pair(pair.name, maps=(name,))
        got = fit_inputs(sub, pair.name, name).run_key
        print(f"  {name:16s} {got} branch {want} {'SAME' if got == want else 'DIFFERENT'}")
    run_key = fit_inputs(ctx, pair.name, "sup1k_s2").run_key
    ref = map_ref(pair, run_key)
    assert ref is not None, f"map {run_key} not under {paths.hot('maps')}"
    print("sup1k_s2 artifact:", ref)

    cfg = next(p for p in ctx.pipeline.plots if p.name == PLOT)
    jobs, job = merged_job(ctx.pipeline, pair.name)
    inp = type("I", (), {"artifacts": {pair.name: PairArtifacts(maps={"sup1k_s2": ArtifactRef(*ref)})}})()
    rows = []
    for eid, _n in job_evals(jobs, ctx.evals):
        spec = ctx.evals.evals[eid]
        specs, _ = _arm_specs([(pair, job)], spec, cfg, inp, ctx.evals, ctx.endpoints, ctx.models)
        for s in specs:
            arm = s.arm
            new = result_base(spec, arm, models=ctx.models, rules=ctx.rules, bench_version=bench(spec.bench).version)
            oid = OLD_ID[eid]
            want = {"protocol": plain(spec.protocol()), "arm": plain(arm_fields(arm, ctx.models)),
                    "globals": plain(ctx.rules.part(*result_globals(spec), sampling=ctx.models[arm.model].sampling)),
                    "bench": spec.bench, "bench_version": bench(spec.bench).version, "items": "eval"}
            # the branch file of this arm: same segment, header payload equal to ``want`` (several keys per segment:
            # earlier maps / samplings; exactly one must match)
            cands = sorted((old_root / "results" / oid / arm.path_segment()).glob("*.jsonl"))
            hits = []
            for c in cands:
                if ".shard" in c.name:
                    continue
                h = first_line(c)[0]["header"]
                if all(json.loads(json.dumps(h.get(k), sort_keys=True)) == json.loads(json.dumps(v, sort_keys=True))
                       for k, v in want.items()):
                    hits.append(c)
            if not hits and arm.kind == "qonly":
                print(f"  {eid:15s} {s.key:28s} no branch rows (never run on the branch): left pending")
                rows.append({"eval": eid, "arm": s.key, "old": None, "new": str(new), "rows": 0})
                continue
            if len(hits) != 1:
                diffs = {c.name: [k for k, v in want.items() if json.loads(json.dumps(first_line(c)[0]["header"]
                                  .get(k), sort_keys=True)) != json.loads(json.dumps(v, sort_keys=True))]
                         for c in cands if ".shard" not in c.name}
                raise SystemExit(f"{eid} {s.key}: {len(hits)} branch files with the merged payload; per file the "
                                 f"differing fields: {diffs}")
            old = hits[0]
            old_key = old.name.removesuffix(".jsonl")
            note = f"rekeyed copy of {old} (branch qwen35-mapper, eval id {oid!r}, key {old_key}); rows unchanged"
            n_rows = len(first_line(old)[1].splitlines())
            rows.append({"eval": eid, "arm": s.key, "old": str(old), "new": str(new), "rows": n_rows})
            print(f"  {eid:15s} {s.key:28s} {old_key} -> {new.name.removesuffix('.jsonl')}  ({n_rows} rows)")
            if a.dry:
                continue
            if new.exists():
                raise SystemExit(f"{new} exists: refusing to overwrite")
            write_with_header(old, new, {"result_key": new.name.removesuffix(".jsonl"), "eval_id": eid,
                                         "notes": [note]})
            for sh in sorted(old.parent.glob(f"{old_key}.shard*.jsonl")):
                write_with_header(sh, new.with_name(sh.name.replace(old_key, new.name.removesuffix(".jsonl"))),
                                  {"result_key": new.name.removesuffix(".jsonl"), "eval_id": eid, "notes": [note]})
            sdir = old.with_name(f"{old_key}.scores")
            if sdir.is_dir():
                ndir = new.with_name(f"{new.name.removesuffix('.jsonl')}.scores")
                for f in sorted(sdir.iterdir()):
                    write_with_header(f, ndir / f.name, {"result_key": new.name.removesuffix(".jsonl")})
            shutil.copystat(old, new)
    out = paths.hot("rekey_manifest.json")
    if not a.dry:
        out.write_text(json.dumps(rows, indent=1))
        print("manifest", out)


if __name__ == "__main__":
    main()
