"""Snapshot of every key the sampling profile enters (run before and after moving sampling into ModelSpec; diff).

* answers_key per model (fixed dummy prompt sha / cap / stop ids, hf backend);
* result_key per pair x eval x arm (native source / receiver, qonly receiver, mapped with a dummy map digest);
* the DAG of every configs/pipelines/*.toml (``nodes``: every step's out + digest);
* the ladder screen's stored native result keys (scratchpads/qwen35/sampling/ladder_native_keys.json) recomputed.

Usage: python key_snapshot.py OUT.json
"""

from __future__ import annotations

import inspect
import json
import sys
from pathlib import Path

from kvt.config import keys as K
from kvt.config import load as L
from kvt.config.schema import BackendId
from kvt.evals.base import ArmId
from kvt.evals.benches import bench as get_bench

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
models = L.load_models()
rules = L.load_globals()
reg = L.load_evals()
hf = BackendId(kind="hf")
NEW = "sampling" in inspect.signature(K.result_key).parameters


def rkey(spec, arm: ArmId) -> str:
    kw = {"sampling": models[arm.model].sampling} if NEW else {}
    return K.result_key(spec=spec, bench_version=get_bench(spec.bench).version, items="eval",
                        arm=K.arm_fields(arm, models), rules=rules, **kw)


out: dict[str, object] = {"answers": {}, "results": {}, "dags": {}, "ladder": {}}
for name, m in sorted(models.items()):
    out["answers"][name] = K.answers_key(receiver=m, prompt_sha="0123456789abcdef", cap=8192,
                                         thinking_rule=m.thinking, stop_ids=(1, 2), seed_rule={"fn": "item_seed"},
                                         index_rule="prompt_order", backend=hf.identity(), rules=rules)

for p in sorted((ROOT / "configs" / "pairs").glob("*.toml")):
    pair = L.load_pair(p.stem)
    src, rcv = pair.source, pair.receiver
    arms = {"native:source": ArmId(kind="native", label="native:source", model=src, backend=hf),
            "native:receiver": ArmId(kind="native", label="native:receiver", model=rcv, backend=hf),
            "qonly:receiver": ArmId(kind="qonly", label="qonly:receiver", model=rcv, backend=hf),
            "map:x": ArmId(kind="mapped", label="map:x", model=rcv, backend=hf, source=src, pair=pair.name,
                           map_digest="d" * 16, map_dtype="bf16", map_run_key="r" * 16)}
    for eid, spec in sorted(reg.evals.items()):
        if spec.mode == "traces":
            continue
        try:
            get_bench(spec.bench)
        except Exception:   # noqa: BLE001
            continue
        for a, arm in arms.items():
            out["results"][f"{pair.name}|{eid}|{a}"] = rkey(spec, arm)

from kvt.pipeline.dag import load_context, nodes   # noqa: E402

for p in sorted((ROOT / "configs" / "pipelines").glob("*.toml")):
    try:
        dag = nodes(load_context(p))
        out["dags"][p.stem] = {str(k): [n.spec.out, n.digest] for k, n in dag.steps.items()}
    except Exception as e:   # noqa: BLE001
        out["dags"][p.stem] = f"ERROR {type(e).__name__}: {e}"

for row in json.loads((HERE / "ladder_native_keys.json").read_text()):
    arm_model = row["arm"].split(":", 1)[1]
    model = arm_model if arm_model in models else row["model"]
    arm = ArmId(kind="native", label=row["arm"], model=model, backend=hf)
    got = rkey(reg.evals[row["eval"]], arm)
    out["ladder"][f"{model}|{row['eval']}"] = {"stored": row["key"], "computed": got, "match": got == row["key"]}

Path(sys.argv[1]).write_text(json.dumps(out, indent=1, sort_keys=True))
lad = out["ladder"].values()
print(f"answers {len(out['answers'])}, results {len(out['results'])}, dags "
      f"{ {k: (len(v) if isinstance(v, dict) else v) for k, v in out['dags'].items()} }, ladder match "
      f"{sum(r['match'] for r in lad)}/{len(lad)}")
