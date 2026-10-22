"""Key snapshot of one checkout (run from its root; lily vs the merge, then diff): every key a config change could
move, for every model / pair / pipeline the checkout has.

* answers_key per model (fixed dummy prompt sha / cap / stop ids, hf backend) + ModelSpec.identity();
* result_key per pair x eval x arm (native source / receiver, qonly receiver, mapped with a dummy map ref);
* every configs/pipelines/*.toml DAG (``kvt.pipeline.dag.nodes``, planned for 4 x H200): each step's out + digest.

Usage: python key_snapshot.py OUT.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import kvt
from kvt.config import keys as K
from kvt.config import load as L
from kvt.config.keys import h16
from kvt.config.schema import BackendId
from kvt.evals.base import ArmId
from kvt.evals.benches import bench as get_bench
from kvt.models.placement import Gpus
from kvt.pipeline.dag import load_context, nodes

ROOT = Path(kvt.__file__).resolve().parents[1]
models, rules, reg = L.load_models(), L.load_globals(), L.load_evals()
hf = BackendId(kind="hf")


def rkey(spec, arm: ArmId) -> str:
    return K.result_key(spec=spec, bench_version=get_bench(spec.bench).version, items="eval",
                        arm=K.arm_fields(arm, models), sampling=models[arm.model].sampling, rules=rules)


out: dict[str, dict] = {"identity": {}, "answers": {}, "results": {}, "dags": {}}
for name, m in sorted(models.items()):
    out["identity"][name] = h16(m.identity())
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
for p in sorted((ROOT / "configs" / "pipelines").glob("*.toml")):
    try:
        dag = nodes(load_context(p, gpus=Gpus.parse("4x141")))
        out["dags"][p.stem] = {str(k): [n.spec.out, n.digest] for k, n in dag.steps.items()}
    except Exception as e:   # noqa: BLE001
        out["dags"][p.stem] = {"ERROR": f"{type(e).__name__}: {e}"}
Path(sys.argv[1]).write_text(json.dumps(out, indent=1, sort_keys=True))
print({k: len(v) for k, v in out.items()}, {k: len(v) for k, v in out["dags"].items()})
