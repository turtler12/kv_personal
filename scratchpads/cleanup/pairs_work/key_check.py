"""PAIRS: the new code's own result key for a few real ladder arms (vs the converter's dry-run targets)."""
from kvt.config.keys import arm_fields, result_key
from kvt.config.load import load_evals, load_globals, load_models
from kvt.config.schema import BackendId
from kvt.evals.base import ArmId
from kvt.evals.benches import bench

reg, rules, models = load_evals(), load_globals(), load_models()
for eid, model in (("zebralogic@on", "qwen3-8b"), ("arc@off", "qwen3-8b"), ("quality@traces", "qwen3-8b")):
    spec = reg.evals[eid]
    arm = ArmId(kind="native", label=f"native:{model}", model=model, backend=BackendId(kind="hf"))
    items = "task_train" if spec.mode == "traces" else "eval"
    print(eid, model, items, result_key(spec=spec, bench_version=bench(spec.bench).version, items=items,
                                        arm=arm_fields(arm, models), rules=rules))
