"""Copy M's ZebraLogic task traces (kvt.reason native result files of zebralogic_task_{train,val}, seed 0, max_new 1088)
into /root/rs/answers/<M>/task-zebralogic/ (byte-identical) + manifest.json; publish with sync_ws.sh-style copy."""
import datetime, hashlib, json, shutil, sys
from pathlib import Path
sys.path.insert(0, "/opt/kv_cache")
from kvt.registry import resolve
from kvt.task_stage2 import trace_file
M = sys.argv[1]
out = Path(f"/root/rs/answers/{M}/task-zebralogic"); out.mkdir(parents=True, exist_ok=True)
files = []
for split, n in (("train", 465), ("val", 52)):
    p = trace_file("zebralogic", split, M, 1024)
    lines = p.read_text().splitlines()
    head = json.loads(lines[0]); rows = [json.loads(l) for l in lines[1:] if l.strip()]
    dst = out / f"zebralogic_task_{split}__{p.name}"
    shutil.copyfile(p, dst)
    files.append({"name": dst.name, "source": str(p), "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
                  "split": split, "rows": len(rows), "expected_items": n, "settings": head.get("settings"),
                  "looped": sum(bool(r.get("looped")) for r in rows), "finished": sum(bool(r.get("finished")) for r in rows)})
pin = resolve(M)
man = {"model": M, "model_id": pin.model_id, "model_rev": pin.revision, "bench": "zebralogic (kvt.taskdata task file, train 465 / val 52)",
       "purpose": "stage-2 targets of the 1013 ZebraLogic task-KVLingo recipe (rc-d20f4e599ee7) with decode = " + M,
       "generation": "python -m kvt.reason --bench zebralogic_task_<split> --prefill 1.7B --decode " + M +
                     " --arms B --max-new 1088 --alloc-new 4096 --seed 0 --batch 32 (thinking on, kvt.reason.SAMPLING, per-item seeds)",
       "files": files, "created_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
(out / "manifest.json").write_text(json.dumps(man, indent=1))
print(json.dumps([{k: f[k] for k in ("name", "rows", "looped", "finished")} for f in files]))
