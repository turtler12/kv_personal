"""Compare real Phi3 fp16 online targets with the archived capture workflow."""
import json
from pathlib import Path

import torch

from router.research.real_kv_transfer.mesh_campaign import (
    ModelRuntime, exact_answer_ids, initialize_runtime, online_target_supervision,
    write_json,
)

out = Path(__file__).resolve().parent
manifest = json.loads((out / "candidate-v3-frozen-local.json").read_text())
cases = json.loads((out / "data-v1/train.json").read_text())
chosen = [next(c for c in cases if "continuation" not in c),
          next(c for c in cases if "continuation" in c)]
capture_root = out / "mps-capture-phi3-train-v1"
index = {r["case_id"]: r for r in json.loads((capture_root / "index.json").read_text())}
initialize_runtime("mps", .3)
runtime = ModelRuntime(manifest, "phi3", "mps", "float16", "eager")
rows = []
for case in chosen:
    rendered = runtime.render(case)
    natural = "continuation" in case
    labels = rendered["continuation_ids"][1:] if natural else exact_answer_ids(runtime, rendered, case["answer"])
    suffix = rendered["continuation_ids"][:-1] if natural else rendered["suffix_ids"] + labels[:-1]
    teacher, content = online_target_supervision(runtime, rendered, suffix, labels)
    trace = runtime.trace.copy()
    with torch.no_grad():
        legacy_teacher = runtime.model(input_ids=runtime.ids(rendered["prefix_ids"] + suffix),
                                       use_cache=False, logits_to_keep=len(labels)).logits.float()
    legacy_content = torch.load(capture_root / index[case["id"]]["file"], weights_only=True)["content"].to("mps").float()
    content_diff = content - legacy_content
    logit_diff = teacher - legacy_teacher
    row = {"case_id": case["id"], "category": "natural" if natural else case["category"],
           "prefix_tokens": len(rendered["prefix_ids"]), "scored_labels": len(labels),
           "teacher_forward_calls": len(trace), "teacher_trace": trace,
           "content_max_abs_diff": float(content_diff.abs().max()),
           "content_relative_rmse": float(content_diff.square().mean().sqrt() / legacy_content.square().mean().sqrt()),
           "teacher_max_abs_diff": float(logit_diff.abs().max()),
           "teacher_mean_abs_diff": float(logit_diff.abs().mean())}
    assert len(trace) == 1 and trace[0]["purpose"] == "training_supervision"
    assert row["content_relative_rmse"] < .001, row
    assert torch.allclose(teacher, legacy_teacher, rtol=.001, atol=.001), row
    rows.append(row)
    print(json.dumps(row), flush=True)
    del teacher, content, legacy_teacher, legacy_content, content_diff, logit_diff
    torch.mps.empty_cache()
write_json(out / "online-supervision-mps-equivalence.json", {
    "passed": True, "quality_certified": False, "scope": "two real Phi3 fp16 development fixtures",
    "rows": rows,
})
