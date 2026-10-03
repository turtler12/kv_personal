"""Reproduce the completed-experiment status figure without loading any models."""
from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from statistics import median

os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/kv-status-matplotlib")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
MESH = ROOT / "results/four-model-communication-20260926"
ALIGN = ROOT / "results/cache-alignment-optimization-20260928"
LENGTH = ROOT / "results/cross-family-20260925/mps-length-sweep-v1"
now = datetime.now(timezone.utc)
OUT = ROOT / "results" / f"research-status-{now:%Y%m%dT%H%M%SZ}"
OUT.mkdir(exist_ok=False)
sources = {}


def load(path, jsonl=False, expected=None):
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if expected:
        assert digest == expected, path
    sources[str(path.relative_to(ROOT))] = {"sha256": digest, "bytes": len(data)}
    return [json.loads(line) for line in data.splitlines()] if jsonl else json.loads(data)


screen = load(
    MESH / "multiquery-memory4-screen-progress-through-step06144.json",
    expected="9b1a47d21b5b1f666bb3373c8c021afa435a3488b31c0a47751cf952c489aedb",
)
review = load(
    ALIGN / "benchmark-independent-review-v1.json",
    expected="05bcbe4d7a96a6909a222f76000ecb80158cd4325455d0f89913541c6c0ce44e",
)
raw = load(
    ALIGN / "mps-v1/raw-rows.jsonl", jsonl=True,
    expected="21db9626b13a34cfc3e3cd99c8e6ae9eafbafcf13512801b53591f3e9b866918",
)
length = load(LENGTH / "length-sweep-rows.jsonl", jsonl=True)
assert not review["audit_errors"] and not review["benchmark_passed"]
assert screen["run_complete"] and not screen["eligible_promotion_steps"]
evaluations = screen["evaluations"]
assert [x["step"] for x in evaluations] == [0, 1536, 3072, 4608, 6144]
assert all(not x["joint_development_screen_passed"] for x in evaluations)

indexed = {(x["case_id"], x["control"], x["arm"]): x for x in raw}
assert len(raw) == len(indexed) == 10240
speed = []
for bucket in [256, 512, 1024]:
    rows = [x for x in raw if x["bucket"] == bucket and x["control"] == "mapped"
            and x["arm"] == "sparse-overlap-cold"]
    assert len(rows) == 16
    ratios = [x["pipeline_ms"] / indexed[(x["case_id"], "mapped", "dense-sequential-cold")]["pipeline_ms"] for x in rows]
    ratio = median(ratios)
    assert abs(ratio - review["speed"][str(bucket)]["median_paired_ratio"]) < 1e-12
    speed.append({"bucket": bucket, "paired_ratios": ratios, "median_ratio": ratio,
                  "median_latency_reduction_percent": 100 * (1 - ratio), "n": 16})

accuracy = []
for bucket in [90, 256, 512, 1024]:
    hist = {arm: [x for x in length if x["bucket_target_tokens"] == bucket and x["arm"] == arm]
            for arm in ["native", "mapped"]}
    current = {arm: [x for x in raw if x["bucket"] == bucket and x["control"] == "mapped" and x["arm"] == arm]
               for arm in ["dense-sequential-cold", "sparse-overlap-cold"]}
    assert all(len(v) == 16 for v in [*hist.values(), *current.values()])
    correct = {arm: sum(x["correct_original"] and x["terminated_with_eos"] for x in v) for arm, v in hist.items()}
    for arm, rows in current.items():
        assert sum(x["correct_original"] and x["eos"] for x in rows) == correct["mapped"]
        for x in rows:
            prior = next(y for y in hist["mapped"] if y["case_id"] == x["case_id"])
            assert x["generated_ids"] == prior["generated_tokens"] and x["eos"] == prior["terminated_with_eos"]
    assert correct == {"native": 16, "mapped": 16 if bucket == 90 else 11}
    accuracy.append({"bucket": bucket, "n": 16, **correct})

diag = MESH / "counterfactual-logit-diagnostic/mps-v2"
diag_raw = (diag / "recipient/raw-rows.jsonl").read_bytes()
diag_raw = diag_raw[:diag_raw.rfind(b"\n") + 1]
progress = {"observed_at_utc": now.isoformat(), "completed_rows": len(diag_raw.splitlines()),
            "expected_rows": 384, "complete_case_evidence": len(list((diag / "recipient/case-evidence").glob("*.json"))),
            "raw_prefix_bytes": len(diag_raw), "raw_prefix_sha256": hashlib.sha256(diag_raw).hexdigest(),
            "DONE": (diag / "DONE.json").exists(), "FAILED": (diag / "FAILED.json").exists(),
            "exit_record_exists": (diag.parent / "mps-v2-exit.json").exists(), "quality_scored": False}
data = {"generated_utc": now.isoformat(), "sources": sources, "qualified_paths": 0,
        "required_paths": 48, "speed": speed, "length_accuracy": accuracy,
        "mesh_development": evaluations, "thresholds": screen["thresholds"],
        "diagnostic_progress_only": progress,
        "limitations": ["Different experiments occupy different panels; their percentages are not interchangeable.",
                        "Speed compares optimized transfer with prior transfer, not native Qwen.",
                        "Sixteen length probes per bucket repeat eight fixed facts; this is not broad quality certification.",
                        "All mesh development checkpoints failed the joint screen.",
                        "Completed benchmark preserved outputs but failed216numerical comparisons and two speed gates."]}
(OUT / "source-data.json").write_text(json.dumps(data, indent=2) + "\n")

INK, BLUE, ORANGE, TEAL, GREY = "#182B3B", "#27649A", "#CE7226", "#177A78", "#667580"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12, "axes.labelcolor": INK,
                     "text.color": INK, "xtick.color": GREY, "ytick.color": GREY,
                     "axes.edgecolor": "#BDC8D0", "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titleweight": "bold"})
fig, axes = plt.subplots(2, 2, figsize=(15.8, 11.2))
fig.patch.set_facecolor("white")
fig.subplots_adjust(left=.072, right=.97, top=.815, bottom=.19, wspace=.23, hspace=.72)
fig.text(.055, .954, "Faster at long prefixes; quality gap remains", fontsize=25, weight="bold")
fig.text(.055, .912, "Completed experiments only  |  0 / 48 communication paths qualified", fontsize=15, color=GREY)

for ax in axes.flat:
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#E3E9ED", linewidth=.8)

ax = axes[0, 0]
ax.set_title("A  TinyLlama → Qwen: optimization speed", loc="left", pad=18, fontsize=15)
values = [x["median_latency_reduction_percent"] for x in speed]
ax.bar(range(3), values, width=.48, color=[TEAL, ORANGE, TEAL], zorder=3)
ax.axhline(0, color=GREY, linewidth=1)
ax.axhline(5, color=GREY, linestyle=(0, (4, 3)), linewidth=1.2)
ax.text(1.1, 5.5, ">5% gate", fontsize=10.5, ha="center", color=GREY)
for i, value in enumerate(values):
    label = f"{abs(value):.1f}%\n{'less time' if value > 0 else 'more time'}"
    ax.text(i, max(value + 1, 7) if value >= 0 else value - 1, label, ha="center", va="bottom" if value >= 0 else "top", fontsize=12, weight="bold")
ax.set(xticks=range(3), xticklabels=["256", "512", "1,024"], ylim=(-6, 22), ylabel="Latency reduction vs prior transfer (%)", xlabel="Target prefix length bucket (tokens)")
ax.text(0, -.29, "Resident first-logit pipeline; 16 paired runs/bucket.\nOnly 1,024 passes speed; numerical checks still fail.", transform=ax.transAxes, fontsize=10.5, color=GREY, va="top")

ax = axes[0, 1]
ax.set_title("B  TinyLlama → Qwen: answer accuracy", loc="left", pad=18, fontsize=15)
ax.plot(range(4), [100] * 4, "o-", color=BLUE, lw=2.5, label="Native Qwen")
ax.plot(range(4), [x["mapped"] / 16 * 100 for x in accuracy], "o-", color=ORANGE, lw=2.5, label="Transferred KV, before = after")
ax.text(3, 63, "11/16 = 68.8%", ha="right", color=ORANGE, weight="bold", fontsize=12)
ax.set(xticks=range(4), xticklabels=["90", "256", "512", "1,024"], ylim=(0, 108), ylabel="Exact answer + EOS (%)", xlabel="Target prefix length bucket (tokens)")
ax.legend(loc="lower left", frameon=False, fontsize=10.5)
ax.text(0, -.29, "16 probes/bucket, repeating 8 fixed facts; frozen translator.\nOptimization preserved outputs; it did not recover accuracy.", transform=ax.transAxes, fontsize=10.5, color=GREY, va="top")

steps = [x["step"] for x in evaluations]
ax = axes[1, 0]
ax.set_title("C  Qwen → Phi: factual-answer quality", loc="left", pad=18, fontsize=15)
ax.plot(steps, [x["native_correct"] / 128 * 100 for x in evaluations], "o-", color=BLUE, lw=2.5, label="Native Phi")
mapped = [x["mapped_correct"] / 128 * 100 for x in evaluations]
ax.plot(steps, mapped, "o-", color=ORANGE, lw=2.5, label="Transferred Qwen KV")
for x, y, count in zip(steps, mapped, [e["mapped_correct"] for e in evaluations]):
    ax.annotate(f"{count}/128", (x, y), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=10, color=ORANGE)
ax.text(6144, 88, "122/128 = 95.3%", ha="right", color=BLUE, fontsize=11)
ax.set(xticks=steps, xticklabels=["0", "1,536", "3,072", "4,608", "6,144"], ylim=(0, 108), ylabel="Exact answer + EOS (%)", xlabel="Completed training updates")
ax.legend(loc="center left", frameon=False, fontsize=10.5)
ax.text(0, -.29, "128 development questions, same panel at every checkpoint.\nBest: 21/128 (16.4%). Every joint quality screen failed.", transform=ax.transAxes, fontsize=10.5, color=GREY, va="top")

ax = axes[1, 1]
ax.set_title("D  Qwen → Phi: natural-text prediction", loc="left", pad=18, fontsize=15)
nll = [x["mean_nll_delta"] for x in evaluations]
ax.plot(steps, nll, "o-", color=ORANGE, lw=2.5, label="Transferred minus native NLL")
threshold = screen["thresholds"]["mean_nll_delta_maximum"]
ax.axhline(threshold, color=GREY, linestyle=(0, (4, 3)), linewidth=1.2, label=f"Development gate ≤{threshold:.3f}")
ax.axhline(0, color=BLUE, linewidth=1.2)
ax.text(6144, .035, "Native parity", ha="right", color=BLUE, fontsize=10)
ax.annotate(f"{nll[0]:.3f}", (0, nll[0]), xytext=(5, 10), textcoords="offset points", fontsize=11, color=ORANGE)
ax.annotate(f"{nll[-1]:.3f}", (6144, nll[-1]), xytext=(-4, 12), textcoords="offset points", ha="right", fontsize=11, color=ORANGE)
ax.set(xticks=steps, xticklabels=["0", "1,536", "3,072", "4,608", "6,144"], ylim=(-.05, 1.5), ylabel="Mean excess NLL (nats/token; lower is better)", xlabel="Completed training updates")
ax.legend(loc="upper right", frameon=False, fontsize=10)
ax.text(0, -.29, "256 natural documents; evaluation loss, not training loss.\nThis criterion improved; factual-answer quality did not pass.", transform=ax.transAxes, fontsize=10.5, color=GREY, va="top")

fig.text(.055, .055, "Next: finish Qwen→Phi source-sensitivity diagnostic, then test the reviewed alignment-kernel candidate.", fontsize=11, color=INK)
fig.text(.055, .027, f"Sources: completed alignment mps-v1 + frozen length sweep; memory4 development screens. Snapshot {now:%Y-%m-%d %H:%M UTC}.", fontsize=9.5, color=GREY)
for ext in ["png", "pdf"]:
    fig.savefig(OUT / f"research-status.{ext}", dpi=180, facecolor="white")
plt.close(fig)
print(json.dumps({"output": str(OUT), "PNG": str(OUT / "research-status.png"),
                  "PDF": str(OUT / "research-status.pdf"), "progress_only": progress}, indent=2))
