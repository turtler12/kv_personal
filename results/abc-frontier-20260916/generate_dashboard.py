#!/usr/bin/env python3
"""Generate the A/B/C evidence dashboard from retained campaign numbers."""
from pathlib import Path
import matplotlib.pyplot as plt

OUT = Path(__file__).with_name("abc-evidence-dashboard.svg")
plt.style.use("dark_background")
fig, axes = plt.subplots(1, 3, figsize=(16, 5.2))
fig.patch.set_facecolor("#0b0b0b")

# A: short-task target repair proxy and exact hidden-anchor oracle.
ax = axes[0]
repair_pct = [25, 50, 75, 90]
quality_retained = [83.3, 92.7, 95.8, 98.9]
ax.plot(repair_pct, quality_retained, "o-", lw=2.5, color="#ffb000", label="4B→32B task accuracy")
layer_cost = [33.3, 50.0, 66.7]
kl_recovery = [49.2, 69.8, 89.1]
ax.plot(layer_cost, kl_recovery, "s-", lw=2.5, color="#55c2ff", label="1.7B→4B KL recovery")
ax.axhline(100, color="#777", ls="--", lw=1)
ax.set(xlabel="Target correction work (%)", ylabel="Behavior recovered / retained (%)", title="A. Correction frontier")
ax.set_xlim(0, 100); ax.set_ylim(40, 103)
ax.legend(fontsize=8, loc="lower right")
ax.text(2, 42, "8B→32B exact output: 0%\nfor all partial repairs tested", color="#ff6b6b", fontsize=8)

# B: only the observed 8K points; do not imply a sweep.
ax = axes[1]
labels = ["8B→32B\ndirect", "8B→32B\nrepair-256", "4B→32B\napprox B2"]
total = [1763.55 / 1997.21, 0.851, 1.177]
ttft = [2.52, 2.089, 2.636]
x = range(len(labels))
ax.bar([i - .18 for i in x], total, width=.36, color="#ffb000", label="E2E speedup")
ax.bar([i + .18 for i in x], ttft, width=.36, color="#55c2ff", label="TTFT speedup")
ax.axhline(1, color="white", lw=1)
ax.set_xticks(list(x), labels)
ax.set(ylabel="Native / transfer speed", title="B. Existing evidence is 8K only")
ax.set_ylim(0, 3)
ax.legend(fontsize=8)
ax.text(.02, .96, "No matched 4K→128K curve yet", transform=ax.transAxes, va="top", color="#ff6b6b", fontsize=9)

# C: customer utility ratios for Ultravox 70B→8B.
ax = axes[2]
refs = ["vs native 70B", "vs native 8B"]
task_s = [3.373, 1.012]
quality_dollar = [3.373, .506]
x = range(2)
ax.bar([i - .18 for i in x], task_s, width=.36, color="#55c2ff", label="accuracy-weighted tasks/s")
ax.bar([i + .18 for i in x], quality_dollar, width=.36, color="#9be564", label="accuracy / $")
ax.axhline(1, color="white", lw=1)
ax.set_xticks(list(x), refs)
ax.set(ylabel="Transfer / baseline", title="C. Ultravox 70B→8B customer utility")
ax.set_ylim(0, 3.8)
ax.legend(fontsize=8)
for i, v in enumerate(task_s): ax.text(i-.18, v+.06, f"{v:.2f}×", ha="center", fontsize=8)
for i, v in enumerate(quality_dollar): ax.text(i+.18, v+.06, f"{v:.2f}×", ha="center", fontsize=8)

for ax in axes:
    ax.grid(axis="y", alpha=.18)
    ax.set_facecolor("#111")
fig.suptitle("Cross-model KV-cache transfer: what A/B/C currently say", fontsize=16, fontweight="bold")
fig.tight_layout(rect=[0, 0, 1, .93])
fig.savefig(OUT, bbox_inches="tight")
print(OUT)
