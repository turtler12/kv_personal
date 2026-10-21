"""Q35-S2RUN: stage-2 curve of map sup1k_s2 (step vs held-out KL, train loss at the same checks) from the fit log
($KVT_HOT/s2fit.log) -> <out>.png + <out>.json. Usage: s2_plot.py <log> <out_prefix>"""
import json, re, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

log, out = sys.argv[1], sys.argv[2]
pat = re.compile(r"stage 2 step (\d+)/\d+: train loss ([\d.naif]+), held-out KL ([\d.naif]+) .*?, ([\d.]+)s/step")
s0 = re.compile(r"stage 2 step 0 \(untrained\) held-out KL ([\d.]+)")
steps, kl, tr = [], [], []
for line in open(log, errors="replace").read().replace("\r", "\n").splitlines():
    if m := s0.search(line):
        steps, kl, tr = [0], [float(m[1])], [None]
    elif m := pat.search(line):
        steps.append(int(m[1])); tr.append(float(m[2])); kl.append(float(m[3]))
best = min(range(len(kl)), key=kl.__getitem__)
json.dump({"steps": steps, "heldout_kl": kl, "train_loss": tr, "best_step": steps[best], "best_kl": kl[best]},
          open(out + ".json", "w"), indent=1)
fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=150)
blue, orange, ink, muted = "#2a78d6", "#eb6834", "#1f1f1e", "#6b6a63"
ax.plot(steps, kl, color=blue, lw=2, marker="o", ms=3, label="held-out KL (100 examples)")
ax.plot(steps[1:], tr[1:], color=orange, lw=1.2, alpha=0.8, label="train loss (step batch, 8 examples)")
ax.axhspan(0.10, 0.13, color="#9a9890", alpha=0.15, lw=0, label="Qwen3 ladder best held-out KL .10-.13 (context)")
ax.plot([steps[best]], [kl[best]], marker="o", ms=8, mfc="none", mec=ink, mew=1.5)
ax.annotate(f"best {kl[best]:.4f} @ step {steps[best]}", (steps[best], kl[best]), xytext=(-40, 22),
            textcoords="offset points", color=ink, fontsize=9)
ax.set_xlabel("step (eff_batch 8, lr 3e-4 constant)", color=muted)
ax.set_ylabel("forward KL (nats / token)", color=muted)
ax.set_title("Qwen3.5-0.8B -> 4B stage 2 (sup1k_s2: nu 2 h-feature stage 1 + rank-16 KL adapter)", fontsize=10,
             color=ink, loc="left")
ax.set_ylim(bottom=0)
ax.grid(axis="y", color="#e6e5df", lw=0.8)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.legend(frameon=False, fontsize=8)
fig.tight_layout()
fig.savefig(out + ".png")
print(json.dumps({"n": len(steps), "best_step": steps[best], "best_kl": kl[best], "last": [steps[-1], kl[-1]]}))
