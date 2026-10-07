"""Render the approved plot with its provenance caption wrapped to fit."""

import hashlib
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parent
source = ROOT / "plot_comparison.py"
assert hashlib.sha256(source.read_bytes()).hexdigest() == (
    "c20a55126e7a8e6bee46a64e38b0e81daacf1ec1aa0267e4fa742fca17c3dca3"
)
spec = importlib.util.spec_from_file_location("accepted_plot", source)
assert spec and spec.loader
plotter = importlib.util.module_from_spec(spec)
spec.loader.exec_module(plotter)
comparison = plotter.accepted_comparison(
    ROOT / "comparison-v1.json",
    ROOT / "comparison-independent-review-v1.json",
    ROOT / "evaluation-independent-acceptance-v1.json",
)
figure = plotter.make_figure(comparison)
figure.texts[-1].set_text(
    "GH200 · 64 fresh WikiText DEV cases · 32/bucket × 64 scored tokens\n"
    "Token-distribution diagnostics; these are not answer accuracy or latency.\n"
    f"qualification_allowed=false · {comparison['classification']}"
)
figure.texts[-1].set_position((0.5, 0.018))
for extension in ("png", "pdf"):
    destination = ROOT / f"comparison-v1.{extension}"
    with destination.open("xb") as output:
        figure.savefig(output, format=extension, dpi=180, facecolor="white")
    print(destination)
plotter.plt.close(figure)
