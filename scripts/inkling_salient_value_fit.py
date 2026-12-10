"""Train-only native-copy/tail weighting of a fixed compact V residual, CPU only."""

import argparse
import json
import time
from pathlib import Path

import torch

from kvt_vllm.inkling_grid_projection_student import load_student
from kvt_vllm.inkling_transfer import atomic_write, file_digest
from scripts.inkling_grid_query_distill import example, losses
from scripts.inkling_grid_readout_fit import solve


def statistics(row, key, value, round_cache=False):
    """Same fixed key geometry in every arm; query labels only enter training."""
    h, m = row["h"], row["m"]
    x, q = row["x"].float(), row["q"].float()
    logits = row["base"].float().clone()
    logits[..., h:m] += q @ (x @ key).transpose(1, 2) * (128**-0.5)
    p = logits.softmax(-1)
    v = row["v"].float().clone()
    v[:, h:m] += x @ value
    if round_cache:
        v = v.bfloat16().float()
    actual = p[..., :-1] @ v
    target = row["truth"].float()
    energy = target.square().sum(-1).clamp_min(1e-4)
    error = (actual - target).square().sum(-1) / energy
    native = row["p"].float()
    native = native / native.sum(-1, keepdim=True).clamp_min(1e-20)
    older = native[..., h:m]
    mass = older.sum(-1)
    top, ix = older.topk(min(8, m - h), dim=-1)
    concentration = top.sum(-1) / mass.clamp_min(1e-20)
    # This ratio measures how much the fixed keys look at native top-eight slots.
    recovered = p[..., h:m].gather(-1, ix).sum(-1)
    top_recall = recovered / top.sum(-1).clamp_min(1e-20)
    return dict(
        design=(p[..., h:m] @ x) / energy.sqrt()[..., None],
        residual=(target - actual) / energy.sqrt()[..., None],
        error=error,
        mass=mass,
        concentration=concentration,
        top_recall=top_recall,
        low_energy=(target.square().sum(-1) < 1e-4),
    )


def training_weights(stats):
    # Bounded [1,5]: high native document mass, concentrated evidence, poor readout.
    e = stats["error"]
    w = 1 + 4 * stats["mass"] * stats["concentration"] * (e / (1 + e))
    return w / w.mean(-1, keepdim=True)


def summarize(values):
    t = torch.cat(values).float()
    assert torch.isfinite(t).all() and len(t)
    return dict(
        n=len(t),
        mean=float(t.mean()),
        p90=float(t.quantile(0.9)),
        worst_decile_mean=float(t.topk(max(1, (len(t) + 9) // 10)).values.mean()),
        maximum=float(t.max()),
    )


def run(a):
    torch.set_num_threads(a.threads)
    assert not torch.cuda.is_available()
    started = time.monotonic()
    meta = json.loads((a.data / "manifest.json").read_text())
    fit = [d for d in meta["docs"] if d["split"] == "fit"]
    cal = [d for d in meta["docs"] if d["split"] == "calibration"]
    assert len(fit) == 128 and len(cal) == 32
    assert len({d["context_sha256"] for d in meta["docs"]}) == 160
    initial = json.loads((a.initial / "index.json").read_text())
    assert initial["complete"] and initial["format"] == "inkling-compact-grid-readout-v1"
    assert not initial.get("compact_features_only", False)
    student_dir = getattr(a, "projection_student", None)
    student = load_student(student_dir) if student_dir else None
    student_sha = file_digest(student_dir / "index.json") if student_dir else None
    assert initial.get("source_student_index_sha256") == student_sha
    assert set(initial["fit_ids"]) == {d["id"] for d in fit}
    assert set(initial["calibration_ids"]) == {d["id"] for d in cal}
    assert file_digest(a.initial / "weights.pt") == initial["weights_sha256"]
    w = torch.load(a.initial / "weights.pt", weights_only=True, mmap=True, map_location="cpu")
    key, parent = w["key"].float(), w["value"].float()
    a.output.mkdir(parents=True, exist_ok=False)
    contract = dict(
        fit_ids=[d["id"] for d in fit],
        calibration_ids=[d["id"] for d in cal],
        manifest_sha256=file_digest(a.data / "manifest.json"),
        initial_index_sha256=file_digest(a.initial / "index.json"),
        parent_weights_sha256=initial["weights_sha256"],
        script_sha256=file_digest(Path(__file__)),
        objective="normalized native full-query readout residual; compare uniform versus native-memory-mass × top8 concentration × parent error/(1+error)",
        weights="1+4*mass*concentration*error/(1+error), normalized per document and bank/rank; train only",
        energy_floor=1e-4,
        queries_per_global_visit=6,
        ridge=0.2,
        held_selection=False,
        context_selection=False,
        inference="same affine385x128 value matrix per64 bank/rank cells; keys unchanged; no query weighting at inference",
        fixed_context_policy="native12 opening, fixed8-of64 compact Small, existing native tail",
        source_student_index_sha256=student_sha,
        source="distilled Mini features" if student is not None else "genuine Mini6 features",
        cost="residual folded into same value matrix, no additional inference parameters or matrix products",
        metric_scope="native teacher-query readout proxy; not generated-answer quality or actual student-query retention",
    )
    atomic_write(a.output / "contract.json", contract)
    width = parent.shape[1]
    stats = {
        name: (torch.zeros(64, width, width, dtype=torch.float64), torch.zeros(64, width, 128, dtype=torch.float64))
        for name in ("uniform", "salient")
    }
    checked = set()
    weight_means = []
    for i, doc in enumerate(fit):
        row = example(a.data, doc, w["projection"], checked, student, 6, False)
        s = statistics(row, key, parent)
        if i == 0:
            expected = losses(row, key, parent)[:, 0]
            assert torch.allclose(s["error"].mean(-1), expected, atol=2e-5, rtol=2e-5)
        x, y = s["design"].double(), s["residual"].double()
        weighted = training_weights(s).double()
        assert torch.isfinite(weighted).all() and weighted.min() > 0
        weight_means.append(
            dict(
                uid=doc["id"],
                min=float(weighted.min()),
                max=float(weighted.max()),
                concentrated_queries=int(((s["mass"] >= 0.25) & (s["concentration"] >= 0.5)).sum()),
            )
        )
        for name, (gram, cross) in stats.items():
            weight = torch.ones_like(weighted) if name == "uniform" else weighted
            scale = weight / (len(fit) * x.shape[1])
            gram.add_(x.transpose(1, 2) @ (x * scale[..., None]))
            cross.add_(x.transpose(1, 2) @ (y * scale[..., None]))
        if (i + 1) % 8 == 0:
            print("fit", i + 1, "seconds", time.monotonic() - started, flush=True)
    arms = {"parent": parent}
    for name, (g, c) in stats.items():
        correction = solve(g, c, 0.2)
        arms[name] = (parent + correction).bfloat16().float()
        dest = a.output / name
        dest.mkdir()
        atomic_write(
            dest / "weights.pt",
            dict(projection=w["projection"], key=w["key"], value=arms[name].bfloat16()),
            tensor=True,
        )
        atomic_write(
            dest / "index.json",
            dict(
                initial,
                weights_sha256=file_digest(dest / "weights.pt"),
                salience_contract_sha256=file_digest(a.output / "contract.json"),
                parent_index_sha256=contract["initial_index_sha256"],
                training_objective=name,
                selected=None,
                calibration_used_for_selection=False,
            ),
        )
    del stats
    frozen = {name: file_digest(a.output / name / "weights.pt") for name in ("uniform", "salient")}
    errors = {name: [] for name in arms}
    focused = {name: [] for name in arms}
    missed = {name: [] for name in arms}
    records = []
    for i, doc in enumerate(cal):
        row = example(a.data, doc, w["projection"], checked, student, 6, False)
        record = dict(uid=doc["id"], domain=doc.get("domain"), metrics={})
        full = {}
        for name, value in arms.items():
            s = statistics(row, key, value, round_cache=True)
            e = s["error"]
            focus = (s["mass"] >= 0.25) & (s["concentration"] >= 0.5)
            miss = focus & (s["top_recall"] < 0.25)
            errors[name].append(e.flatten())
            focused[name].append(e[focus])
            missed[name].append(e[miss])
            full[name] = e
            record["metrics"][name] = dict(
                mean=float(e.mean()),
                p90=float(e.flatten().quantile(0.9)),
                focused_mean=float(e[focus].mean()) if focus.any() else None,
                missed_evidence_mean=float(e[miss].mean()) if miss.any() else None,
            )
        record.update(
            queries=e.numel(),
            focused_queries=int(focus.sum()),
            missed_evidence_queries=int(miss.sum()),
            low_energy_queries=int(s["low_energy"].sum()),
        )
        atomic_write(
            a.output / ("held-" + str(i).zfill(2) + ".pt"),
            dict(
                uid=doc["id"],
                errors=full,
                native_mass=s["mass"],
                native_concentration=s["concentration"],
                top_recall=s["top_recall"],
                low_energy=s["low_energy"],
            ),
            tensor=True,
        )
        records.append(record)
        atomic_write(a.output / "progress.json", dict(n=len(records), records=records))
        print("held", i + 1, record["metrics"], flush=True)
    aggregate = {
        name: dict(
            all_queries=summarize(errors[name]),
            concentrated_memory=summarize(focused[name]),
            missed_concentrated_memory=summarize(missed[name]),
            document_means=summarize([torch.tensor([r["metrics"][name]["mean"] for r in records])]),
        )
        for name in arms
    }
    assert all(file_digest(a.output / name / "weights.pt") == h for name, h in frozen.items())
    report = dict(
        complete=True,
        fit_n=128,
        held_n=32,
        weights=frozen,
        contract_sha256=file_digest(a.output / "contract.json"),
        aggregate=aggregate,
        records=records,
        training_weight_statistics=weight_means,
        extra_inference_parameters=0,
        seconds=time.monotonic() - started,
        gpu_calls=0,
    )
    atomic_write(a.output / "result.json", report)
    print("RESULT", aggregate, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "initial", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--projection-student", type=Path)
    run(p.parse_args())
