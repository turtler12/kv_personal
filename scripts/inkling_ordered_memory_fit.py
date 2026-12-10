"""Train equal-width ordered and unordered residuals on the frozen fast distilled route."""

import argparse
from pathlib import Path

import torch

from kvt_vllm.inkling_grid_memory import apply_weights
from kvt_vllm.inkling_grid_projection_student import entries, from_entries, load_student
from kvt_vllm.inkling_ordered_memory import slot_features
from kvt_vllm.inkling_transfer import atomic_write
from scripts.inkling_grid_query_distill import example, losses, validate
from scripts.inkling_official_inventory import read, save, sha


def fit_arm(fit, cal, arm):
    offset = 0 if arm == "ordered" else 128

    def narrow(row):
        return {**row, "x": row["x"][..., offset : offset + 128]}

    fit = [narrow(row) for row in fit]
    cal = [narrow(row) for row in cal]
    # All 64 bank/rank cells use the same positional design and its fit-only scale.
    scale = (
        torch.stack([r["x"][0].float().square().mean(0) for r in fit]).mean(0).clamp_min(0.0001).sqrt().view(1, 128, 1)
    )
    dk = torch.nn.Parameter(torch.zeros(64, 128, 128))
    dv = torch.nn.Parameter(torch.zeros_like(dk))
    opt = torch.optim.AdamW([dk, dv], lr=0.008, weight_decay=0.002)
    steps = []
    best = None
    best_loss = float("inf")
    rng = torch.Generator().manual_seed(120245)
    order = torch.randperm(len(fit), generator=rng).tolist()
    # Same documents, optimizer, step count, feature count and receiver base in both arms.
    for step in range(257):
        k = dk / scale / 16
        v = dv / scale / 16
        if step % 64 == 0:
            sk, sv = k.detach().bfloat16(), v.detach().bfloat16()
            vals = validate(cal, sk.float(), sv.float())
            metric = vals["readout"] + 0.025 * vals["kl"]
            steps.append(dict(step=step, readout=vals["readout"], kl=vals["kl"], objective=metric))
            if metric < best_loss:
                best_loss = metric
                best = dict(key=sk, value=sv, step=step)
            print(arm, steps[-1], flush=True)
        if step == 256:
            break
        if step == len(fit):
            order = torch.randperm(len(fit), generator=rng).tolist()
        x = losses(fit[order[step % len(fit)]], k, v).mean(0)
        loss = x[0] + 0.025 * x[1]
        assert torch.isfinite(loss)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([dk, dv], 1)
        opt.step()
    assert best is not None
    control = torch.zeros_like(best["key"]).float()
    ablations = {}
    for nm, k, v in [
        ("k", best["key"].float(), control),
        ("v", control, best["value"].float()),
        ("kv", best["key"].float(), best["value"].float()),
    ]:
        vals = validate(cal, k, v)
        ablations[nm] = {key: vals[key] for key in ("readout", "kl")}
    return best, dict(history=steps, ablations=ablations)


def run(a):
    torch.set_num_threads(a.threads)
    m = read(a.data / "manifest.json")
    v = read(a.parent / "index.json")
    assert (
        m["complete"]
        and len(m["docs"]) == 160
        and v["complete"]
        and v["weights_sha256"] == sha(a.parent / "weights.pt")
    )
    assert v["source_student_index_sha256"] == sha(a.student / "index.json")
    st = load_student(a.student)
    w = torch.load(a.parent / "weights.pt", mmap=True, weights_only=True)
    assert not w["key"].count_nonzero()

    def transformed(dense, pos, groups, design, source):
        h = dense["head_length"]
        z = from_entries(entries(dense["x"][:, 4096:6400], st), st)
        ordered, unord = slot_features(z, groups, len(pos))
        # Keep the exact non-opening per-cell FP32 matrix multiply and BF16 store of the reference parent.
        base = torch.stack(
            [apply_weights(design[c, :, :128], src, h, w["key"][c], w["value"][c]) for c, src in enumerate(source)]
        )
        phi = torch.cat([ordered, unord], 1)[None].expand(64, -1, -1)
        return phi, base

    a.output.mkdir(parents=True, exist_ok=False)
    fit = []
    cal = []
    checked = set()
    for i, doc in enumerate(m["docs"]):
        r = example(a.data, doc, w["projection"], checked, st, 4, False, memory_transform=transformed)
        # This experiment's 256 feature columns are identical across cells.
        r["x"] = r["x"][:1].clone().expand(64, -1, -1)
        (fit if doc["split"] == "fit" else cal).append(r)
        if (i + 1) % 16 == 0:
            print("prepared", i + 1, flush=True)
    assert len(fit) == 128 and len(cal) == 32 and {r["uid"] for r in fit}.isdisjoint(r["uid"] for r in cal)
    for arm in ("ordered", "unordered"):
        result, stats = fit_arm(fit, cal, arm)
        atomic_write(a.output / (arm + ".pt"), result, tensor=True)
        save(a.output / (arm + ".json"), stats)
    scores = {arm: read(a.output / (arm + ".json")) for arm in ("ordered", "unordered")}
    save(
        a.output / "index.json",
        dict(
            complete=True,
            weights={arm: sha(a.output / (arm + ".pt")) for arm in scores},
            parent=sha(a.parent / "index.json"),
            student=sha(a.student / "index.json"),
            data=sha(a.data / "manifest.json"),
            fit=[row["uid"] for row in fit],
            calibration=[row["uid"] for row in cal],
            scores=scores,
            parameters_per_arm=2 * 64 * 128 * 128,
            selector=False,
            geometry="original fixed eight positions of each 64, native suffix unchanged",
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("data", "parent", "student", "output"):
        p.add_argument("--" + arg, type=Path, required=True)
    p.add_argument("--threads", type=int, default=12)
    run(p.parse_args())
