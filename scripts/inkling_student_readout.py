"""Train a causal global cache map on queries and readouts actually produced by a restored student."""

import argparse
from pathlib import Path

import torch

from scripts.inkling_query_grounded_fit import attention, query_data, read
from scripts.inkling_ridge_fit import file_digest
from scripts.inkling_shared_global_fit import GLOBAL
from scripts.inkling_temporal_global import Corpus, fit, slice_features


class StudentCorpus(Corpus):
    def __init__(self, a, docs):
        super().__init__(a, docs)
        pin = read(a.answers / "manifest.json")
        assert pin["complete"] and pin["design"]["checkpoint_sha256"] == file_digest(a.base / "index.json")
        self.student = {}
        self.focus = {}
        mass = [v for p in a.mass.glob("rank*.json") for v in read(p)]
        for ref in pin["rows"]:
            p = a.answers / ref["file"]
            assert file_digest(p) == ref["sha256"]
            x = read(p)
            uid = x["uid"]
            record = x["student_questions"]
            assert len(record["load_receipts"]) == len(record["query_ranks"]) == 8
            self.student[uid] = {}
            for r in record["query_ranks"]:
                t = a.student_queries / Path(record["query_directory"]).name / r["file"]
                assert t.stat().st_size == r["bytes"]
                z = torch.load(t, weights_only=True, mmap=True)
                assert z["input_ids_sha256"] == x["original_sha256"] and z["uid"] == uid
                self.student[uid][r["rank"]] = z
            eligible = sorted([v for v in mass if v["uid"] == uid], key=lambda v: -v["native_max"])[:8]
            assert len(eligible) == 8
            self.focus[uid] = [GLOBAL.index(v["visit"]) * 8 + v["rank"] for v in eligible]
        self.training_pins = dict(
            student_capture_sha256=file_digest(a.answers / "manifest.json"),
            objective="actual restored student Q, exact frozen suffix denominator and numerator, native target readout",
        )


def combined(student, qidx, base, adjusted, bias, q, lo, end):
    """Reweight only changed prefix positions, retaining the measured native-suffix contribution."""
    sinks = student["sinks"][qidx].to(q.device).float()
    lse = student["lse"][qidx].to(q.device).float()
    reference = student["target"][qidx].to(q.device).float()
    z0 = torch.logaddexp(lse, sinks)

    def logits(k):
        return torch.einsum("qhd,td->qht", q, k) * (k.shape[-1] ** -0.5) + bias[..., lo:end] - z0[..., None]

    with torch.no_grad():
        basep = logits(base[lo:end, 0]).exp()
        fixed = (1 - basep.sum(-1)).clamp_min(1e-8)
        assert basep.sum(-1).max() < 1.025, "kernel normalizer disagrees with original BF16 prefix"
        fixed_output = reference - basep @ base[lo:end, 1]
    lognew = logits(adjusted[lo:end, 0])
    logz = torch.logaddexp(lognew.logsumexp(-1), fixed.log())
    lp = lognew - logz[..., None]
    output = lp.exp() @ adjusted[lo:end, 1] + fixed_output * torch.exp(-logz)[..., None]
    return torch.cat([lp, (fixed.log() - logz)[..., None]], -1), output


def objective(net, corpus, uid, groups, ranks, device, amp, *, training):
    kv, qs, prior, span = corpus[uid]
    x = slice_features(kv["x"], corpus.depth).to(device)
    lo, end = kv["head_length"], kv["prefix_length"]
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
        h = net.encode(x)
    cols = torch.arange(len(kv["y"]))
    evidence = slice(max(lo, span[0] - 12) - lo, min(end, span[1] + 5) - lo)
    total = []
    for g, r in zip(groups, ranks, strict=True):
        z = qs[r]["visits"][GLOBAL[g]]
        sz = corpus.student[uid][r]["visits"][GLOBAL[g]]
        assert torch.equal(z["positions"], sz["positions"])
        step = max(1, len(z["positions"]) // 8)
        rows = torch.arange(step - 1, len(z["positions"]), step)
        q, bias, sinks, target = [v.to(device) for v in query_data(z, cols, rows)]
        sq, sbias, _, _ = [v.to(device) for v in query_data(sz, cols, rows)]
        sel = slice(r * 128, (r + 1) * 128)
        truth = kv["y"][:, 2 * g : 2 * g + 2, sel].to(device).float()
        base = prior[:end, 2 * g : 2 * g + 2, sel].to(device).float()
        with torch.no_grad():
            teacher, _ = attention(q, truth[:, 0], truth[:, 1], bias, sinks)
            p0 = teacher[..., lo:end].exp()
            tp = torch.cat([p0, (1 - p0.sum(-1)).clamp_min(1e-8)[..., None]], -1)
            mg = tp[..., evidence].sum(-1)
            w = (1 + 32 * mg).clamp(max=20)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
            delta = net.correction(h, g, r)
        adj = (base + delta).bfloat16().float()
        lp, out = combined(sz, rows, base, adj, sbias, sq, lo, end)
        kl = (tp * (tp.clamp_min(1e-30).log() - lp)).sum(-1)
        err = (out - target).square().mean(-1) / target.square().mean(-1).clamp_min(1e-5)
        match = (mg * (mg.clamp_min(1e-8).log() - lp[..., evidence].logsumexp(-1)).clamp_min(0)).mean()
        ix = torch.linspace(0, end - 1, 256).round().long().to(device)
        state = ((adj[ix] - truth[ix]).square().mean((0, 2)) / truth[ix].square().mean((0, 2)).clamp_min(1e-5)).mean()
        total.append(torch.stack(((w * kl).sum() / w.sum(), (w * err).sum() / w.sum(), match, state)))
    losses = torch.stack(total).mean(0)
    return losses @ torch.tensor([0.6, 1.0, 1.5, 0.12], device=device), losses.detach().cpu()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("answers", "student_queries", "mass", "data", "queries", "priors", "base", "gold", "output"):
        p.add_argument("--" + n.replace("_", "-"), type=Path, required=True)
    p.add_argument("--initial", type=Path)
    p.add_argument("--threads", type=int, default=32)
    p.add_argument("--device", default="cpu")
    p.add_argument("--steps", type=int, default=640)
    p.add_argument("--interval", type=int, default=64)
    p.add_argument("--width", type=int, default=192)
    p.add_argument("--lr", type=float, default=0.00025)
    p.add_argument("--seed", type=int, default=92461)
    p.add_argument("--amp", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    fit(a, StudentCorpus, objective)
