"""Learned complete Small layer36 bank from causal Mini visit46 normalized k.

All seven residual streams and fused next-attention input are predicted. Fit uses
18 documents only; tune selects a single global direct/residual method, with six
excluded documents reported afterward. No target bank is consulted at inference.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from kvt_vllm.inkling_hidden_anchor import features
from kvt_vllm.inkling_layer_stitch import MODEL_SHA, install_boundary
from kvt_vllm.inkling_logit_distillation import MINI_REVISION, SMALL_REVISION
from kvt_vllm.inkling_rpc import InklingRPCWorkerExtension
from kvt_vllm.inkling_transfer import atomic_write, file_digest
from kvt_vllm.inkling_worker import _require

FORMAT = "inkling-learned-layer36-bank-v1"
SEED, RANK, PENALTY = 81208, 64, 0.01


class Pairs:
    def __init__(self, source, target, design, oracle):
        self.source, self.target = Path(source), Path(target)
        self.design = json.loads(Path(design).read_text())
        self.sources = json.loads((self.source / "index.json").read_text())
        self.targets = json.loads((self.target / "index.json").read_text())
        proof = json.loads(Path(oracle).read_text())
        _require(
            proof.get("complete") and proof.get("passed") and proof.get("cut") == 36, "native stitch oracle must pass"
        )
        _require(self.sources["complete"] and self.targets["complete"], "incomplete real captures")
        _require(
            self.targets["oracle_sha256"] == file_digest(Path(oracle))
            and self.targets["design_sha256"] == file_digest(Path(design)),
            "teacher lineage differs",
        )
        _require(
            self.sources["design_sha256"] == file_digest(Path(design)) and self.sources["revision"] == MINI_REVISION,
            "source lineage differs",
        )
        self.refs = {r["uid"]: r for r in self.sources["records"]}
        groups = [self.design[k] for k in ("fit", "tune", "excluded")]
        ids = [x for group in groups for x in group]
        _require(
            list(map(len, groups)) == [18, 6, 6]
            and len(set(ids)) == 30
            and set(ids) == set(self.refs) == set(self.targets["records"]),
            "capture/split leak or missing documents",
        )
        self.verified = set()
        self.lineage = dict(
            source_index_sha256=file_digest(self.source / "index.json"),
            teacher_index_sha256=file_digest(self.target / "index.json"),
            design_sha256=file_digest(Path(design)),
            oracle_sha256=file_digest(Path(oracle)),
        )

    def load(self, root, ref):
        path = root / ref["path"]
        _require(path.resolve().is_relative_to(root.resolve()), "capture escapes declared root")
        if path not in self.verified:
            _require(file_digest(path) == ref["sha256"], "capture file digest differs")
            self.verified.add(path)
        return torch.load(path, weights_only=True, map_location="cpu", mmap=True)

    def rows(self, split):
        for uid in self.design[split]:
            source = self.load(self.source, self.refs[uid])
            target_ref = self.targets["records"][uid]
            receipts = target_ref["receipts"]
            _require(
                sorted(r["rank"] for r in receipts) == list(range(8))
                and len({r["targets_sha256"] for r in receipts}) == 1,
                "teacher TP bank mismatch",
            )
            target = self.load(self.target, next(r for r in receipts if r["rank"] == 0))
            _require(target["split"] == split and target_ref["split"] == split, "teacher partition differs")
            expected = self.design["documents"][uid]["input_ids_sha256"]
            _require(
                source["uid"] == target["id"] == uid
                and source["input_ids_sha256"] == target["input_ids_sha256"] == expected,
                "paired document identity differs",
            )
            _require(
                source["length"] == target["length"] == 32768
                and source["stride"] == target["stride"] == 16
                and source["lags"] == 4,
                "wrong paired capture geometry",
            )
            _require(
                source["identity"]["model_revision"] == MINI_REVISION
                and target["revision"] == SMALL_REVISION
                and target["model_source_sha256"] == MODEL_SHA
                and target["cut"] == 36,
                "model bank semantics changed",
            )
            pos = target["positions"]
            _require(torch.equal(pos, torch.arange(0, 32768, 16)), "missing original teacher positions")
            x = features(source, 46, "k", pos, lags=1)
            y = target["targets"].permute(1, 0, 2)
            _require(
                x.shape == (2048, 2304)
                and y.shape == (2048, 8, 4608)
                and bool(x.isfinite().all())
                and bool(y.isfinite().all()),
                "invalid paired full-bank tensors",
            )
            yield uid, x, y


def expanded(x, center, scale, projection):
    z = (x - center) / scale
    return torch.cat([z, torch.ones_like(z[:, :1]), F.silu(z @ projection)], dim=1)


def solve_moments(gram, cross, width, penalty=PENALTY):
    """Mean squared objective; unpenalized affine intercept, fixed rank residual."""
    linear = width + 1
    regularizer = torch.eye(linear, dtype=gram.dtype, device=gram.device) * penalty
    regularizer[-1, -1] = 0
    w = torch.linalg.solve(gram[:linear, :linear] + regularizer, cross[:linear])
    rank = gram.shape[0] - linear
    b = torch.linalg.solve(
        gram[linear:, linear:] + penalty * torch.eye(rank, dtype=gram.dtype, device=gram.device),
        cross[linear:] - gram[linear:, :linear] @ w,
    )
    return w.float(), b.float()


def prediction(x, state, method):
    value = expanded(x.float(), state["center"], state["scale"], state["projection"])
    width = len(state["center"]) + 1
    y = value[:, :width] @ state["linear"]
    if method == "residual":
        y = y + value[:, width:] @ state["residual"]
    else:
        _require(method == "linear", "unknown fitted method")
    return y


@torch.inference_mode()
def fit(args):
    pairs = Pairs(args.source, args.teacher, args.design, args.oracle)
    root = args.output
    root.mkdir(parents=True, exist_ok=False)
    device = torch.device(args.device)
    torch.backends.cuda.matmul.allow_tf32 = False
    declaration = dict(
        format=FORMAT,
        documents_sha256=pairs.design["documents_sha256"],
        document_hashes={uid: ref["input_ids_sha256"] for uid, ref in pairs.design["documents"].items()},
        fit=pairs.design["fit"],
        tune=pairs.design["tune"],
        excluded=pairs.design["excluded"],
        source_visit=46,
        source_stream="k",
        source_lags=1,
        source_width=2304,
        targets=8,
        target_width=4608,
        cut=36,
        penalty=PENALTY,
        objective="mean per-row SSE plus lambda weight norm squared; affine intercept unpenalized",
        residual="fixed seeded64-dimensional SiLU projection plus learned residual output ridge weights",
        seed=SEED,
        rank=RANK,
        selection="one global method by total BF16 bank SSE on tune6; no refit; excluded6 only afterward",
        precision="float64 streamed moments/solve; FP32 weights/products; BF16 bank injection",
        lineage=pairs.lineage,
    )
    atomic_write(root / "declaration.json", declaration)
    n = 0
    total = torch.zeros(2304, dtype=torch.float64, device=device)
    square = total.clone()
    for _, x, _ in pairs.rows("fit"):
        value = x.to(device, dtype=torch.float64)
        total += value.sum(0)
        square += value.square().sum(0)
        n += len(x)
    center = (total / n).float()
    scale = ((square / n - (total / n).square()).clamp_min(1e-8).sqrt()).float()
    projection = torch.randn(2304, RANK, generator=torch.Generator().manual_seed(SEED)) / 2304**0.5
    projection = projection.to(device)
    width = 2304 + 1 + RANK
    gram = torch.zeros(width, width, device=device, dtype=torch.float64)
    cross = torch.zeros(width, 8 * 4608, device=device, dtype=torch.float64)
    for _, x, y in pairs.rows("fit"):
        for a in range(0, len(x), 128):
            value = expanded(x[a : a + 128].to(device), center, scale, projection).double()
            target = y[a : a + 128].flatten(1).to(device, dtype=torch.float64)
            gram.addmm_(value.T, value)
            cross.addmm_(value.T, target)
    linear, residual = solve_moments(gram / n, cross / n, 2304)
    state = dict(center=center, scale=scale, projection=projection, linear=linear, residual=residual)

    def evaluate(split, methods):
        records = []
        for uid, x, y in pairs.rows(split):
            energy = float(y.double().square().sum())
            loss = {name: 0.0 for name in methods}
            streams = {name: torch.zeros(8, dtype=torch.float64) for name in methods}
            for a in range(0, len(x), 128):
                xx = x[a : a + 128].to(device)
                truth = y[a : a + 128].to(device).double()
                for method in methods:
                    pred = prediction(xx, state, method).reshape(-1, 8, 4608).bfloat16().double()
                    per = (pred - truth).square().sum((0, 2)).cpu()
                    streams[method] += per
                    loss[method] += float(per.sum())
            records.append(
                dict(
                    uid=uid,
                    rows=len(x),
                    target_energy=energy,
                    sse=loss,
                    stream_sse={k: v.tolist() for k, v in streams.items()},
                )
            )
        return dict(
            documents=records,
            total_sse={k: sum(r["sse"][k] for r in records) for k in methods},
            total_energy=sum(r["target_energy"] for r in records),
        )

    tune = evaluate("tune", ["linear", "residual"])
    selected = min(("linear", "residual"), key=lambda k: tune["total_sse"][k])
    atomic_write(root / "selection.json", dict(method=selected, tune=tune))
    excluded = evaluate("excluded", ["linear", "residual"])
    path = root / "weights.pt"
    atomic_write(path, {k: v.cpu() for k, v in state.items()}, tensor=True)
    report = dict(
        format=FORMAT,
        complete=True,
        declaration=declaration,
        selected=selected,
        tune=tune,
        excluded=excluded,
        weights=dict(path=path.name, sha256=file_digest(path)),
        claim="teacher bank reconstruction only; functional original-prefix screen required",
    )
    atomic_write(root / "index.json", report)
    return report


class StitchAdapter:
    def __init__(self, root, device="cpu"):
        root = Path(root)
        self.index = json.loads((root / "index.json").read_text())
        _require(self.index["format"] == FORMAT and self.index["complete"], "unfitted layer stitch")
        path = root / self.index["weights"]["path"]
        _require(file_digest(path) == self.index["weights"]["sha256"], "stitch weights changed")
        self.sha256 = file_digest(root / "index.json")
        self.device = device
        self.state = {k: v.to(device) for k, v in torch.load(path, weights_only=True, map_location="cpu").items()}

    @torch.inference_mode()
    def predict(self, record, length):
        _require(
            0 < length <= 2048 and record["length"] == length and record["identity"]["model_revision"] == MINI_REVISION,
            "wrong inference Mini source",
        )
        positions = torch.arange(length)
        x = features(record, 46, "k", positions, lags=1)
        value = (
            prediction(x.to(self.device), self.state, self.index["selected"])
            .reshape(length, 8, 4608)
            .permute(1, 0, 2)
            .bfloat16()
            .cpu()
        )
        _require(bool(value.isfinite().all()), "nonfinite predicted residual bank")
        return dict(
            format=FORMAT,
            positions=positions,
            targets=value,
            adapter_sha256=self.sha256,
            input_ids_sha256=record["input_ids_sha256"],
            source_identity=record["identity"],
            native_target_features=False,
        )


class PredictedBank:
    def __init__(self, record):
        _require(
            record["format"] == FORMAT and record["native_target_features"] is False, "native teacher bank forbidden"
        )
        self.targets = record["targets"]
        self.length = self.targets.shape[1]
        self.next_position = 0
        _require(
            0 < self.length <= 2048
            and self.targets.shape == (8, self.length, 4608)
            and self.targets.dtype == torch.bfloat16
            and torch.equal(record["positions"], torch.arange(self.length)),
            "bad complete predicted bank",
        )

    def boundary(self, mode, positions, stack, num_blocks, inputs, begin, end, capacity):
        _require(
            mode == "replay" and begin == 0 and end == capacity == len(positions),
            "unsharded original-position replay required",
        )
        pos = positions.detach().long().cpu()
        stop = self.next_position + len(pos)
        _require(
            stop <= self.length and torch.equal(pos, torch.arange(self.next_position, stop)),
            "predicted bank skipped/repeated tokens",
        )
        selected = self.targets[:, self.next_position : stop].to(stack.device)
        _require(stack[:7].shape == selected[:7].shape, "residual-bank layout changed")
        stack[:7].copy_(selected[:7])
        self.next_position = stop
        return 6, [selected[7]]

    def finish(self):
        _require(self.next_position == self.length, "not all predicted tokens traversed upper12")
        return dict(
            tokens=self.length, lower_prefill_layers_skipped=36, native_upper_layers=12, native_target_features=False
        )


class LearnedStitchWorker(InklingRPCWorkerExtension):
    def inkling_learned_stitch(self, path, expected_sha, expected_prefix_sha):
        path = Path(path)
        _require(file_digest(path) == expected_sha, "predicted bank file changed")
        record = torch.load(path, weights_only=True, map_location="cpu")
        _require(record["input_ids_sha256"] == expected_prefix_sha, "predicted bank token identity differs")
        inner = install_boundary(self)
        self.stitch_bank = PredictedBank(record)
        inner._stitch_cut, inner._stitch_mode = 36, "replay"
        return dict(rank=self.rank, adapter_sha256=record["adapter_sha256"], source_identity=record["source_identity"])

    def inkling_learned_stitch_off(self):
        result = self.stitch_bank.finish()
        self.model_runner.get_model().model._stitch_mode = "off"
        return dict(rank=self.rank, **result)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "teacher", "design", "oracle", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    fit(args)


if __name__ == "__main__":
    main()
