"""Learn a low-rank token-embedding correction to the predicted layer-36 bank.

The receiver reads one 64-vector by original token ID. Both this table and
the output projection can be published without the training embedding table.
"""

import argparse
import json
from pathlib import Path

import torch

from kvt_vllm.inkling_stitch_adapter import Pairs, StitchAdapter, prediction
from kvt_vllm.inkling_transfer import atomic_write, digest, file_digest
from kvt_vllm.inkling_worker import _require

TABLE_SHA = "1e082a7b487564e21ba2da37778070c59483f15179450022c2381f2ea93ebc2c"
RANK = 64
GAINS = (0.0, 0.5, 1.0)


def reduced_ridge(gram, cross, rank, ridge):
    """Solve rank-constrained ridge using the compact left eigensystem."""
    chol = torch.linalg.cholesky(gram + ridge * torch.eye(len(gram), device=gram.device, dtype=gram.dtype))
    whitened = torch.linalg.solve_triangular(chol, cross, upper=False)
    _, basis = torch.linalg.eigh(whitened @ whitened.T)
    top = basis[:, -rank:]
    return torch.linalg.solve_triangular(chol.T, top, upper=True), top.T @ whitened


@torch.inference_mode()
def fit(args):
    pairs = Pairs(args.source, args.teacher, args.design, args.oracle)
    base = StitchAdapter(args.base, args.device)
    _require(base.index["declaration"]["lineage"] == pairs.lineage, "base trained on other captures")
    docs = [json.loads(line) for line in args.documents.read_text().splitlines()]
    ids = {r["id"]: torch.tensor(r["input_ids"][::16]) for r in docs}
    _require(
        file_digest(args.documents) == pairs.design["documents_sha256"]
        and all(digest(r["input_ids"]) == pairs.design["documents"][r["id"]]["input_ids_sha256"] for r in docs),
        "token lookup training IDs changed",
    )
    _require(file_digest(args.table) == TABLE_SHA, "different frozen Small embedding features")
    table = torch.load(args.table, map_location="cpu", mmap=True, weights_only=True)
    _require(table.ndim == 2 and table.shape[1] == 5120, "wrong lexical table geometry")
    lexical = table[:, 4608:]
    dest = args.output
    dest.mkdir(parents=True, exist_ok=False)
    atomic_write(
        dest / "declaration.json",
        dict(
            rank=RANK,
            gains=GAINS,
            penalty=0.01,
            table=TABLE_SHA,
            base_sha256=base.sha256,
            lineage=pairs.lineage,
            fit=pairs.design["fit"],
            tune=pairs.design["tune"],
            excluded=pairs.design["excluded"],
            selection="lowest tune BF16 bank error; zero wins ties; compare selected only on six excluded",
            inference="one original token ID lookup, BF16 coordinates, FP32 readout added to base BF16 bank",
        ),
    )
    device = args.device
    fit_ids = torch.cat([ids[u] for u in pairs.design["fit"]])
    fit_codes = lexical[fit_ids].to(device=device, dtype=torch.float64)
    center = fit_codes.mean(0)
    scale = fit_codes.std(0, unbiased=False).clamp_min(1e-4)
    del fit_codes
    width = lexical.shape[1]
    gram = torch.zeros(width, width, device=device, dtype=torch.float64)
    cross = torch.zeros(width, 8 * 4608, device=device, dtype=torch.float64)
    for uid, x, y in pairs.rows("fit"):
        for offset in range(0, len(x), 256):
            sl = slice(offset, offset + 256)
            z = (lexical[ids[uid][sl]].to(device, torch.float64) - center) / scale
            original = prediction(x[sl].to(device), base.state, base.index["selected"]).bfloat16()
            residual = y[sl].reshape(len(z), -1).to(device, torch.float64) - original.double()
            gram.addmm_(z.T, z)
            cross.addmm_(z.T, residual)
    left, right = reduced_ridge(gram / len(fit_ids), cross / len(fit_ids), RANK, 0.01)
    out = right.float()
    coordinates = torch.cat(
        [(((row.to(device, torch.float64) - center) / scale) @ left).bfloat16().cpu() for row in lexical.split(4096)]
    )

    def evaluate(partition, gains):
        rows = []
        for uid, x, y in pairs.rows(partition):
            total = {g: 0.0 for g in gains}
            for offset in range(0, len(x), 256):
                sl = slice(offset, offset + 256)
                original = prediction(x[sl].to(device), base.state, base.index["selected"]).bfloat16().float()
                update = coordinates[ids[uid][sl]].to(device, torch.float32) @ out
                truth = y[sl].reshape_as(original).to(device, torch.float64)
                for g in gains:
                    total[g] += ((original + g * update).bfloat16().double() - truth).square().sum().item()
            rows.append(dict(uid=uid, sse=total))
        return dict(rows=rows, total={g: sum(r["sse"][g] for r in rows) for g in gains})

    tune = evaluate("tune", GAINS)
    gain = min(GAINS, key=tune["total"].get)
    atomic_write(dest / "selection.json", dict(gain=gain, tune=tune))
    excluded = evaluate("excluded", sorted({0.0, gain}))
    weights = dest / "weights.pt"
    atomic_write(weights, dict(coordinates=coordinates, readout=out.cpu(), gain=gain), tensor=True)
    atomic_write(
        dest / "index.json",
        dict(
            complete=True,
            base_sha256=base.sha256,
            weights_sha256=file_digest(weights),
            weights_bytes=weights.stat().st_size,
            learned_rank=RANK,
            chosen_gain=gain,
            tune=tune,
            excluded=excluded,
            improves_excluded=gain > 0 and excluded["total"][gain] < excluded["total"][0.0],
            scope="excluded bank reconstruction; functional continuation and public answers still require measurement",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "teacher", "design", "oracle", "base", "documents", "table", "output"):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument("--device", default="cuda:0")
    fit(parser.parse_args())
