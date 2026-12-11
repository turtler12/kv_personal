"""Export full-population global K/V coordinate summaries on CPU.

Run from a checkout with torch using --helpers pointing to the pinned
inkling_ridge_fit.py used for the original capture. Only its SHA-verifying
loader and row-alignment functions are loaded, avoiding training dependencies.
"""
import argparse
import ast
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

PROBABILITIES = [0, .001, .01, .05, .25, .5, .75, .95, .99, .999, 1]
HELPERS = {"aligned_rows", "load_shard", "file_identity", "file_digest", "require", "indices"}


def summarize(values):
    flat = values.numpy().ravel().astype(np.float64)
    mean = flat.mean()
    variance = np.mean((flat - mean) ** 2)
    return dict(count=flat.size, mean=float(mean), rms=float(np.sqrt(np.mean(flat ** 2))),
                excess_kurtosis=float(np.mean((flat - mean) ** 4) / variance ** 2 - 3),
                quantiles=np.quantile(flat, PROBABILITIES).tolist())


def spectrum(native, residual):
    centered = native.double() - native.double().mean(0)
    eigenvalues, vectors = torch.linalg.eigh(centered.T @ centered)
    descending = eigenvalues.flip(0).clamp_min(0)
    cumulative = descending.cumsum(0) / descending.sum()
    return dict(native_top3_fraction=float(cumulative[2]),
                native_pc90=int(torch.searchsorted(cumulative, .9)) + 1,
                residual_in_native_top3=float((residual.double() @ vectors[:, -3:]).square().sum() / residual.double().square().sum()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--helpers', type=Path, required=True)
    parser.add_argument('--features', type=Path, required=True)
    parser.add_argument('--ridge', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--vectors', type=Path)
    parser.add_argument('--counts', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision('highest')
    nodes = [node for node in ast.parse(args.helpers.read_text()).body
             if isinstance(node, ast.FunctionDef) and node.name in HELPERS]
    assert {node.name for node in nodes} == HELPERS
    namespace = dict(torch=torch, hashlib=hashlib)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(args.helpers), 'exec'), namespace)
    load_shard, aligned_rows = namespace['load_shard'], namespace['aligned_rows']
    manifest = json.loads((args.features / 'features.json').read_text())
    index = json.loads((args.ridge / 'index.json').read_text())
    verified = {}
    docs = [doc for doc in manifest['documents'] if doc.get('shared')]
    assert len(docs) == 6 and all(doc['split'] == 'selection' for doc in docs)
    shared = {doc['id']: load_shard(args.features, doc['shared'], verified) for doc in docs}
    document_rows = [dict(id=doc['id'], positions=shared[doc['id']]['positions'].tolist()) for doc in docs]
    result = dict(probabilities=PROBABILITIES, provenance=dict(
        checkpoint_sha256=namespace['file_digest'](args.ridge / 'index.json'),
        features_sha256=namespace['file_digest'](args.features / 'features.json'),
        helpers_sha256=namespace['file_digest'](args.helpers), documents=document_rows,
        method='All 2048 stride-16 rows in each of six selection documents. Two Mini visits plus current/previous embeddings. FP32 matmul then BF16 rounding. Mini marginal uses nearest compatible source visit. All input shards SHA verified.'), layers=[])
    if args.vectors:
        args.vectors.mkdir(parents=True, exist_ok=True)
    counts = []
    for visit in range(5, 48, 6):
        for state in ('cached_k', 'cached_v'):
            spec = next(s for s in manifest['maps'] if s['target_visit'] == visit and s['state'] == state)
            weight = load_shard(args.ridge, index['maps'][spec['id']], verified)['W'].float()
            batches = []
            for doc in docs:
                ref = next(r for r in spec['shards'] if r['document_id'] == doc['id'])
                mini, native, embedding = aligned_rows(shared[doc['id']], load_shard(args.features, ref, verified), doc, spec)
                features = torch.cat([mini.flatten(1), embedding.flatten(1)], 1).float()
                mapped = (features @ weight).bfloat16().float()
                batches.append(torch.stack([mini[:, 0].float(), native.float(), mapped], dim=1))
            values = torch.cat(batches)
            assert values.shape == (12288, 3, 1024) and torch.isfinite(values).all()
            source, native, mapped = values.unbind(1)
            residual = mapped.double() - native.double()
            head_error = residual.reshape(-1, 8, 128).square().sum((0, 2))
            head_native = native.double().reshape(-1, 8, 128).square().sum((0, 2))
            result['layers'].append(dict(visit=visit + 1, state=state, rows=len(values),
                distributions={name: summarize(tensor) for name, tensor in zip(('mini', 'small', 'mapped'), (source, native, mapped), strict=True)},
                head_relative_sse=(head_error / head_native).tolist(), head_error_share=(head_error / head_error.sum()).tolist(), **spectrum(native, residual)))
            bits = values.bfloat16().view(torch.int16).numpy().astype('<u2')
            counts.append(np.stack([np.bincount(bits[:, i].ravel(), minlength=65536) for i in range(3)]))
            if args.vectors:
                values.bfloat16().view(torch.int16).numpy().astype('<u2').tofile(args.vectors / f'{visit+1}.{state}.bin')
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(result, allow_nan=False))
            print(visit + 1, state, flush=True)
    if args.counts:
        args.counts.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.counts, counts=np.stack(counts).reshape(8, 2, 3, 65536))
    if args.vectors:
        (args.vectors / 'metadata.json').write_text(json.dumps(dict(**result['provenance'], shape=[12288, 3, 1024], order=['mini', 'small', 'mapped'], dtype='little-endian-bfloat16')))


if __name__ == '__main__':
    main()
