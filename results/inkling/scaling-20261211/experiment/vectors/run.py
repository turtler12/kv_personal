"""Leave one document out and fit one positive least-squares gain per global KV head."""
import hashlib
import json
from pathlib import Path
from statistics import mean

import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2] / 'token-coordinates-full'
GEOMETRY = ROOT.parents[1] / 'kv_cache-inkling/docs/inkling/figures/mini-small-kv-geometry.json'


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def fp32(bits):
    return (bits.astype(np.uint32) << 16).view(np.float32)


def round_bf16(x):
    bits = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    rounded = (bits + 0x7fff + ((bits >> 16) & 1)) & np.uint32(0xffff0000)
    return rounded.view(np.float32)


def head_sum(x):
    return x.sum(axis=(0, 2), dtype=np.float64)


def main():
    meta = json.loads((ROOT / 'metadata.json').read_text())
    g = json.loads(GEOMETRY.read_text())
    assert meta['shape'] == [12288, 3, 1024] and meta['order'] == ['mini', 'small', 'mapped']
    docs = [d['id'] for d in meta['documents']]
    assert len(set(docs)) == 6 and all(len(d['positions']) == 2048 for d in meta['documents'])
    kg = {row['visit_one_based']: row['query_scales']['deployed'] for row in g['key_geometry']['layers']}
    vg = {row['visit']: row['gains'] for row in g['value_gain']}
    rows = []
    deployment_gains = {}
    for visit in sorted(kg):
        for state, fixed_gain in [('k', np.full(8, kg[visit])), ('v', np.asarray(vg[visit]))]:
            path = ROOT / f'{visit}.cached_{state}.bin'
            assert sha(path) == meta['file_sha256'][path.name]
            data = np.memmap(path, mode='r', dtype='<u2', shape=(6, 2048, 3, 8, 128))
            # Equal weight per training document after normalizing by its total native energy.
            sums = []
            for a in data:
                native, mapped = fp32(a[:, 1]), fp32(a[:, 2])
                energy = np.square(native).sum(dtype=np.float64)
                sums.append((head_sum(native * mapped) / energy, head_sum(mapped * mapped) / energy))
            cross_all, predicted_all = np.sum(sums, axis=0)
            deployment_gains.setdefault(str(visit), {})[state] = np.maximum(0, cross_all / predicted_all).tolist()
            for i, uid in enumerate(docs):
                cross, predicted_sq = np.sum([s for j, s in enumerate(sums) if j != i], axis=0)
                fitted = np.maximum(0, cross / predicted_sq)
                native, mapped = fp32(data[i, :, 1]), fp32(data[i, :, 2])
                energy = np.square(native).sum(dtype=np.float64)
                row = dict(document=uid, visit=visit, state=state, fit_documents=[d for d in docs if d!=uid],
                           fitted_gain=fitted.tolist(), frozen_gain=fixed_gain.tolist(), nmse={})
                for method, gain in [('identity', np.ones(8)), ('frozen_attention_gain', fixed_gain), ('crossfit_vector_gain', fitted)]:
                    scaled = round_bf16(mapped * gain.astype(np.float32)[None, :, None])
                    if method == 'identity':
                        assert np.array_equal(scaled, mapped)
                    row['nmse'][method] = float(np.square(scaled - native).sum(dtype=np.float64) / energy)
                rows.append(row)
    (OUT/'qa-vector-gains.json').write_text(json.dumps(dict(fit_documents=docs, checkpoint_sha256=meta['checkpoint_sha256'], gains=deployment_gains),indent=2,allow_nan=False)+'\n')
    (OUT/'per-document.json').write_text(json.dumps(rows, indent=2, allow_nan=False)+'\n')
    summary = {'checkpoint':meta['checkpoint_sha256'], 'geometry_sha256':sha(GEOMETRY),
               'documents':docs, 'measure':'Squared coordinate error summed over tokens/heads/coordinates divided by native energy per document and visit. Mean over six documents and eight global visits. Identity and scaled states are BF16.',
               'crossfit':'Fit one nonnegative scalar per KV head/visit on the five other documents by document-normalized least squares. Every held-out document uses a different set of gains.',
               'baseline':'Original ridge. These six documents were previously examined but excluded from the original fit and from the frozen gain calibration.',
               'metrics':{}}
    for state in ['k','v']:
        subset=[r for r in rows if r['state']==state]
        methods=subset[0]['nmse']
        summary['metrics'][state]={method:mean(r['nmse'][method] for r in subset) for method in methods}
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    print(summary['metrics'])

if __name__=='__main__':
    main()
