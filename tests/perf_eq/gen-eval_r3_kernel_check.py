"""GPU check of the paged decode kernels (``kvt.models.paged.decode_attention``) on the 8B geometry (Hq 32, n_kv 8,
D 128, bf16): closeness to fp32 attention on the same keys and time vs the round-2 flex decode over per-slot
``[slots, n_kv, C, D]`` buffers at the same live lengths; then the shared-prefix (cascade) path: slots in groups of
one document prefix vs the same slots without groups (same pages), and its time.
Usage: ``python tests/perf_eq/gen-eval_r3_kernel_check.py``."""

import json
import time

import torch
from torch.nn.attention.flex_attention import BlockMask, flex_attention

from kvt.models.paged import PAGE, decode_attention, group_slots

torch.manual_seed(0)
dev = torch.device("cuda")
HQ, HK, D = 32, 8, 128
flex = torch.compile(flex_attention)


def bench(fn, reps=50):  # noqa: ANN001, ANN201
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(reps):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / reps * 1e3


def ref_attention(q, pk, pv, meta, i, n):  # noqa: ANN001, ANN201
    k = -(-n // PAGE)
    pages = meta[i, 2:2 + k].long()
    kk = pk[pages].transpose(0, 1).reshape(HK, k * PAGE, D)[:, :n].float()
    vv = pv[pages].transpose(0, 1).reshape(HK, k * PAGE, D)[:, :n].float()
    s = q[i].float().reshape(HK, HQ // HK, D) @ kk.transpose(1, 2) * D ** -0.5
    return (torch.softmax(s, -1) @ vv).reshape(HQ, D)


out = []
for b, lens in ((1, [800]), (1, [28000]), (8, [800] * 8), (8, [4000] * 8), (64, [2000] * 64), (128, [2000] * 128),
                (128, [300 + 37 * i for i in range(128)])):
    n_pages = sum(-(-n // PAGE) for n in lens) + 1
    pk = torch.randn(n_pages, HK, PAGE, D, device=dev, dtype=torch.bfloat16)
    pv = torch.randn_like(pk)
    perm = torch.randperm(n_pages - 1, device=dev) + 1          # pages scattered over the pool
    w = max(-(-n // PAGE) for n in lens)
    meta = torch.zeros(b, 2 + w, dtype=torch.int32, device=dev)
    at = 0
    for i, n in enumerate(lens):
        k = -(-n // PAGE)
        meta[i, 0] = n
        meta[i, 2:2 + k] = perm[at:at + k].int()
        at += k
    q = torch.randn(b, HQ, D, device=dev, dtype=torch.bfloat16)
    got = decode_attention(q, pk, pv, meta, D ** -0.5)
    err = max(float((got[i].float() - (r := ref_attention(q, pk, pv, meta, i, n))).abs().max() / r.abs().max())
              for i, n in enumerate(lens[:4]))
    t_paged = bench(lambda q=q, pk=pk, pv=pv, meta=meta: decode_attention(q, pk, pv, meta, D ** -0.5))
    cap = -(-(max(lens) + 1) // PAGE) * PAGE                    # round-2 layout: per-slot buffers, flex
    kc = torch.randn(b, HK, cap, D, device=dev, dtype=torch.bfloat16)
    vc = torch.randn_like(kc)
    ln = torch.tensor(lens, device=dev) - 1
    nb = cap // PAGE
    blocks = (ln // PAGE + 1).int()[:, None, None]
    order = torch.arange(nb, dtype=torch.int32, device=dev).expand(b, 1, 1, nb).contiguous()
    bm = BlockMask.from_kv_blocks(blocks, order, BLOCK_SIZE=PAGE, mask_mod=lambda bb, h, qq, kv, ln=ln: kv <= ln[bb],
                                  seq_lengths=(1, cap))
    t_flex = bench(lambda q=q, kc=kc, vc=vc, bm=bm: flex(q[:, :, None], kc, vc, block_mask=bm, enable_gqa=True))
    out.append({"slots": b, "lens": f"{min(lens)}-{max(lens)}", "rel_err": round(err, 5),
                "paged_ms": round(t_paged, 4), "flex_r2_ms": round(t_flex, 4)})
    print(json.dumps(out[-1]), flush=True)

# cascade: `docs` documents of `prefix` tokens, `per` questions each with `own` tokens of their own
spg = group_slots(HQ, HK)
for docs, per, prefix, own in ((1, 10, 7000, 1000), (2, 10, 7000, 1000), (4, 10, 7000, 1000), (1, 40, 7000, 1000),
                               (13, 10, 7000, 1000), (1, 4, 28000, 500), (4, 8, 28000, 500), (8, 16, 2000, 300),
                               (16, 8, 2000, 300), (2, 4, 2000, 300)):
    b = docs * per
    full = prefix // PAGE
    own_pages = -(-(prefix % PAGE + own) // PAGE)
    n_pages = 1 + docs * full + b * own_pages
    pk = torch.randn(n_pages, HK, PAGE, D, device=dev, dtype=torch.bfloat16)
    pv = torch.randn_like(pk)
    w = full + own_pages
    meta = torch.zeros(2 * b, 2 + w + spg, dtype=torch.int32, device=dev)
    nxt, g = 1, 0
    for d in range(docs):
        shared = list(range(nxt, nxt + full))
        nxt += full
        slots = list(range(d * per, (d + 1) * per))
        for s in slots:
            meta[s, 0] = prefix + own
            meta[s, 1] = full
            meta[s, 2:2 + full] = torch.tensor(shared, dtype=torch.int32)
            meta[s, 2 + full:2 + w] = torch.arange(nxt, nxt + own_pages, dtype=torch.int32)
            nxt += own_pages
        for a in range(0, per, spg):
            part = slots[a:a + spg]
            row = b + g
            meta[row, 0], meta[row, 1] = len(part), full
            meta[row, 2:2 + full] = torch.tensor(shared, dtype=torch.int32)
            meta[row, 2 + w:2 + w + len(part)] = torch.tensor(part, dtype=torch.int32)
            g += 1
    plain = meta[:b].clone()
    plain[:, 1] = 0
    q = torch.randn(b, HQ, D, device=dev, dtype=torch.bfloat16)
    a_ = decode_attention(q, pk, pv, meta, D ** -0.5)
    p_ = decode_attention(q, pk, pv, plain, D ** -0.5)
    r = ref_attention(q, pk, pv, plain, 0, prefix + own)
    saved = docs * (per - 1) * full * 2 * HK * PAGE * D * 2   # K + V bytes per layer the groups do not re-read
    out.append({"cascade": f"{docs} docs x {per} q, {prefix}+{own}", "saved_MB": saved >> 20,
                "L2_MB": torch.cuda.get_device_properties(dev).L2_cache_size >> 20, "rel_vs_plain":
                round(float((a_.float() - p_.float()).abs().max() / p_.float().abs().max()), 5),
                "rel_vs_fp32": round(float((a_[0].float() - r).abs().max() / r.abs().max()), 5),
                "cascade_ms": round(bench(lambda q=q, pk=pk, pv=pv, m=meta: decode_attention(q, pk, pv, m, D ** -0.5)), 4),
                "plain_ms": round(bench(lambda q=q, pk=pk, pv=pv, m=plain: decode_attention(q, pk, pv, m, D ** -0.5)), 4)})
    print(json.dumps(out[-1]), flush=True)
