"""Paged decode attention: one query token per slot over the slot's pages of a shared KV pool.

Storage (per layer): keys and values ``[pages, n_kv, PAGE, head_dim]``; slot b holds its tokens in the pages listed by
its page-table row (token t of the slot sits at page ``table[b, t // PAGE]``, offset ``t % PAGE``). Pages can be
shared by several slots (a document prefix read by each of its questions), so a slot costs memory only for the
tokens it really holds.

:func:`decode_attention` is the step's attention: query ``[B, Hq, D]`` against the first ``lens[b]`` tokens of each
slot, grouped query heads (``Hq = G * n_kv``). On CUDA it is split-KV Triton kernels with fp32 online softmax:

* **Own pages.** Program (slot, kv head, split) reads its share of the slot's live chunks (split evenly at run time,
  so every split works for short and long slots alike: the work is the live tokens, not the pool size), for all G
  query heads of that KV head at once.
* **Shared prefix pages, read once per group (cascade).** Slots that start with the same document prefix form a group
  (at most :func:`group_slots` slots); program (group, kv head, split) reads each of the prefix's full pages ONCE for
  the queries of every slot of the group, instead of once per slot; those slots' own-pages programs skip the shared
  pages. Ten questions decoding on one 7k-token document read the document once per step, not ten times.
* A merge kernel combines a query's partial results by log-sum-exp.

The split counts come from the device's SM count and the batch (:func:`splits_for`), never from a GPU-specific
constant. Elsewhere (CPU tests, no Triton, or a device where the kernels fail their once-per-process check against
the reference, :func:`fast`) the same math runs on gathered keys (:func:`_reference`).

Metadata (``meta``, int32): row b < B = slot b: ``[tokens attended (>= 1), shared pages to skip, page table...]``;
with groups, rows ``R0 + g`` (``R0 = rows // 2``) = group g: ``[slots in it, shared full pages, their page ids...,
then its slot ids at column 2 + W]``.

Exact: every query attends to exactly the tokens ``[0, lens[b])`` of its own slot, fp32 scores and softmax, the
probabilities rounded to the value dtype before the value product (as flash / flex decoding do); the cascade only
splits the same sum in two and merges it as split-KV decoding merges its splits.

**Sliding windows and rings** (Gemma-4's sliding layers, :mod:`kvt.models.gemma4_decode`): ``window`` W > 0 = a query
attends only to its slot's last W tokens ``[lens[b] - W, lens[b])`` (the kernels start at that window's first chunk and
mask the tokens before it); ``ring`` R > 0 = the slot's table holds R pages used circularly (token t at page
``table[b, (t // PAGE) % R]``), so a sliding layer keeps a fixed R pages per slot whatever its length (R = :func:`ring`:
every window of W tokens fits). Head dims above 256 read 32-token chunks (the key / value tiles stay in shared memory).
"""

from __future__ import annotations

import functools

import torch
from torch import Tensor

__all__ = ["PAGE", "decode_attention", "fast", "gather_pages", "gather_tokens", "group_slots", "ring", "splits_for",
           "write_tokens"]

PAGE = 128                  # tokens per page (= the 128-column KV block every decode kernel reads)
CHUNK = 64                  # tokens per inner kernel step (two per page: 16 KB key tiles fit every recent GPU)
GROUP_ROWS = 64             # query rows one shared-prefix program holds (slots x query heads per KV head)


@functools.cache
def splits_for(batch: int, n_kv: int, device: torch.device) -> int:
    """KV splits per (slot, kv head): enough programs for two per SM (the device's own count), at most 64."""
    if device.type != "cuda":
        return 1
    sms = torch.cuda.get_device_properties(device).multi_processor_count
    return max(1, min(64, -(-2 * sms // max(1, batch * n_kv))))


def group_slots(n_q: int, n_kv: int) -> int:
    """Slots per shared-prefix group: as many as fit :data:`GROUP_ROWS` query rows of one KV head."""
    return max(1, GROUP_ROWS // (n_q // n_kv))


def ring(window: int) -> int:
    """Pages of a sliding ring of window ``window``: the fewest R whose circular pages hold every window of
    ``window`` consecutive tokens ((R - 1) * PAGE + 1 >= window: the newest page may hold a single token)."""
    return -(-(window - 1) // PAGE) + 1


def gather_tokens(pool: Tensor, pages: Tensor, lo: int, n: int, ring: int = 0) -> Tensor:
    """Tokens ``[lo, n)`` of a slot whose page row is ``pages`` (circular over ``ring`` pages when > 0), as
    ``[1, n_kv, n - lo, D]`` contiguous (a copy)."""
    t = torch.arange(lo, n, device=pages.device)
    idx = t // PAGE
    if ring:
        idx = idx % ring
    g = pool[pages[idx].long().to(pool.device), :, (t % PAGE).to(pool.device)]          # [m, n_kv, D]
    return g.transpose(0, 1)[None].contiguous()


def _chunk(dp: int) -> int:
    """Tokens per inner kernel step for padded head dim ``dp``: :data:`CHUNK`, halved above 256 (512-wide heads)."""
    return CHUNK if dp <= 256 else CHUNK // 2


def gather_pages(pool: Tensor, pages: Tensor, n: int) -> Tensor:
    """The first ``n`` tokens of a slot whose page list is ``pages`` [>= ceil(n / PAGE)], as ``[1, n_kv, n, D]``
    contiguous (a copy: for the prefix of a refill forward)."""
    k = -(-n // PAGE)
    g = pool[pages[:k].long()]                                 # [k, n_kv, PAGE, D]
    return g.transpose(0, 1).reshape(1, g.shape[1], k * PAGE, g.shape[3])[:, :, :n].contiguous()


def fast(device: torch.device | str | None = None, *, wide: bool = False) -> bool:
    """The Triton kernels run on ``device`` (default: the current CUDA device): CUDA, Triton importable, and the
    once-per-process check against the reference passed (``kvt.models.kernels``); else the gathered-keys path, which
    syncs and so cannot be captured in a CUDA graph. ``wide`` = the sliding-window / ring / wide-head variants
    (:func:`_check_wide`), checked on their own."""
    from kvt.models.kernels import decide

    if not torch.cuda.is_available() or _triton() is None:
        return False
    dev = device if device is not None else "cuda"
    if wide:
        return decide("triton paged decode (window, ring, wide heads)", dev, _check_wide)
    return decide("triton paged decode", dev, _check)


def decode_attention(q: Tensor, pool_k: Tensor, pool_v: Tensor, meta: Tensor, scale: float, *, window: int = 0,
                     ring: int = 0) -> Tensor:
    """Attention of one token per slot (module doc). ``q`` [B, Hq, D]; ``pool_k`` / ``pool_v`` [P, n_kv, PAGE, D];
    ``meta`` [B or 2 * slots, C] int32 (module doc); ``window`` / ``ring`` (module doc; 0 = none; no shared-prefix
    groups with either). Returns [B, Hq, D] in ``q.dtype``."""
    if (window or ring) and meta.shape[0] > q.shape[0]:
        raise ValueError("sliding-window / ring attention takes no shared-prefix groups")
    if q.is_cuda and fast(q.device, wide=bool(window or ring or q.shape[-1] > 128)):
        return _cuda(q, pool_k, pool_v, meta, scale, window, ring)
    return _reference(q, pool_k, pool_v, meta, scale, window, ring)


def _check(dev: torch.device) -> str | None:
    """``kvt.models.kernels`` check of the Triton path on ``dev`` against :func:`_reference`: 4 slots of 1 to 356
    tokens (8 query heads on 2 KV heads, head dim 128), two of them sharing a 2-page prefix, decoded without and with
    the shared-prefix group (cascade); then a one-token :func:`write_tokens` vs indexed writes."""
    from kvt.models.kernels import close

    gen = torch.Generator().manual_seed(0)
    hq, hk, d, spg = 8, 2, 128, group_slots(8, 2)
    w = 3                                                   # page-table columns per slot
    pool_k, pool_v = (torch.randn(8, hk, PAGE, d, generator=gen).to(dev, torch.bfloat16) for _ in range(2))
    meta = torch.zeros(8, 2 + w + spg, dtype=torch.int32)
    for b, (n, skip, pages) in enumerate(((296, 2, (1, 2, 3)), (356, 2, (1, 2, 4)), (200, 0, (5, 6)), (1, 0, (7,)))):
        meta[b, 0], meta[b, 1] = n, skip
        meta[b, 2:2 + len(pages)] = torch.tensor(pages, dtype=torch.int32)
    meta[4, :4] = torch.tensor([2, 2, 1, 2], dtype=torch.int32)          # group 0: slots 0, 1 share pages 1, 2
    meta[4, 2 + w:4 + w] = torch.tensor([0, 1], dtype=torch.int32)
    meta = meta.to(dev)
    q = torch.randn(4, hq, d, generator=gen).to(dev, torch.bfloat16)
    ref = _reference(q, pool_k, pool_v, meta, 0.088)
    for rows, what in ((meta[:4].clone(), "own pages"), (meta, "shared-prefix groups")):
        if what == "own pages":
            rows[:, 1] = 0
        bad = close(_cuda(q, pool_k, pool_v, rows, 0.088), ref, 2e-2)
        if bad is not None:
            return f"decode ({what}): {bad}"
    k, v = (torch.randn(4, hk, 1, d, generator=gen).to(dev, torch.bfloat16) for _ in range(2))
    page = torch.tensor([[3], [4], [6], [7]], device=dev)
    off = torch.tensor([[40], [100], [72], [1]], device=dev)
    fast_k, fast_v = pool_k.clone(), pool_v.clone()
    _write_cuda(fast_k, fast_v, k, v, page, off)
    pool_k[page, :, off], pool_v[page, :, off] = k.transpose(1, 2), v.transpose(1, 2)
    torch.cuda.synchronize(dev)
    if not (torch.equal(fast_k, pool_k) and torch.equal(fast_v, pool_v)):
        return "write_tokens differs from indexed writes"
    return None


def _check_wide(dev: torch.device) -> str | None:
    """``kvt.models.kernels`` check of the window / ring / wide-head variants on ``dev`` against :func:`_reference`
    (Gemma-4's shapes): head dim 256, 2 query heads per KV head, window 300 over a 4-page ring (slots of 1 to 900
    tokens, so the window wraps the ring); head dim 512, 8 query heads per KV head, no window (slots of 1 to 700)."""
    from kvt.models.kernels import close

    gen = torch.Generator().manual_seed(1)
    for d, hk, g, window, lens in ((256, 2, 2, 300, (900, 301, 37, 1)), (512, 1, 8, 0, (700, 129, 2, 1))):
        r = ring(window) if window else 0
        cols = r if r else -(-max(lens) // PAGE)
        pages = 1 + len(lens) * cols
        pool_k, pool_v = (torch.randn(pages, hk, PAGE, d, generator=gen).to(dev, torch.bfloat16) for _ in range(2))
        meta = torch.zeros(len(lens), 2 + cols, dtype=torch.int32)
        for b, n in enumerate(lens):
            meta[b, 0] = n
            meta[b, 2:] = torch.arange(1 + b * cols, 1 + (b + 1) * cols, dtype=torch.int32)
        meta = meta.to(dev)
        q = torch.randn(len(lens), hk * g, d, generator=gen).to(dev, torch.bfloat16)
        ref = _reference(q, pool_k, pool_v, meta, 0.06, window, r)
        bad = close(_cuda(q, pool_k, pool_v, meta, 0.06, window, r), ref, 2e-2)
        if bad is not None:
            return f"decode (head dim {d}, window {window}, ring {r}): {bad}"
    return None


def _reference(q: Tensor, pool_k: Tensor, pool_v: Tensor, meta: Tensor, scale: float, window: int = 0,
               ring: int = 0) -> Tensor:
    """The same attention on gathered keys, slot by slot (CPU and devices without Triton)."""
    b, hq, d = q.shape
    hk = pool_k.shape[1]
    out = torch.empty_like(q)
    lens = meta[:b, 0].tolist()
    for i in range(b):
        n = int(lens[i])
        lo = max(0, n - window) if window else 0
        k = gather_tokens(pool_k, meta[i, 2:], lo, n, ring)[0].float()     # [n_kv, n - lo, D]
        v = gather_tokens(pool_v, meta[i, 2:], lo, n, ring)[0]
        s = (q[i].float().reshape(hk, hq // hk, d) @ k.transpose(1, 2)) * scale   # [n_kv, G, n]
        p = torch.softmax(s, dim=-1).to(v.dtype)
        out[i] = (p.float() @ v.float()).reshape(hq, d).to(q.dtype)
    return out


@functools.cache
def _triton():  # noqa: ANN202 - the triton module, or None
    try:
        import triton  # noqa: F401
    except ImportError:
        return None
    _kernels()
    return triton


@functools.cache
def _kernels():  # noqa: ANN202
    import triton
    import triton.language as tl

    @triton.jit
    def online(q, K, V, offs, tok, dm, m, l, acc, qk_scale, IEEE: tl.constexpr):
        """One key / value tile (live tokens ``tok``, head dims ``dm``) into the running (max, sum, acc) of the query
        rows ``q`` (base-2 softmax)."""
        live = tok[:, None] & dm[None, :]
        k = tl.load(K + offs, mask=live, other=0.0)
        if IEEE:
            sc = tl.dot(q, tl.trans(k), input_precision="ieee")
        else:
            sc = tl.dot(q, tl.trans(k))
        sc = tl.where(tok[None, :], sc * qk_scale, float("-inf"))
        m_new = tl.maximum(m, tl.max(sc, 1))
        alpha = tl.exp2(m - m_new)
        p = tl.exp2(sc - m_new[:, None])
        v = tl.load(V + offs, mask=live, other=0.0)
        if IEEE:
            pv = tl.dot(p.to(v.dtype), v, input_precision="ieee")
        else:
            pv = tl.dot(p.to(v.dtype), v)
        return m_new, l * alpha + tl.sum(p, 1), acc * alpha[:, None] + pv

    @triton.jit
    def own_kernel(Q, K, V, META, O, PM, PL, PO, s_qb, s_qh, s_kp, s_kh, s_kt, s_mb, s_ob, s_oh, scale,
                   G: tl.constexpr, GP: tl.constexpr, D: tl.constexpr, DP: tl.constexpr, PAGE: tl.constexpr,
                   BN: tl.constexpr, SPLITS: tl.constexpr, S_TOT: tl.constexpr, DIRECT: tl.constexpr,
                   IEEE: tl.constexpr, WIN: tl.constexpr, RING: tl.constexpr):
        b = tl.program_id(0)
        hk = tl.program_id(1)
        s = tl.program_id(2)
        n = tl.load(META + b * s_mb)
        cpp: tl.constexpr = PAGE // BN
        first = tl.load(META + b * s_mb + 1) * cpp                # chunks of shared pages (read by the group)
        lo = n * 0
        if WIN > 0:                                              # a sliding window: the slot's last WIN tokens
            lo = tl.maximum(n - WIN, 0)
            first = tl.maximum(first, lo // BN)
        n_chunks = tl.cdiv(n, BN)
        per = tl.cdiv(n_chunks - first, SPLITS)
        c0 = first + s * per
        c1 = tl.minimum(c0 + per, n_chunks)
        g = tl.arange(0, GP)
        d = tl.arange(0, DP)
        t = tl.arange(0, BN)
        gm = g < G
        dm = d < D
        heads = hk * G + g
        q = tl.load(Q + b * s_qb + heads[:, None] * s_qh + d[None, :], mask=gm[:, None] & dm[None, :], other=0.0)
        m = tl.full([GP], float("-inf"), tl.float32)
        l = tl.zeros([GP], tl.float32)
        acc = tl.zeros([GP, DP], tl.float32)
        for c in range(c0, c1):
            pi = c // cpp
            if RING > 0:                                         # circular page table
                pi = pi % RING
            page = tl.load(META + b * s_mb + 2 + pi).to(tl.int64)
            offs = page * s_kp + hk * s_kh + (c % cpp) * BN * s_kt + t[:, None] * s_kt + d[None, :]
            pos = c * BN + t
            tok = (pos < n) & (pos >= lo)                          # a page's tail past the slot's tokens: never read
            m, l, acc = online(q, K, V, offs, tok, dm, m, l, acc, scale * 1.4426950408889634, IEEE)
        if DIRECT:
            tl.store(O + b * s_ob + heads[:, None] * s_oh + d[None, :], (acc / l[:, None]).to(O.dtype.element_ty),
                     mask=gm[:, None] & dm[None, :])
        else:
            row = (b * (tl.num_programs(1) * G) + heads) * S_TOT + s      # PM / PL [B, Hq, S]; PO [B, Hq, S, DP]
            tl.store(PM + row, m, mask=gm)
            tl.store(PL + row, l, mask=gm)
            tl.store(PO + row[:, None] * DP + d[None, :], acc, mask=gm[:, None])

    @triton.jit
    def group_kernel(Q, K, V, META, PM, PL, PO, s_qb, s_qh, s_kp, s_kh, s_kt, s_mb, row0, n_kv, scale,
                     G: tl.constexpr, SPG: tl.constexpr, MB: tl.constexpr, W: tl.constexpr, D: tl.constexpr,
                     DP: tl.constexpr, PAGE: tl.constexpr, BN: tl.constexpr, OWN: tl.constexpr, SPLITS: tl.constexpr,
                     S_TOT: tl.constexpr, IEEE: tl.constexpr):
        grp = tl.program_id(0)
        hk = tl.program_id(1)
        s = tl.program_id(2)
        gr = META + (row0 + grp) * s_mb
        ns = tl.load(gr)
        cpp: tl.constexpr = PAGE // BN
        n_chunks = tl.load(gr + 1) * cpp
        per = tl.cdiv(n_chunks, SPLITS)
        c0 = s * per
        c1 = tl.minimum(c0 + per, n_chunks)
        r = tl.arange(0, MB)
        si = r // G
        valid = (si < ns) & (si < SPG)
        slot = tl.load(gr + 2 + W + si, mask=valid, other=0)
        heads = hk * G + r % G
        d = tl.arange(0, DP)
        t = tl.arange(0, BN)
        dm = d < D
        q = tl.load(Q + slot[:, None] * s_qb + heads[:, None] * s_qh + d[None, :], mask=valid[:, None] & dm[None, :],
                    other=0.0)
        m = tl.full([MB], float("-inf"), tl.float32)
        l = tl.zeros([MB], tl.float32)
        acc = tl.zeros([MB, DP], tl.float32)
        tok = t < BN                                               # full pages: every token is live
        for c in range(c0, c1):
            page = tl.load(gr + 2 + c // cpp).to(tl.int64)
            offs = page * s_kp + hk * s_kh + (c % cpp) * BN * s_kt + t[:, None] * s_kt + d[None, :]
            m, l, acc = online(q, K, V, offs, tok, dm, m, l, acc, scale * 1.4426950408889634, IEEE)
        row = (slot * (n_kv * G) + heads) * S_TOT + OWN + s
        tl.store(PM + row, m, mask=valid)
        tl.store(PL + row, l, mask=valid)
        tl.store(PO + row[:, None] * DP + d[None, :], acc, mask=valid[:, None])

    @triton.jit
    def merge_kernel(PM, PL, PO, O, META, s_mb, s_ob, s_oh, HQ, D: tl.constexpr, DP: tl.constexpr,
                     OWN: tl.constexpr, S_TOT: tl.constexpr, SP: tl.constexpr):
        r = tl.program_id(0)                                     # b * Hq + h
        s = tl.arange(0, SP)
        d = tl.arange(0, DP)
        grouped = tl.load(META + (r // HQ) * s_mb + 1) > 0
        sm = (s < OWN) | ((s < S_TOT) & grouped)
        m = tl.load(PM + r * S_TOT + s, mask=sm, other=float("-inf"))
        l = tl.load(PL + r * S_TOT + s, mask=sm, other=0.0)
        w = tl.exp2(m - tl.max(m, 0))                            # an empty split (m = -inf) weighs 0
        acc = tl.load(PO + (r * S_TOT + s)[:, None] * DP + d[None, :], mask=sm[:, None], other=0.0)
        o = tl.sum(acc * w[:, None], 0) / tl.sum(l * w, 0)
        tl.store(O + (r // HQ) * s_ob + (r % HQ) * s_oh + d, o.to(O.dtype.element_ty), mask=d < D)

    @triton.jit
    def write_kernel(K, V, KN, VN, PG, OF, s_kp, s_kh, s_kt, s_nb, s_nh, s_vb, s_vh, D: tl.constexpr,
                     DP: tl.constexpr):
        b = tl.program_id(0)
        h = tl.program_id(1)
        d = tl.arange(0, DP)
        dm = d < D
        dst = tl.load(PG + b).to(tl.int64) * s_kp + h * s_kh + tl.load(OF + b) * s_kt + d
        tl.store(K + dst, tl.load(KN + b * s_nb + h * s_nh + d, mask=dm), mask=dm)
        tl.store(V + dst, tl.load(VN + b * s_vb + h * s_vh + d, mask=dm), mask=dm)

    return own_kernel, group_kernel, merge_kernel, write_kernel


def write_tokens(pool_k: Tensor, pool_v: Tensor, k: Tensor, v: Tensor, page: Tensor, off: Tensor) -> None:
    """Write token q of row b (``k`` / ``v`` [B, n_kv, Q, D]) at page ``page[b, q]``, offset ``off[b, q]`` of the
    pools: one Triton kernel for keys and values of a one-token step on CUDA (:func:`fast`), indexed writes
    otherwise."""
    if k.is_cuda and k.shape[2] == 1 and k.stride(-1) == v.stride(-1) == 1 and fast(k.device):
        _write_cuda(pool_k, pool_v, k, v, page, off)
        return
    pool_k[page, :, off] = k.transpose(1, 2)
    pool_v[page, :, off] = v.transpose(1, 2)


def _write_cuda(pool_k: Tensor, pool_v: Tensor, k: Tensor, v: Tensor, page: Tensor, off: Tensor) -> None:
    d, kernel = k.shape[3], _kernels()[3]
    with torch.cuda.device(k.device):     # Triton launches on the CURRENT device: a layer on GPU 1 needs GPU 1
        kernel[(k.shape[0], k.shape[1])](pool_k, pool_v, k, v, page, off, *pool_k.stride()[:3], *k.stride()[:2],
                                         *v.stride()[:2], D=d, DP=1 << (d - 1).bit_length(), num_warps=1)


def _cuda(q: Tensor, pool_k: Tensor, pool_v: Tensor, meta: Tensor, scale: float, window: int = 0,
          ring: int = 0) -> Tensor:
    with torch.cuda.device(q.device):     # Triton launches on the CURRENT device (a model over several GPUs)
        return _cuda_on_device(q, pool_k, pool_v, meta, scale, window, ring)


def _cuda_on_device(q: Tensor, pool_k: Tensor, pool_v: Tensor, meta: Tensor, scale: float, window: int = 0,
                    ring: int = 0) -> Tensor:
    own_kernel, group_kernel, merge_kernel, _ = _kernels()
    b, hq, d = q.shape
    _, hk, page, _ = pool_k.shape
    if pool_v.stride() != pool_k.stride() or pool_k.stride(-1) != 1 or q.stride(-1) != 1 or meta.stride(-1) != 1:
        raise ValueError("paged attention needs unit-stride head dims and keys / values of one layout")
    g, dev = hq // hk, q.device
    gp, dp = max(16, 1 << (g - 1).bit_length()), 1 << (d - 1).bit_length()
    own = splits_for(b, hk, dev)
    grouped = meta.shape[0] > b
    shared = splits_for(max(1, b // 8), hk, dev) if grouped else 0   # about 8 slots per document group
    s_tot = own + shared
    out = torch.empty_like(q)
    direct = s_tot == 1
    pm, pl, po = (out, out, out) if direct else (
        torch.empty(b, hq, s_tot, device=dev, dtype=torch.float32),
        torch.empty(b, hq, s_tot, device=dev, dtype=torch.float32),
        torch.empty(b, hq, s_tot, dp, device=dev, dtype=torch.float32))
    common = dict(D=d, DP=dp, PAGE=page, BN=_chunk(dp), S_TOT=s_tot, IEEE=q.dtype == torch.float32, num_warps=4,
                  num_stages=2)
    own_kernel[(b, hk, own)](q, pool_k, pool_v, meta, out, pm, pl, po, q.stride(0), q.stride(1), *pool_k.stride()[:3],
                             meta.stride(0), out.stride(0), out.stride(1), scale, G=g, GP=gp, SPLITS=own,
                             DIRECT=direct, WIN=int(window), RING=int(ring), **common)
    if grouped:
        spg = group_slots(hq, hk)
        group_kernel[(b, hk, shared)](q, pool_k, pool_v, meta, pm, pl, po, q.stride(0), q.stride(1),
                                      *pool_k.stride()[:3], meta.stride(0), meta.shape[0] // 2, hk, scale, G=g,
                                      SPG=spg, MB=max(16, 1 << (spg * g - 1).bit_length()),
                                      W=meta.shape[1] - 2 - spg, OWN=own, SPLITS=shared, **common)
    if not direct:
        merge_kernel[(b * hq,)](pm, pl, po, out, meta, meta.stride(0), out.stride(0), out.stride(1), hq, D=d, DP=dp,
                                OWN=own, S_TOT=s_tot, SP=max(2, 1 << (s_tot - 1).bit_length()), num_warps=1)
    return out
