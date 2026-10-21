# ifc R3-stage1: memoize `SlotMap.digest()` (kvt/maps/artifact.py, maps owner)

**What.** `SlotMap.digest()` hashes every tensor's fp32 bytes with sha256 on each call. A stage-1 map of the canonical
pair is 2.25 GiB; one digest measured **4.2 s** on the H200 pod (sha256 runs at ~0.7 GB/s there, GPU or CPU map alike).
A fresh fit hashes the same base map 4-5 times (held-out pass, `fit()` record/log, `SlotMap.save` for the stage-1 resume
file, `SlotMap.save` of the final map when there is no stage 2) and every eval process hashes it again in `SlotMap.load`.

**Done inside stage 1's files (R3-stage1):** `kvt/fit.py` computes the base digest once per fit, `nrmse.heldout_pass`
hands its per-map digests to `select_k` (`Heldout.digest`). Remaining repeats are in `artifact.py`.

**Proposed diff (artifact.py):**
```python
    def digest(self) -> str:
        cached = self.__dict__.get("_digest")
        if cached is None:
            h = hashlib.sha256(FORMAT.encode())
            ...                                   # unchanged
            cached = h.hexdigest()[:16]
            object.__setattr__(self, "_digest", cached)   # frozen dataclass; tensors are immutable by contract
        return cached
```
and in `SlotMap.load`, after the recorded digest is verified, `object.__setattr__(m, "_digest", recorded)`.
`with_meta` / `replace` copies do not carry `_digest` (dataclasses.replace builds a new instance), so `to(dtype=...)`
copies hash afresh as today.

**Why exact:** the same digest value; only repeats are skipped. Expected gain about 8-12 s per fit and about 4 s per
map load in every eval process.
