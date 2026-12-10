# Mini's first pre-attention projection: bounded CPU ablation

**Result: no useful held-out readout improvement; do not promote.** The extra
first-projection features slightly reduced reconstruction error but did not
improve the receiver's attention output. This was not a completed Mini1
transformer block and does not establish downstream answer quality or latency.

## Exact representation and available data

The frozen v4 collection has 128 fit and 32 calibration documents. Its dense
inputs preserve full-position Mini logical visits 5 and 11 K/V plus normalized
current/previous token embeddings: 8,704 columns. The optional hidden captures
are **Small visit5**, not Mini. Temporary per-document Mini arenas were deleted.
Retained development exports keep only the last 1,023 local K/V rows; they cannot
supply a full-position first-block-output training set.

The permitted CPU recovery reconstructs Mini **logical visit0 K/V before its
attention readout** from the saved normalized embedding:

1. Native attention RMS norm and BF16 `wk_dv` / `wv_dv` projections.
2. Static four-tap causal depthwise convolution plus residual, scaled by `1/sqrt(5)`.
3. BF16 rounding, key L2 clipping and per-head value RMS normalization.

These particular weights are BF16 without activation quantization, despite the
model-level NVFP4 configuration. Two real retained prompts × eight ranks verify
cached K/V and raw convolution histories against the native exports. Worst
relative squared error is **2.176e-7**, below the fixed **1e-4** gate. This is a
numerically validated CPU approximation, not bitwise identity. Development
examples were used only to validate arithmetic, never to fit the residual.

The new representation has only a **four-token receptive field**. It neither
executes the first local attention operation nor its MLP. A true completed Mini1
comparison would still need new full-position first-block-output captures.

## Matched experiment

Use the unchanged 128/32 document split and frozen true-Mini6 projection/global
mapper. The existing distilled baseline already uses current/previous lexical
features and fixed earlier 4/16/64/256-token averages; it is not context-free.

Fit two equal-capacity residuals on 512 evenly spaced positions per fit document:

- First K/V: fixed random 2,048→256 projection of reconstructed visit0 K/V.
- Matched control: fixed random 2,304→256 projection of current embeddings only.

Each learns a 256→64 affine correction (16,448 parameters) to the same frozen
distilled feature. Ridge is fixed at 0.1; weights are frozen before any of the 32
calibration evaluations. Six genuine Small query positions per global bank/rank
are reused with the same frozen global mapper and identical native compact
states. No labels, scores or answer tokens enter the feature producer.

Held-out means:

- True Mini6 features: feature NMSE **0**, readout NMSE **0.177049**, attention KL **1.070435**.
- Existing distilled baseline: feature NMSE **0.212296**, readout NMSE **0.175908**, KL **1.078602**.
- First-K/V residual: feature NMSE **0.210750**, readout NMSE **0.175918**, KL **1.078285**.
- Embedding-only residual: feature NMSE **0.212399**, readout NMSE **0.175894**, KL **1.078612**.

The first-K/V feature improvement is about **0.73%**, with no corresponding
readout improvement. These are native-query proxy metrics, not actual answers;
the tiny differences do not justify another QA or speed claim.

## Could it become cheap lookup-based inference?

The token-local normalized embedding→raw K/V function can be cached as a
201,024 × 2,048 BF16 vocabulary table (823,394,304 bytes, about 0.767 GiB), followed
by four-tap convolution. A separate numeric gate would still be needed for the
actual lookup implementation and its rounding.

The final projection cannot generally be moved into per-tap low-dimensional
lookups while preserving this computation: key clipping, per-head value RMS
normalization and BF16 rounding happen after convolution. Retain all 128
coordinates/head through those operations, or train and separately validate an
approximation. No algebraic or latency equivalence is claimed.

## Evidence and reproducibility

- `availability-audit.json`: saved tensor shapes, split identities and previous baselines.
- `reconstruction-gate.json`: two-prompt, eight-rank numeric gate.
- `model-provenance.json`: exact selected weight-byte hashes and pinned native source files.
- `result.json`: immutable training/validation IDs, per-document metrics and checkpoint hashes.
- Code: `kvt_vllm/inkling_first_projection.py`, `scripts/inkling_first_projection_fit.py`.
- Host checkpoint: `/home/ubuntu/quality-hillclimb-20261210/mini0-projection-ablation`.
- Frozen execution code: `/home/ubuntu/quality-hillclimb-20261210/mini0-projection-code-v4`.
- R2: `r2:onetriangle-research/inkling-2/mini-to-small/quality-hillclimb-20261210/mini0-projection-ablation`.

Two causality/shape tests, Ruff and compilation pass. The checkpoint/proof
readback verified six files with zero differences. All computation was CPU-only;
no GPU lease, model service or protected queue changed. Earlier packaging/source
pin failures stopped before training; the final v4 runtime completed the full
frozen split. The repository script has only an import-order formatting change
relative to the archived execution script; its actual SHA is recorded in result.
