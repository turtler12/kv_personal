# Fixed evaluation protocol for map improvements (2026-10-30; the user: "make things comparable so u dont thrash")

**Pairs and engines (one engine per pair, its fast path):**
- Qwen3.5-4B→Qwen3.8-27B: HF fast path.
- Gemma-E4B→Gemma-31B: vLLM.

**Evals (the SAME for both pairs):** gsminf@on, docmath@on, longreason@on (reason4: 16k, no retry).

**Item sets, fixed once, per eval, from the same seeded stratified walk (20 per length bucket):**
- dev: positions 1-20 per bucket (= the existing screen-20, 60 items). Used for diagnostics and development. ALREADY REUSED, so it is optimistic.
- confirm: positions 21-40 per bucket (60 items). NEVER used to choose anything (no τ, no rank, no step); only for final claims.
- Save the id lists to ~/kvwp/items/<eval>_{dev,confirm}.txt and on the pod at /root/kvt/items/.

**Baselines:** the canonical map (Qwen sup1k_s2_tok; Gemma sup1k_tad_nu4_p128_tok), decoded ONCE on dev + confirm × 3 evals per pair, on the pair's engine and hardware (B300). Reuse existing rows only if the run key, engine and hardware match. The native receiver/source rows stay as reference (label their engine/hardware).

**Rules:**
- Every arm is decoded on the SAME items as its comparison, and differs from its control by ONE knob.
- NOTHING is selected on eval items. Every fitted or calibrated parameter (incl. gains/scales) comes from GENERIC data (canonical pools / generic select docs).
- A claim = confirm-set results on all 3 evals, paired CIs vs canonical and vs the one-knob control, judged holistically (no fixed cutoffs; the user decides).
- Report engine + hardware + stage for every row.
