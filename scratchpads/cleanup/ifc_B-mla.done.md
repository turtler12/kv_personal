# ifc_B-mla: interface notes from agent B-mla (docstring only; nothing blocks)

1. `kvt/models/base.py` `DecodeState` docstring says the MLA static buffers live in `kvt/engine/padded.py`.
   They live in `kvt/models/mla_dsa.py` (`MlaDecodeState`, returned by `MlaDsaAdapter.new_decode_state`);
   `engine/padded.py` (agent F) only drives the protocol. Proposed diff:
   - `MLA = static latent + rope-key + indexer buffers (``kvt/engine/padded.py``; no per-step DynamicCache copies).`
   + `MLA = static latent + rope-key + indexer buffers (``kvt/models/mla_dsa.py``, driven by ``kvt/engine/padded.py``;
   +  no per-step DynamicCache copies).`
2. `MlaDecodeState.step` with no active slot returns zero logits [n_slots, V]; inactive rows' logits are zeros
   (the protocol leaves them unspecified). Engines should ignore them.
