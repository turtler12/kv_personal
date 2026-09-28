# Online target supervision review

Date: 2026-09-26

Verdict: **no blocking correctness issue found** in the new online target-supervision path.

## Reviewed invariants

- **One-forward equivalence:** `online_target_supervision` forwards the native prefix plus the teacher-forced suffix once, takes the final `len(answer_ids)` logits, and slices the same forward's KV cache back to the native-prefix length. For exact cases, the suffix includes `answer_ids[:-1]`; for natural cases it is the 64 continuation inputs. These positions match the legacy teacher-forcing labels.
- **Phi3 LongRoPE:** the path rejects the only unsafe slicing case, where a short-regime prefix is produced inside a full forward that crosses `original_max_position_embeddings`. Prefix/full sequences wholly in the short regime or wholly in the long regime use the same rotary regime. The shared cache conversion uses the model's native rotary module.
- **Natural NLL labels:** inputs are `continuation_ids[:-1]` and labels are `continuation_ids[1:]`, giving 64 inputs and 64 scored targets from the required 65-token continuation.
- **Quantization:** online prefix content follows `cache_to_content(...).to(model.dtype).float()`, matching legacy capture storage in model dtype followed by training-time float conversion.
- **Source-only provenance:** online mode requires frozen source and target artifact fingerprints, validates the source capture identity, artifact hash, immutable case payload, tensor hash, geometry, and token count, and records train/dev capture lineage hashes.
- **Data separation:** train/dev raw document digests are disjoint and natural cases additionally require disjoint article hashes. The checkpoint provenance includes both train and development documents/articles, so final protocol leakage checks exclude both.

## Non-blocking coverage notes

- The direct one-forward equivalence test uses a float32 Llama fixture. Float16 quantization is explicit in the implementation but does not have a dedicated unit test.
- Phi3 has a boundary-rejection test and separate short/long RoPE cache round-trip tests. There is no direct online-supervision equivalence test for a prefix and suffix wholly inside Phi3's long regime.

No LM/GPU execution was performed for this review.
