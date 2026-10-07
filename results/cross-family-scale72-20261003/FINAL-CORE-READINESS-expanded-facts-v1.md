# Expanded-facts fresh-final core readiness

Status: **local fail-closed draft; final data has not been accessed**.

The successor uses source namespace `expanded-facts-fresh-final-src-v1` and output
namespace `expanded-facts-fresh-final-v1`. It does not modify or create final markers in
the frozen `expanded-facts-evaluation-v1` namespace. The source bundle is exactly:

- `evaluate_expanded_facts_fresh_final_v1.py`
- `supervise_expanded_facts_fresh_final_v1.py`

The evaluator admits only the development-selected `step-00512.pt` checkpoint with SHA-256
`6862f4c1a5b83dfe325a73ba066155d4b8ba02c0af4d4667dcfe47124f03cad2`. Metadata admission
rehashes the frozen development source, accepted development evidence, canonical independent
validation, completed CPU proofs, training evidence, and selected checkpoint. It completes
before `bind_fresh_final_cases` can open `campaign-v13/data/final.json`. Both evaluator and
supervisor require the already-held `h100-campaign.lock` through
`EXPANDED_FACTS_LOCK_FD`.

The scientific body preserves the reviewed computation: 256 disclosed final cases, the same
selected checkpoint and runtime construction, unrecorded 8K warmup, fresh source prefill and
cold metadata in the inherited paired runner, three repeats with controls, 3,840 rows, and the
same 79 quality gates. Final quality is observed once and recorded; it does not select a
checkpoint, tune a parameter, trigger a retry, or determine whether the run is complete. The
scope remains synthetic eight-record recall and makes no general-language claim.

The final runtime must reproduce the accepted development placement after removing only volatile
per-device free-byte counters. Device UUIDs, the complete Hugging Face device map, source and
mapper devices, all 80 target-layer placements, and both models' `bfloat16` dtype must match; the
numerical policy must equal the accepted development policy exactly. After `DONE.json` is written,
the supervisor rehashes both immutable source bundles, the canonical independent audit, every CPU
proof, development acceptance/selection/provenance, training config and DONE, and all five
checkpoints. This is a metadata-only post-run check and deliberately does not repeat private
preparation validation.

Successful runtime artifacts are `provenance.json` and `final/{warmup-8k.json,rows.jsonl,
summary.json,DONE.json}`. Cases are never copied. `DONE.json` binds all four transferable
artifacts, the final-data hash, the exact checkpoint, counts, all 79 gate results, and the
no-selection/no-tuning declaration. The supervisor emits the single-attempt `final-supervisor`,
`final-exit`, or hashed `final-FAILED` receipt; raw logs are not part of the retrieval contract.

The core remains intentionally undeployable until these values are frozen from independently
reviewed artifacts:

- `INDEPENDENT_DEVELOPMENT_SHA256`
- the completed CPU audit source-manifest hash
- development tokenizer, checkpoint, completed-CPU, and generated-token decode proof hashes
- the new two-file source manifest and its two component hashes, which are externally bound by
  deployment operations to avoid a source-manifest hash cycle

`require_pins` rejects before the frozen evaluator is imported and before any final-data path is
opened. Root-owned deployment must retain metadata-only preflight, exact source staging, original
host admission, GPUs 0–3 with at least 74,000 MiB free each, the inherited lock for the complete
child lifetime, and immutable no-retry reservations.

The frozen evaluator's `verify_final_admission` already performs the complete training and
checkpoint verification. The successor consumes that result and then rehashes the pinned public
metadata directly; it does not call the expensive full training verifier a second or third time.
