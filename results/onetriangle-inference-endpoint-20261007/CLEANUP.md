# Bounded cleanup plan

Scope: endpoint-owned edits only. Existing engine/API regression tests protect
behavior; tiny real-model tests protect cache reinjection, positions, token
sampling and error cleanup. Preserve unrelated changes.

1. Remove speculative canonical-request to_dict support: only Mapping is part
   of the internal contract and the HTTP adapter always returns a dict.
2. Share the new cache/decode input-device helper instead of duplicating it.
3. Populate the pinned Transformers DynamicCache with its public update API;
   remove the speculative from_legacy_cache detection/fallback branch.
4. Format the newly created modules, strengthen numeric validation, and rerun
   endpoint tests, Ruff and Pyright. Keep the preexisting research modules and
   legacy session-cache implementation unchanged.

Fallback inventory: dynamic sibling imports follow the existing hyphenated
module layout; retain. No native-prefill fallback exists. Default HTTP normal
mode is explicit schema behavior, not an error fallback. Unexpected HTTP 500s
are sanitized without hiding failure status. No new dependencies are added.

Completed: all three simplifications are applied. Final regressions: 72 passed,
13 subtests passed. Ruff and Pyright pass; whitespace and launcher shell syntax
checks pass. This was the initial local checkpoint. Upload approval was subsequently granted;
GPU boundary experiments and deployment proceeded. Current validation is in
STATUS.md and local-validation-v3.json.
