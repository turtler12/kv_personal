# Fresh 8K–32K context extension

The user's new request, “what were the reuslts, also increase the context size,”
authorizes this extension after the completed 1K–8K campaign. The completed final,
its report, figures and every earlier attempt remain unchanged.

Measure the already selected expanded-facts step-512 mapper at total target-token
budgets of 8,192, 16,384 and 32,768. The fresh 8K reference controls for the new
dataset. The mapper was trained only through 8K; the longer points measure context
extrapolation on synthetic eight-record recall, not general-language capability.
No retraining, checkpoint selection or quality-driven retries are part of this run.

Freeze generation seed 202610067 before outcomes. Use 64 fresh factual bases shared
across the three lengths, one preselected question per base and length (192 cases).
Keep one additional fresh smoke base separate from measurement. Exclude original
and counterfactual identities from every prior train, development, warmup, final
and historical registry, including the now-consumed original final. Keep private
case text and token arrays on the original host. Independently audit preparation.

The budget includes the actual target prefix, question suffix and reserved decode
tokens. Independently tokenize both models; record actual prefix/total lengths.
The actual Qwen configuration allows 32,768 positions with no RoPE scaling. Do not
change that configuration, truncate cases, or silently fall back to another model,
placement, precision or attention implementation. The Llama source permits 131,072
positions. Record fact positions and padding policy to bound extrapolation claims.

Run separate smoke and measured processes under one continuously inherited
campaign lock, inode 26062851. Smoke checks runtime capacity, finite logits,
geometry and output equivalence at all three lengths; low recall is a scientific
result rather than grounds to skip the measurement. Preserve runtime failures
immutably. Any required repair uses a new source/output version and is disclosed.

Measurement retains native, dense transfer, sparse transfer, wrong-source,
wrong-native, source-zero, target-zero, no-context and split-native controls, with
three paired timing repeats for native/dense/sparse and the frozen configuration.
Count fresh source prefill and cold metadata through the first answer logit.
Record exact generated IDs/text and terminal EOS where observable. Distinguish
protocol validity from quality success; retain failed long-context results.

Use only GPUs 0–3 on ubuntu@209.20.157.40 under
/home/ubuntu/cross-family-scale72-20261003. The October 6 23:29 UTC read-only check
found those GPUs idle with 81,080 MiB free each and the campaign lock available.
Recheck immediately before launch. Preserve GPU 4–7 jobs and the entire protected
host 192.222.52.111. No service stops or data transfers are needed.

New namespaces: context-extension-src-v1 and context-extension-v1. Root owns
deployment/supervision/retrieval; independent agents own preparation, evaluation
and validation. Save raw JSON, independently checked PNG/PDF figures and a separate
context-extension result report. Update the existing follow-up for this extension
only if a launched run needs continued monitoring; do not repeat the completed run.
