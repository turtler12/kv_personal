# Next development experiment: preceding-record answer margin

Prospectively fixed before any new training or development result. The lower-LR
candidate completed with protocol-valid scientific rejection. Its independent
audit SHA256 is 57c78ff73758d073280deb74dca7a30a157018ea0bcbfea50ca37b5df77db805;
paired rows SHA256 is 3ee8a9964b8b499f6d4d0df2fa439f64e9642949b0299e1da445779b52b10d3a.
The selected step64 scores 498/512 on the short selector but sparse recall is
63/63/62/58 of64 at1K/2K/4K/8K. The same four quality/control gates still fail.
Final remains unused. Preserve all previous sources, checkpoints and outcomes.

Read-only analysis of the selected checkpoint's complete development rows finds
that8/10 sparse main errors predict the immediately preceding record's color.
All5/5 incorrect changed-answer wrong-source cases do so in their active swapped
context. These small, dependent, adaptively inspected development counts motivate
a hypothesis; they do not prove its cause. No development identity, question or
answer will be added to training.

Run one new immutable neighbor-margin-src-v1 / neighbor-margin-v1 candidate.
The only scientific change from lower-LR length-adaptation-v2 is a train-only
first-answer-token margin term against the immediately preceding record color.
Start afresh from the same V13step1024 checkpoint (SHA256
3129108a3321e101227efcaa7806a0ce9b7090ba60d7c34edb483ecb51a73fa5), not an adapted
checkpoint. Keep rank64 residual-only training, frozen affine and buffers,
fresh AdamW LR3.75e-6, eps1e-6, weight_decay0.001, foreach=False and clipping1.
Keep the exact enriched128-update schedule, original/counterfactual contexts,
16 questions/32 supervised answer+EOS tokens per update, CE and0.05 cache MSE,
checkpoints0/32/64/96/128, model precision, placement and numerical settings.
An independent8K smoke precedes a fresh parent reload and fresh optimizer.

For each context c, let V_c contain questions whose record has a preceding record
with a different color. Obtain both gold and negative answer token IDs using the
same suffix-boundary-aware teacher-forcing path. These frozen color answers must
each have exactly one answer token followed by EOS. Refuse distinct color strings
that share a first token, and require at least one valid pair in each context.
Skip the first record and same-color neighbors; audit both skip counts.
Counterfactual negatives are derived from its active swapped prefix.

At the first supervised answer logit, define
H_c = mean over i in V_c of max(0, 1.0 - z_i,gold + z_i,previous).
The exact update objective is
0.5 * sum over original and counterfactual c of (CE_c + 0.05*MSE_c + 0.1*H_c).
CE_c keeps its existing normalization over16 supervised tokens; MSE_c is counted
once. Contexts retain equal weight even when valid-negative counts differ.
There are no additional receiver forwards or cache captures. Margin1.0 and
weight0.1 are fixed engineering choices, not fitted optima. Do not sweep them
against these development outcomes. Report CE, MSE, equal-context hinge mean,
eligible/active counts, margins, finite gradients and reconstructable total loss.

CPU preparation must preserve the schedule bytes and independently audit all
128x2 training contexts: active-prefix ordering, exact boundary labels, token
collision refusal, eligible/skip counts and assignment/geometry hashes. Audit
outputs contain hashes and counts, not private training text or tensor payloads.
Bind the completed lower-LR rejection, policy, rationale and frozen production
sources before launch. Checkpoints and captures stay on the original209host.
Keep the h100-campaign.lock, admit only empty GPUs0–3, and preserve all other jobs.

Use the unchanged512-row selector,256 paired cases,3840 raw rows and all79 gates.
Use one selected checkpoint/configuration for quality and fresh-source/cold-metadata
paired timing, with unchanged native receiver placement. Neighbor-error recovery
is descriptive only; no gate or final firewall changes. After this one prospective
development result, preserve any rejection and assess a new hypothesis rather
than tuning the margin/weight. Final is forbidden until independent development
acceptance. These remain synthetic recall experiments, not general-language tests.
