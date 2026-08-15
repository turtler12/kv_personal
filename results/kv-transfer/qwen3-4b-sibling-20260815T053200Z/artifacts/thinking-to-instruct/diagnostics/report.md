# KV Transfer Diagnostic Narrative

Schema: `kv-transfer-diagnostic-report/v1`

Recommended branch: `intervention_pending`

## 1. artifact_readiness

- Hypothesis: A diagnostic narrative can only make claims backed by completed measured artifacts.
- Observation: Replay status is 'complete'; no intervention artifact was supplied.
- Decision: Proceed with completed-measurement claims only.

## 2. k_replay_selection

- Hypothesis: Selected k should improve paired multistep KL against the explicit replay baseline.
- Observation: Selected k=8 is compared to baseline k=8 with paired multistep KL aggregate: selected mean=0.08493628251124594, baseline mean=0.08493628251124594, paired delta=0.0.
- Decision: Replay does not support selection_fix; selected k is unchanged, non-improving, or lacks a paired multistep KL improvement.

## 3. recommended_branch

- Hypothesis: The next research branch should follow the first unresolved failure mode.
- Observation: Replay and intervention summaries route to intervention_pending.
- Decision: intervention_pending
