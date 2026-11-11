# Fresh τ2-Bench Checkpoint: Exact Mapped Qwen3.5-4B → Qwen3.8-27B

Date: 2026-11-11 UTC

## Result

The real exact mapped-KV deployment was exercised through the official pinned τ2 text-v1 harness.

| Domain | Trials | Passed | Reward | Termination |
|---|---:|---:|---:|---|
| Airline | 2 | 2 | 100% | Both completed normally with `user_stop` |
| Retail | 1 | 0 | 0% | Reached the bounded 20-step limit |
| Telecom | 1 | 0 | 0% | Reached the bounded 30-step limit |
| **Total** | **4** | **2** | **50%** | No infrastructure errors in the scored set |

This is a small smoke sample, not a replacement for the full 150-task benchmark. The important result is that the mapped large model can complete genuine multi-turn τ2 tasks and use domain tools, but it still becomes inefficient or loops on harder retail and telecom flows.

## Deployment tested

- Source: `Qwen3.5-4B`
- Receiver: `Qwen3.8-27B`
- Mapping: `sup1k_s2_tok`
- SlotMap digest: `fedaf565543273da`
- Generation path: `kvt_exact_mapped_cache`
- Multi-turn tools: enabled
- Source revision: `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`
- Receiver revision: `1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0`
- τ2 revision: `989d3285ae669e49503324bdb9981bf14fccedeb`
- User simulator: `openai/gpt-5.5`

The provenance endpoint was checked after the run. The mapped service remained healthy on GPUs 2-3, and protected GPUs 0-1 were unchanged.

## Trial observations

### Airline

Tasks `0` and `1` both received reward `1.0`. The model successfully used reservation and user lookup tools, preserved the environment state, and satisfied the communication scorer.

### Retail

Task `6` used real retail tools including user lookup, order lookup, item lookup, product lookup, and calculation. It did not reach a successful conclusion within 20 steps and received reward `0.0` with `max_steps`.

### Telecom

The selected mobile-data troubleshooting task used customer lookup, device detail, status-bar, airplane-mode, data-toggle, and speed-test tools. It did not reach a successful conclusion within 30 steps and received reward `0.0` with `max_steps`.

## Limitations and excluded attempts

1. This fresh checkpoint covers four scored trials only.
2. Retail and telecom were bounded after an earlier retail attempt entered a long tool loop under the default 200-step ceiling.
3. An initial retail/telecom attempt coincided with a mapped API restart and produced only `infrastructure_error`; those rows are excluded from the scored result.
4. The historical pre-repair 150-task mapped run scored `0.1467`. It was not repeated in this checkpoint, so it should not be conflated with the fresh four-task smoke score.

## Conclusion

Yes, this is the real KV-cache-mapped 4B → 27B model running official τ2-bench. The fresh result is mixed: strong on the two airline tasks, unsuccessful on the bounded retail and telecom tasks. Before launch claims, the mapped agent needs additional work on tool selection, loop termination, and long multi-step domain workflows, followed by a full 150-task rerun.
