# Prospective selector seed and matching contract

This amendment freezes the future H primary-capacity DEV selector before the availability audit is launched or any audit result is read. It does not authorize audit execution, cohort selection, artifact publication, model or tensor access, remote work, or GPU work. The approved proposal and inventory-reuse amendment remain unchanged.

The selector seed is exactly `2026100501`. It is selection-only and is distinct from the unchanged runtime seed `2026100222`. No audit value, model outcome, or later observation may change either seed. The selector may run only after the H availability output receives independent acceptance and the selector implementation receives independent code review.

The selector consumes only the accepted, outcome-blind H eligible inventory and a freshly revalidated complete exposure union. It must validate the neutral inventory contract, coherent cross-bucket identities, absence of outcome fields, and all case and article exclusions before and after selection. Availability output proves only feasibility; it supplies no ranking, selected assignment, or outcome signal.

For each eligible case ID `id`, define the candidate ordering key as `sha256("2026100501:dev:" + id)`, followed by `id` as the deterministic tie break. The eight groups are ordered first by prefix bucket `approximately-256`, `approximately-512`, then by Granite-prefix quartile `q1`, `q2`, `q3`, `q4`. Each group contributes slots `0` through `7` in that order.

Fill the resulting 64 slots with the same deterministic augmenting-path matching kernel accepted for the GH latent-capacity selector. Each group's candidates are visited in the fixed ordering above. Matching is global across all slots by underlying article identity, and the final assignment must contain exactly eight cases per group, 32 per bucket, 64 globally unique textual case IDs, and 64 globally unique articles. A coherent cross-bucket alias may therefore appear in the eligible inventory but may not be selected twice. Final case order is fixed group order, then the same ordering key and case-ID tie break within each group.

Wrong-source donors are frozen after matching. Within each bucket's ordered 32 selected cases, each case receives the cyclic next case as donor, wrapping the last case to the first. Every donor must have a different article identity, and donor evidence must bind recipient and donor case IDs, article identities, bucket, and frozen order.

Any insufficient stratum, failed global matching, duplicate selected case or article, exposure change, malformed or incoherent identity, outcome-bearing candidate, or invalid donor stops selection. There is no alternate seed, greedy fallback, reseeding, resampling, reordering, smaller cohort, merged stratum, alternate pool, or retry based on audit details or model outcomes. All five qualification and promotion flags remain false, and no quality, route, winner, or causal claim is permitted.
