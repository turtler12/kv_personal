# Frozen scalar replay

This run evaluated the original day-one Mini → Small ridge with the previously selected eight key scales and 64 value-head scales. It executed on the Inkling host CPU on 12 December 2026 UTC, stored under the local 11 December experiment date. The scales were fixed before this replay. Both keys and values are predicted in the baseline and the four main comparisons.

Six previously examined selection documents were excluded from the original ridge fit and scalar calibration. Eight global visits use 128 saved native Small query positions and 512 stride-16 key positions in each 8,192-token prefix. The native causal mask, relative-position biases and attention sink are included. No token selector runs in this experiment. Local layers and autoregressive answer generation are outside this replay.

## Measured attention output

The primary score pools squared output residuals and native energy within a document and visit, then averages the 48 document/visit scores equally.

| Cache variant | Relative output error | Change from baseline |
| --- | ---: | ---: |
| Original mapped K and V | 0.313204 | — |
| Scaled mapped K | 0.312907 | −0.095% |
| Scaled mapped V | 0.313478 | +0.088% |
| Scaled mapped K and V | 0.315173 | +0.629% |

Paired document-bootstrap 95% intervals include zero for all three changes. The exact intervals and document deltas are in summary.json. At visit 36, key scaling lowers output error from 0.25349 to 0.23731. At visit 42, it raises error from 0.35300 to 0.37237.

Key scaling reduces attention KL from 0.476176 to 0.473822. Value scaling leaves attention probabilities unchanged. The historical isolated-key comparison is reproduced, giving output error 0.163996 → 0.160166 when values are native. With mapped values, most of that average benefit disappears.

A secondary metric divides by native output energy separately for each query/head before averaging. It moves from 0.431104 to 0.487508 under key scaling. This weighting emphasizes queries with smaller native output energy. The contrast between these metrics shows heterogeneous effects and argues for checking actual paired answers before promoting a change.

## Files and reproduction

- run_replay.py runs the experiment on the host using existing verified feature shards and pinned ridge weights.
- scales.json records the frozen multipliers and their source hash.
- protocol.json records the exact input paths, source code hashes and query file hashes.
- rows.json contains all 432 measurements including identity and native-K/native-V controls.
- summary.json contains the aggregate metrics and paired document bootstrap.
- verified-inputs.json records all SHA-verified feature and model weight shards.
- verify_replay.py checks controls, membership and historical reproduction.

The remote run directory is /home/ubuntu/inkling-scalar-replay-20261211. All native identity controls score exactly zero. The baseline and isolated-key replay reproduce their archived reference measurements within 0.000001. These are offline attention measurements on previously examined documents. The separate QA lane supplies generated answers.
