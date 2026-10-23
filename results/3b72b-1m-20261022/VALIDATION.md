# Whole-campaign acceptance validation

Re-run after implementation and reporting were complete.

| Requirement / public output | Final check | Observed result |
|---|---|---|
| TTFT speedup versus context | Parsed committed raw campaign JSON | 32K 8.5247×, 64K 9.3192×, 126,976 9.6365× |
| Long-context operation | Parsed native and transfer result rows | Transfer completed at 262,144 in 36.452s and 524,288 in 136.696s; native 72B OOM at both |
| Approximately 1M context | Parsed full traceback and GPU peaks from the chunked 1M attempt | Source prefill and mapping reached `decode_boundary`; first target token OOM, maximum allocation 77.80 GiB |
| Context-window claim | Checked final loader configuration | Static YaRN factor 32 multiplies 32,768 to 1,048,576 configured tokens |
| Fresh production quality | Re-ran public `kvt evaluate-benchmark` CLI with fresh cache root and exact `m128+sink1` run config | n=30 QuALITY 0.700, ContractNLI 0.600, pooled 0.650 |
| Report and evidence traceability | Re-generated every public visual, parsed all committed raw JSON, and asserted every headline value/caveat against report text | 24/24 whole-result assertions passed |
| Visual public outputs | Re-ran `python make_figures.py`, opened both PNGs through Pillow, validated both SVGs, and resolved report embeds | TTFT PNG 2641×1014; quality PNG 1767×984; both SVGs valid and non-empty |
| Campaign code | Re-ran final branch tests locally | 8/8 runner tests passed; clean worktree and `git diff --check` passed |
| GPU integration | Re-ran focused tests on the 8×H100 campaign host | 18/18 tests passed; all eight GPUs returned idle afterward |
| Public quality interface | Re-ran the exact CLI over the final fresh cache | Returned the same 0.700 and 0.600 rows |
| Deployment recommendations | Reviewed evidence level | H200, FP8-KV, and 9×H100 options remain explicitly labeled unvalidated capacity proposals |

The whole-result feedback loop was re-run over the complete final output, including work produced before this validation was defined. It passed 24/24 mapped assertions: measured TTFT rows and speedups, native OOM/transfer success at 262K and 524K, the 1M boundary failure, fresh production quality scores, report claims and caveats, both raster figures, both vector figures, and report embeds. This confirms the reported TTFT and memory boundary. It also confirms that the production quality arm is `m128+sink1`, while the raw mapper-only YaRN smoke is not shippable quality evidence.
