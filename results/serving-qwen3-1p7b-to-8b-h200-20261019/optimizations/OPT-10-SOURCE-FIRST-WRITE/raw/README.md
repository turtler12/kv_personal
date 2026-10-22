# OPT-10 raw artifacts

- `opt10_source_first_write_probe.py`: standalone, default-off H200 comparison
  probe. Its first-write guard accepts rank-4 Qwen HND K/V views with unit stride
  in the last dimension. It does not modify runtime service code.
- `opt10-source-first-write.json`: result copied from
  `root@31.24.80.57:15018:/opt/opt10-source-first-write.json` using
  `~/.ssh/id_ed25519` on 2026-10-21 local time (2026-10-22 UTC).

The JSON reports all exactness gates passing at 32 and 13,350 source tokens. It
is evidence for the rejection recorded in `../RESULT.md`, because the
13,350-token end-to-end wall p50 regressed despite a source-prefill improvement.
