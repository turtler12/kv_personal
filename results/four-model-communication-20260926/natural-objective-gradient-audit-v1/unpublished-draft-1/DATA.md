# Frozen audit data

`cases-v1.json` contains 32 new WikiText TRAIN articles selected with seed
`2026100104`: 16 in each established prefix bucket and eight from each half of
the frozen within-bucket Phi-prefix-token distribution. All selected article
hashes are absent from the full historical results scan, including the 2,112
natural-scale cases and 160 Phi-to-Granite cases.

The file binds Qwen and Phi token inventories, exact 64-token Phi targets,
render geometry, article identity, and a within-bucket shuffled-source
derangement. It contains source-capture declarations only; no capture, model
inference, checkpoint inspection, DEV access, upload, or job launch occurred
during preparation. `provenance-v1.json` binds the selection code, tests,
proposal, corpus, tokenizer metadata, renderer, and explicit historical cohort
files.
