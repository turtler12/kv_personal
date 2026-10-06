# Llama 3.1 8B → Qwen2.5 72B: results so far

The latest independently validated candidate, V13, **failed development**.
The final test remains unused. At1K/2K/4K/8K tokens, sparse transfer answered
63/61/60/57 of64 questions correctly, versus native Qwen's63/63/64/64.
Paired median time-to-first-logit savings were48.1%/64.9%/72.4%/76.2%.
At8K this is518.55ms versus2180.55ms, with89.1% versus100% accuracy.

![Quality versus context length](development-v13-quality.png)

![Time versus context length](development-v13-latency.png)

[Detailed V13 report](DEVELOPMENT-v13-RESULTS.md),
[quality PDF](development-v13-quality.pdf),
[latency PDF](development-v13-latency.pdf),
[independent audit](remote-evidence/independent-development-validation-v13.json),
and [raw paired rows](remote-evidence/campaign-v13/development/paired-rows.jsonl).

These are synthetic eight-record recall results;2K–8K extrapolate beyond V13's
1K training lengths. They do not establish general-language capability. Every
timing includes a fresh source prefill and cold metadata, using the same selected
checkpoint as quality. Native uses three H100s; transfer adds a fourth H100 for
Llama and the mapper. Timing ends at the first answer logit and excludes full
answer decoding. The report discloses the EOS-recording limitation and V13's
adaptive adoption after a failed cross-run reproducibility requirement.

The campaign continues with a prospective128-update adaptation to1K–8K training
contexts, subject to a separate8K backward memory smoke. The quality, control,
parity and speed requirements remain unchanged. See
[the next experiment plan](dev-next-iteration-analysis-v7.md) and
[the live continuation record](CONTINUATION.md).
