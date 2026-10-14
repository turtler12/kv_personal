# Additional model image status

- Five Docker images built and exported privately; the archive passed verification
  of all five tags, runtime configurations, filesystem layers and platforms.
- Qwen72B GPU validation passed: 72 measured requests correct; 1.82× full HTTP
  speedup at approximately 7,500 context tokens. Short 512-token requests were slower.
- Llama70B GPU validation passed: 36 measured requests correct; 2.25× speedup at
  approximately 15,600 context tokens. The recovered release image has identical
  runtime content to the tested image.
- Qwen14B images and pinned-tokenizer preparation are complete. Its GPU test
  needs access to the accepted private mapper on the protected host.
- The original development endpoint was restored and independently verified ready.
- No Baseten deployment, registry publication or managed-KV contract is complete.
  Customer quality, throughput and billing savings remain unmeasured.

See [FINAL.md](FINAL.md), [image IDs](image-manifest.json),
[export manifest](export-manifest.json), and [archive checks](archive-validation.json).
