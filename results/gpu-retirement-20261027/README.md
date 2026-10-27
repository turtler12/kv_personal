# Yash and Nithya GPU retirement backup

Created and verified on 2026-10-27 before the two GPU machines' planned termination.

## Cloudflare R2 objects

| Host | Archive | Bytes | SHA-256 |
|---|---|---:|---|
| Yash (`82.70.210.241`) | `r2:onetriangle-research/backups/gpu-retirement/2026-10-27/yash/yash-retirement-20261027.tar.zst` | 2,953,843,794 | `28790762c7f10ff7e86aba1d8440d838d28dbab42e4556672fe9bbfda8cdbace` |
| Nithya (`192.222.58.253`) | `r2:onetriangle-research/backups/gpu-retirement/2026-10-27/nithya/nithya-retirement-20261027.tar.zst` | 1,709,699,101 | `75a725f6937420cdae2325d8ff5741f3202f2f3d366822ce1ab108e2a89f0b94` |

Each R2 directory also contains the archive's `.sha256` sidecar and a per-file SHA-256 manifest. Both archives were read back in full from R2 and produced the exact source SHA-256 shown above.

## Yash contents

- All `/home/ubuntu/OT/kvt` mapper outputs, evaluation caches, run configs, and result tables, excluding only the reproducible mapper `_base_cache`.
- A verified, complete Git bundle for `/home/ubuntu/kv_cache` at commit `b272220b7be273e59c9c618ba5b84b6d536ba3d2`.
- Important unique mapper weights include:
  - `mapper-k2-l0.01-s16-std0-17c640ae548a-ridge_distill.safetensors`
  - `mapper-k2-l0.01-s16-std0-2757de4fa3c3-ridge_distill.safetensors`

Excluded as reproducible: Hugging Face model/data caches, the mapper base cache, and the Python environment.

## Nithya contents

- `/home/ubuntu/qwen-linearity/results`, including the unique `paired-16-4-8-1k.pt` and `paired-6-2-4.pt` tensors.
- Reasoning corpus, policy shards, logs, work files, source snapshots, and `qwen-current-code.tgz`.
- `qwen35_newmapper_artifacts` and `qwen35_newmapper_bench_20261021`.

Excluded as reproducible: the 70 GB public model cache and the Python environment.

## Final safety check

- Yash: all 8 GPUs at `0 MiB`, `0%`; no training or evaluation processes.
- Nithya: GH200 at `1 MiB`, `0%`; no training or evaluation processes.
- No important files changed after the archives were created.

## Restore

```bash
rclone copy r2:onetriangle-research/backups/gpu-retirement/2026-10-27/yash .
rclone copy r2:onetriangle-research/backups/gpu-retirement/2026-10-27/nithya .
sha256sum -c yash-retirement-20261027.tar.zst.sha256
sha256sum -c nithya-retirement-20261027.tar.zst.sha256
tar --zstd -xf yash-retirement-20261027.tar.zst
tar --zstd -xf nithya-retirement-20261027.tar.zst
```
