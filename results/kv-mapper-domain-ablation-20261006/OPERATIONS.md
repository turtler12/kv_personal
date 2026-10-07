# Domain ablation execution record

The user authorized execution on October 6, 2026: “okay run on the 4 h100s”. This supersedes the earlier planning-only stop. The authorized allocation is experiments (`ubuntu@68.209.74.213`, GPUs 0/1) and lily (`ubuntu@68.209.73.165`, GPUs 0/1). Both were unoccupied at the initial live check. Work stays under `/home/ubuntu/kv-domain-ablation-20261006` on each host.

The experiment implements `.omx/plans/kv-mapper-training-domain-ablation-20261006.md`. The current stage is a controlled development pilot. The exact recipe and data receipts are frozen in `pilot-protocol-v1.json`; test evaluation and additional seeds are conditional on a valid pilot.

Both nodes use isolated task environments with the same Torch/Transformers versions and the exact pinned Qwen3-8B and Qwen3-32B snapshots. Base-model weights remain frozen in BF16. Source capture runs before the target is loaded across both GPUs. No other inventory host is involved.

The four conditions are G (50/50 FineWeb-Edu and WikiText), D (Kubernetes operations documentation), C (Python API/reference documentation), and M (equal G/D/C). Each has 48 training rows: 24 with 1,024-token prefixes and 24 with 2,048-token prefixes, each followed by 128 continuation tokens. The common evaluation panel has 12 disjoint development documents per domain. Twelve test documents per domain were sealed before training.

C was expanded for corpus availability to pinned CPython, FastAPI and HTTPX documentation. Its training composition is 38 CPython, nine FastAPI and one HTTPX row; dev and test each contain ten CPython and two FastAPI documents. The metadata records licenses, revisions, source composition, and independence limits. Documents are grouped before slicing; projects are not held out wholesale. This is not a customer-specific or held-out-organization experiment. The mixed arm has exactly 16 rows per origin domain, including eight at each length.

Independent dataset audit passed: all 86 file hashes, equal budgets, exact mixture composition, split/group/source integrity, document-index coverage, and metadata truthfulness. Metadata SHA: `4713f12c26a89295b1ae3a5ba31ba48d690df5673ae0577ed2d22ab82636c460`. File receipt SHA: `f62d46cd097ff10bed7a1c24e6b9a8a57e6d2ade0e26c8ebb08ef4bfd6ed07a8`.

The first full-model smoke at LR 1e-5 failed the loss-improvement gate. It also exposed missing gradient clipping in the smoke path. The corrected smoke matches training: AdamW, no weight decay, max gradient norm 1.0, LR 1e-6. Both 12-update checks passed: 1K loss 0.69997 → 0.40994; 2K loss 1.46763 → 0.69154. Peak allocated memory was 44.40/32.99 GiB for 1K and 48.72/34.27 GiB for 2K. No test data was involved. Raw evidence is retained in `observations/` and `collected/`.

The frozen pilot uses the same rank-64 data-independent initialization, seed 20261006, and 192 updates (four complete epochs) per arm. The loss is native-target continuation KL plus 0.02 times normalized cache MSE. Every 48 updates, the common development panel is evaluated and a checkpoint is saved. Step zero is evaluated and checkpointed too; the selected checkpoint can remain untrained if optimization makes things worse. The final step is retained independently of selection.

Runtime-v4 SHA: `e7e31c7a78c8c294d0f8dd184a53a0e275de7e7396944f1120a8d08d42ca3d3e`. The immutable `pilot-screen-v1` queues run G then D on experiments and C then M on lily. Each arm captures its 48 training records and the same 36 development records, then trains. Queues hold two-GPU leases and stop on a failing command. Initial capture times were 172 seconds for G and 168 seconds for C.

`qa-author-v1` is queued on experiments through a task-scoped dependency watcher. It starts only if that host’s G/D pilot queue succeeds. It generates short grounded QA fixtures from exactly the 36 common development documents. Admission does not depend on native-model correctness. This target-authored QA is a diagnostic, not an independent human-validated benchmark. Mapper QA evaluation and additional-seed confirmation remain conditional on the pilot.

Use `inspect_remote.py` for current status and `collect_results.py` to retain bounded JSON/log evidence locally without downloading multi-gigabyte tensors. `summarize_pilot.py` and `plot_pilot.py` summarize collected evidence. Checkpoints remain on the task hosts. No test outcome has been inspected, and no product-quality conclusion is established by setup or smoke success.
