# Opt-in sparse alignment construction

The sender, campaign, and mesh evaluator accept `--alignment-backend sparse`. It constructs only real overlap connections using the existing fast mesh planner and retains the existing mapping reducer. The default remains `reference`. Sparse transport requires research mode and cannot reuse a reference-route certificate.

Independent review passed 83 CPU tests, Ruff, Pyright, and diff checks. Tests cover defaults, construction/output parity, source-zero ordering, source-only forwarding, invalid options, and certificate bypass rejection. This is not GPU latency or model-quality qualification. CPU preparation overlap was not added to the mesh.

Keep the sender/evaluation sidecar with each cache message to identify the backend. Future frozen bundles must include and hash `mesh_alignment_fast.py`; campaign snapshots already include it. `reviewed-files.tar.gz` preserves the reviewed source/test files but is not a complete runnable bundle.
