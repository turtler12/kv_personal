# Evaluation v2 admission failure and v3 repair

The lower-LR candidate completed its separate 8K smoke and all128 training
updates. Its evaluation supervisor2536292 stopped during CPU metadata admission,
before loading models or evaluating a question. Preserve this failed attempt.
At remote time1791189121.3015 its PID, output directory, worker log/exit,
supervisor JSON and final artifacts were all absent.

`verify_completed_training` compares the independent preparation audit's
`predecessor_rejection_sha256` dictionary with six policy hashes. The audit
actually emits five rejection hashes; the sixth (the unchanged predecessor
schedule) is emitted separately as `predecessor_schedule_sha256`. The supervisor
already independently verifies this separate field against the actual schedule.
Thus equal valid evidence is rejected because the expected dictionary has an
extra key. No checkpoint, data, quality or timing failure occurred.

Repair in new immutable `length-adaptation-evaluation-src-v3`, writing only to
`length-adaptation-evaluation-v3`. Keep the five-key dictionary comparison and
the exact separate schedule check. Bind the failed v2 source, launch and log and
require absence of any v2 GPU output. Reuse all five completed length-adaptation-v2
checkpoints. No retraining, model placement, precision, selection, quality/control
gate, timing accounting or final-data change is permitted.

Failed source manifest SHA256:
477c9e86305af19f618b41a1121e7f14649602acc1da282ab3d0f478eade5173.
Remote launch receipt SHA256:
5e9d688e1209aee86e86274113fe6afa60bee2fc5b8343085f7be0209b9111b5.
Supervisor log SHA256:
2146ea87c22fd28ed9fc21e69ec746472aa0ce36aa5f6b944777d1c61664d232.

Exact bytes are retained under
`remote-evidence/length-adaptation-evaluation-v2-admission-failure/` and bound by
`remote-evidence/length-adaptation-evaluation-v2-admission-failure-transfer-manifest.json`.
The earlier local launch receipt is semantically identical but has one extra
trailing newline; it is preserved rather than overwritten.

Regression coverage must use the real preparation audit structure and reject
changed nested rejection hashes, changed separate schedule hashes, extra nested
keys, missing source/failure bindings and any existing v2 GPU artifacts. The
fresh final remains unused and requires independently accepted development.

## Repair verification and launch

V3 sources were frozen after22 new/inherited tests, Ruff/Pyright, compilation and
independent review. Full original-host CPU preflight passed on all actual evidence
and five checkpoint tensor states; receipt SHA
e42392a8dc7da475f8bad95dda3d214d6199efa4585e27ebf76aa29def8cfac0.
Development was launched once at1791191869.5746257, supervisor2552433.
At1791191975 the single worker2552557 was running on GPUs0–3; unrelated GPU4–7
processes were preserved. No retraining or scientific protocol change occurred.
See CONTINUATION.md for the latest state and ready post-timing validation.
