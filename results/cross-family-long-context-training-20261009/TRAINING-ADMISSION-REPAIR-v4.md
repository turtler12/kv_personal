# Training admission repair, v4

The full public capacity-v9 ladder completed all five budgets on 10 October.
The first training-v3 smoke failed CPU admission before its phase reservation,
CUDA initialization, private training-case loading or any training update.
All five capacity budgets and the failed training attempt remain immutable.

The trainer verified preparation before replaying capacity qualification.
Preparation lives under a separate immutable source directory. Its loader left
that directory on `sys.path` and its flat helper modules in `sys.modules`.
Later qualification correctly rejected a helper whose bytes matched but whose
source directory did not. Controller-v3 imported qualification before preparation,
which masked the real worker's order in the previous CPU preflight.

Trainer-v8 isolates the six declared preparation helper modules for the duration
of wrapper loading, then restores the exact previous path and module state,
including explicit `None` import blockers. The returned wrapper retains its own
preparation-module references. Preparation still precedes capacity admission.
Strict capacity/qualification source-origin and digest checks are unchanged.

Controller-v4 executes preparation before importing/replaying qualification in a
fresh CUDA-hidden subprocess. It binds the completed capacity-v9 proof and the
failed-v3 terminal/launch/source evidence, requires the old processes to be gone
and phase outputs absent, and uses entirely new template/source/output/launch
namespaces. Its supervisor retains fresh host/occupancy checks and nine exclusive
leases (campaign plus eight GPUs). The one approved selected parent stays on the
A100 host; this repair deploys public source text only.

## Validation before deployment

- The genuine separate-source-directory regression reproduces the v7 rejection
  and passes with v8 in a fresh subprocess, with CUDA uninitialized.
- Success/failure tests verify exact import-state restoration.
- Root's focused final run: 20 tests and 14 subtests passed (trainer-v8 plus
  capacity-verifier-v4). The author's combined pre-sentinel run passed 38 tests
  and 20 subtests; the final four loader tests passed after the sentinel fix.
- Ruff passed and Pyright reported zero errors for the new loader/test.
- AST comparison found only `_load_module`, `admission_source_inventory` and
  `runtime_source_provenance` changed; the latter two update trainer identity.
  Every scientific function is AST-identical to trainer-v7.
- Template-v8 retains all 67 v7 donor source files byte for byte, adds the two v8
  files, and replaces only the namespace manifest. Config-v4 preserves every
  old command and flag after reversing the declared namespace substitutions;
  the sole added config field pins the actual completed capacity DONE.

Trainer-v8 SHA `d89a2c922fbe4f68988f3c61e2db20fdbb9978ff179b50bfef4d58ba00d6a374`.
Test SHA `8ce038e22cddd6915fd9be27d312d79589de455611b4caec814dfa68f77d9146`.
Template manifest SHA `2cddcfc43612d9c2c68b69555fa4b49f04a670c11f8b0929dfefa1046bcf5606`.
Config SHA `c0bb35a35f8381da785e57212bd4224785a653cb4854add8751ae2791c90eb69`.
Capacity DONE SHA `5d22874980e636fab8c9f78c1bbad218144972f6e7d41af088a0c3ed7108c21b`.

Completed original-host metadata is in
`capacity-v9-training-v3-terminal-evidence-v1/`, with retrieval receipt SHA
`38833187a722a9ef8de36449fc50006c2a9f5501bc3941dbc6e419bf3704ec91`.
Its reviewed 20-file allowlist contains no private cases, checkpoint or tensor
payload. See the latest CONTINUATION entry for actual successor launch state;
this document alone does not claim a launch or completed scientific results.
