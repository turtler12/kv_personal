# Continue alignment optimization

Latest: kernelprobe mps-v1 completed16rows/4warmups andexited1 afterrecordingpreservation-gatefailure. NoGPUjobactive. Independent-review-mps-v1 confirms validinventory/evidence: current-sparse4/4fail, BMM3/4fail, direct-sparse-dense-GEMM0/4fail andbit-exact vsnewandhistoricdense; everyanswerandtracepreserved. Experiment-release-mps-v1 records resourcehandoff only. Fourselectedcases do notcertifyqualityorspeed. Fullcompatibilitybenchmark planning isCPU-only; nativeparityprobe hasprioritynextGPU. Historicalrunning/preparationnotesbelowaresuperseded.

Current update (2026-09-28T18:39Z continuation): the counterfactual diagnostic finished and received an independent valid-but-insufficient evaluation; all its processes exited. `experiment-release-v2.json` authorizes resource handoff only. This kernel probe now runs as the sole GPU job: PID89303/launcher89302/assertion89304,session97561; output `kernel-probe-v1/mps-v1` (relative to the alignment folder), log/launch/exit alongside. Use **protocol-v3.json/review-v3.json/cpu-verification-v3.json** in the kernel folder. A preflight mkdir-order bug superseded v2 before launch; v2 snapshots and `preflight-failure-v2.json` remain intact. The bounded repair passed17tests and independent review; scientific selections, gates and30bindings otherwise unchanged. Inspect terminal evidence and process exit before any next GPU work. Historical preparation descriptions below are superseded by this paragraph.

**MPS-v1 is complete and FAILED its combined gates.** PID12227/launcher12224/assertion12228 exited; exit1 and all10,240rows are preserved. Independent review `benchmark-independent-review-v1.json` has zero audit errors and exactly matches the frozen score. Generated answers, token/EOS/control/source-only traces and1,728historical outputs allmatch. Numerical equivalence fails216comparisons(72per sparse arm); maxabs .25 andmaxKL .0056673251. Median paired sparse-overlap-cold/dense latency ratios:256=.965642FAIL,512=1.011789FAIL,1024=.833157PASS,16pairs each. The5%gate remainsunchanged; defaultsremainunchanged. Preserving11/16longmappedaccuracy is not recovery.

Release `alignment-release-v1.json` SHA0645b94cc12d6f91def9056021d0e20c437e43476004af7cce0e8c22bac85a9a preserves benchmark_passed=false and only permits moving to the next diagnostic. It does not certify quality. The counterfactual diagnostic now owns the GPU: supervisor67495/recipient68213/assertion68214,session25039, in `../four-model-communication-20260926/counterfactual-logit-diagnostic/mps-v2`. No further GPU experiment while that job is active. Keep this benchmark's evidence and bound sources unchanged; use the independent failure diagnosis for the next CPU implementation/test candidate.

Independent verifier `verify_benchmark_independent.py` SHA dab2e635abe122ee16a1e2ccc5d260319a0d0738c577c33c56dc93730247a3d2 passed4tests,Ruff/Pyright and recheckedall10,240unique first-logit files with8CPUthreads. ReviewSHA05bcbe4d7a96a6909a222f76000ecb80158cd4325455d0f89913541c6c0ce44e. Earlier scorer overhead observation/sample preserved; frozen evaluation was not modified.

Failure localization `diagnosis-v1.md` SHA1698b96b3e8318fe373859dc2f7715b54064bacaa856dd95bf013bcb1c8d7ad4: all rawsource errors zero; errors first appear in sparse pooling. Sparse-vs-dense metadata-hit ratios1.0999/1.1583/1.1690 at256/512/1024 show application overhead. Matmul-versus-elementwise accumulation is a hypothesis, not yet an MPS causal proof.

New isolated CPU candidate `bmm-candidate-v1/` implements degree-group compact matmul and passes24tests,Ruff,Pyright. Production-shaped CPUoutput matched densebitwise; adversarial cases retained small nonzero differences. CPUlatency regressed(candidate52.322ms/existing40.199/dense27.501). Preserve that negative result. No candidateGPUtest/defaultchange/qualityclaim. CandidateSHA9fc19be11a23a454dc7711c108a6105d5ef37655fe7e1a235a30a89d15702a10; CPUevidenceSHA bc26423efee0db553d34da8792620f529619ff65e1597b6a143728bbee6be617. Check parent status/CONTINUATION for current GPU owner: first diagnostic startup failed beforecapture; the manifest handoff is repaired and reviewed, and mps-v2 source captures completed and independently verified; recipient measurement is active.

## Focused kernel probe prepared on CPU

`kernel-probe-v1/` now contains the frozen runner and protocol-v2, independent review-v2, CPU verification-v2, and its own continuation instructions. Sixteen tests, Ruff, Pyright, compilation, and actual validation of30bindings passed. Four selected failed case/control pairs compare four reducers (four excluded warmups and16measurements); all four historical dense logits are bound and compared. Current and historical numerical/output/source-only gates remain unchanged. Timings are descriptive, not certification. No GPU run or default change occurred.

Protocol-v1 and `preparation-failure-v1.json` preserve a detected late-edit/hash mismatch before model execution. The final runner/tests were independently reviewed again before protocol-v2 was prepared and validated. Use protocol-v2 fileSHAa5c13f9d3a192e46ad48932ac7780ab763a5008dbdab6a06eca159d5ef2dc30d and reviewSHA38512aa5524305d68f60e00e336b9a4dea280499030a428bdd1057345ae8942e. Launch remains blocked until the active accuracy diagnostic finishes, all recorded processes exit, and a truthful independently evaluated release binds its terminal/exit/review artifacts. Never bypass this condition or duplicate the GPU job.

## Historical preparation and launch record (superseded by completion above)

User authorized all four optimizations and continued work until faster with good
quality benchmarks. Implementation and CPU checks are complete; real-model GPU
latency/output preservation is pending. No default changed and no quality certified.

The full memory4 training run finished with exit0; every development checkpoint failed the joint quality screen. Its evidence is preserved in the parent folder. The sole active GPU job is now THIS benchmark: PID12227, launcher12224, process-bound caffeinate12228, tool session78680. Output `mps-v1`, log `mps-v1.log`, launch `mps-v1-launch.json`, eventual exit `mps-v1-exit.json`. Check those artifacts/processes first and never duplicate the MPS job. Preserve all frozen code/protocols and failed evidence. Private source upload remains explicitly pending; no bypass or alternate transport.

Latest observation during the 15:34 heartbeat continuation: 6,835/10,240 complete raw rows, process/assertion active; prior and startup byte prefixes, runner/protocol and all 18 bindings unchanged; no DONE/FAILED/exit. No partial scoring. The separate counterfactual diagnostic runtime is now CPU implemented and verified (71 tests, Ruff/Pyright clean) at `../four-model-communication-20260926/counterfactual-logit-diagnostic/`; no diagnostic model weights or GPU were loaded. It must wait for this benchmark to finish, exit and receive independent gate evaluation before its full launch plan is prepared/reviewed. The same persistent GPU lock must be inherited across its stages.

Current evidence:

- 286 cross-family/mesh CPU tests passed; Ruff and Pyright passed on all four new
  modules. Eight benchmark tests also passed. Independent core and benchmark
  reviews passed, including fake CPU execution and forced cleanup failure.
- Cross-family ~1024-token construction: 1437.404ms dense versus6.821ms sparse,
  210.7x; sparse cache hit0.324ms; weights exact in measured cases. These are
  repeated shared-host CPU component timings, not end-to-end speed claims.
- Isolated sparse CPU pooling was17.5%slower in the final run; prior measurements
  also vary. Preserve all results; do not hide this or enable pooling by default
  before real GPU pipeline measurements.
- All24 real four-tokenizer route/case geometry checks passed; exact indices,
  maxweightdiff5.96e-8 and geometrydiff0. Minimum construction speedup2.85x.
- `cpu-verification.json` binds evidence and records that cross CPU's unused mesh
  source binding predates a docstring-only complexity clarification. Exact old
  header reconstruction verified its old hash; no executed cross benchmark code
  changed. The separate mesh benchmark binds the current file.

GPU benchmark is frozen and RUNNING (launched2026-09-28T14:39Z):

- `gpu-protocol-v1.json` SHAa65a0874864013ebc5c6a3ae4611976e12b825a4b407769ecb5ee65a86a45741.
- `benchmark_gpu.py` SHA350be81ab00ec7fc712b9b310f7432d083bfd6fb23364fdb440b7963d06fb491.
- `test_benchmark_gpu.py` SHA480df83f3eebcdf0c141c824dcaea951a2ddfb27d3f74ef18cf24d97b602a0b8.
- 64length+192short cases, five fair arms, eight controls,10,240expected new rows,
 1,728frozen historical rows,18input/code bindings. Original short mapped187/192
 versusnative192/192; longmapped11/16 remainsunqualified.
- Independent reviewer exercised120fake CPU rows plus setup-failure cleanup;
  cross-process locking blocks different output directories and recovers on exit.
  Persistent `.mps-benchmark.lock` must not be unlinked while any process holds it.

The launch below is already active; do not rerun it. Training was scored and all prepared bindings were verified first. Its log/exit state and process-bound sleep assertion are captured. Reference command from repo root:

```sh
PYTHONPATH=research research/kv-transfer/.venv/bin/python results/cache-alignment-optimization-20260928/benchmark_gpu.py --run --protocol results/cache-alignment-optimization-20260928/gpu-protocol-v1.json --output results/cache-alignment-optimization-20260928/mps-v1
```

The runner fails closed if process inspection is denied/occupied, inputs drift,
outputs disagree, or score gates fail. Do not launch merely to discover the known
occupied lane. It excludes warmups and synchronizes only pipeline boundaries;
model loading, evidence copies and cache population/clearing are outside timing.
No native reference runs a redundant source prefill. Every mapped arm still runs
actual source prefill; metadata hits are not resident-source KV hits.

After exit, independently verify all rows/provenance/source-only traces and scores.
Require historical per-case output parity, dense-versus-optimized generated IDs,
EOS/answers/control agreement, maxfirstlogitdiff<=.05, KL(dense||optimized)<=1e-5,
and paired median cold-overlap/dense<.95 in each256/512/1024bucket. Preserve failures
and fix the evidenced cause, never relax thresholds post hoc. Output preservation
alone does not repair long-context quality or qualify any of the48mesh routes.
