# 1006 overnight: optimize HeteroFold & KVLingo for KV-cache transfer

Deliverable (morning): `reports/1006_hetero_kvlingo.md` — (1) needle sweep 1.7B→4B, (2) short- and
long-context QA for 1.7B→4B and 4B→8B. Goal: find a method (ridge / HeteroFold / KVLingo) with
consistently strong transfer: needle ≈ S→S (≈1.0), QA A→B > A→A (beats the small native).

## Constraints (from user)
- Train ONLY on FineWeb (never on eval data). Core math = paper; may change rank, #docs, etc.
- Sweeps: start with 3 points to see shape (bump → stop; monotone → continue that direction).
- One H100 → be economical. Sweep on **1.7B→4B only**; 4B→8B ONLY at the very end for the winners
  (a 4B→8B shortfall on the same settings is itself a finding).
- Needle screening at **1k, 8k, 32k** only (full 1k–32k only for finalists).
- Subagent debate on methodology every iteration; ≥10 focused iterations.

## Infra & conventions (READ before submitting/stopping jobs)
- Node: `ubuntu@192.222.54.176` (1× H100 80GB, 221 GB RAM). From ORCD every ssh/git push needs:
  `eval "$(ssh-agent -s)" >/dev/null && ssh-add ~/.ssh/id_ed25519_github` then `ssh -A ...`
  (docs/lambda-setup.md §1b). Code: edit locally → commit → push over 443 → `git pull` on node
  under the live `ssh -A` session. Never pull inside a nohup'd body.
- **Runner** `tools/q1006_runner.sh` (nohup on node) runs `/lambda/nfs/OT/kvt/q1006/jobs.txt` lines
  `<id>\t<timeout>\t<cmd>` in order, skipping ids in `done.txt` (`<id>\t<rc>\t<time>`), re-reading
  after every job, idling when empty. Logs: `q1006/logs/<id>.log`, `q1006/runner.log`;
  running job in `q1006/current` (`<id>\t<pgid>\t<start>`).
  - Add jobs: append lines (generate with `python tools/sweep1006.py jobs <cfg..> --pair 1.7B-4B --what fit,needle,short,long`).
  - Cancel pending: `printf '<id>\tcancelled\t-\n' >> q1006/done.txt`.
  - Stop the running job early: `kill -TERM -- -$(cut -f2 q1006/current)` (whole process group).
  - Stop the runner: `touch q1006/STOP` (it finishes the current job first).
  - **pkill pitfall**: a remote `ssh host '... pkill -f "[k]vt learn" ... pgrep "kvt learn"'` kills its
    own shell — the remote bash argv contains the unbracketed text. Bracket EVERY pattern on the line.
- **Config ids** (`tools/sweep1006.py parse`): `ridge`, `hf_d<N>` (HeteroFold-1k, attn-calib docs N;
  N=50 → fineweb-1k), `hf4k_d50`, `kv_r<R>_d<D>` (KVLingo rank R, distill docs D; r16/d200 →
  fineweb-1k). Non-default learned-stage knobs live under store-key-only presets
  `fineweb-1k-<tag>` (CalibrationSpec.tag; same 50 base docs) so they never overwrite each other.
- Every eval job is guarded by `sweep1006.py require <cfg>`: `evaluate-benchmark` auto-fits a missing
  mapper with DEFAULT learned-stage flags, which would silently mislabel a sweep point.
- Results: `python tools/sweep1006.py summary --pair 1.7B-4B` (needle per length + pooled CI + fit
  KL/“layers beat base”; short/long QA + mean Δ vs A→A), `... plots` → plots/needle_<pair>_sweep1006.png.
- Rough costs (1.7B→4B, 1 H100): KVLingo fit ≈ 11 min (400 steps, rank barely matters);
  HeteroFold fit ≈ 5 min @100 docs (scales ~linearly in docs); needle 1k/8k/32k transfer eval ≈ **30 s** (natives cached) — screening is ~free, fits dominate;
  short QA ≈ 9 min/method; long QA ≈ 10–15 min/method. Natives are cached once per model.

## Known baselines (1.7B→4B, fineweb-1k; from the 10-06 matrix)
| | hellaswag | piqa | arc_c | quality | contractnli | bamboo16k |
|---|---|---|---|---|---|---|
| A→A 1.7B | .594 | .740 | .380 | .586 | .482 | .679 |
| B→B 4B | .664 | .762 | .510 | .724 | .632 | .845 |
| ridge | .626 | .754 | .320 | .560 | .506 | .583 |
| hf_d50 | .590 | .732 | .346 | .552 | .500 | .702 |
Needle (ctx, 10/length): S→S = 1.0 at all lengths; ridge 0.9 / 0.7 / 0.2 (1k/8k/32k);
hf_d50 (h1k) ≈ 0.9 / 1.0 / 0.3; full-weight KVLingo (=its ridge base) 0.5 / 0.4 / 0.2.
Low-rank KVLingo r16/d200 (new): held-out KL **0.249 (ridge base, shared by all d200 configs) → 0.134** @ step 149.

## Iteration log
### Iter 1 (submitted 12:25 UTC): 3-point screens on needle 1k/8k/32k
- KVLingo rank {4,16,64} @ d200; KVLingo docs {200,500,1000} @ r16; HeteroFold docs {50,200,500}.
- Order: kv_r16_d200 needle → kv_r4 → kv_r64 (rank shape) → hf_d200 → hf_d500 (hf shape) →
  kv_r16_d500 → kv_r16_d1000 (kv docs shape). QA follows for the promising configs.

- Waiter: `tools/q1006_wait.sh <job ids>` (ORCD, run_in_background) wakes on targets done / any new failure / 4 h.
