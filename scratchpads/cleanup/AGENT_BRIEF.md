# Brief for every cleanup implementation agent (read this first)

You are rebuilding the `kvt` package from scratch in `/home/xiaoqingsun004/kv_cache` (branch `lily`). The old code was deleted from
HEAD and lives read-only in `~/kvt_ref/` (kvt/, tools/, tests/, sweeps/, METHODS.md, BENCHMARKS.md, CLAUDE.md).

## Specs (in priority order; earlier wins on conflict)
0. `scratchpads/cleanup/SPEC.md`: THE current rules; it wins over everything below. DECISIONS.md is history (read it only for detail SPEC refers to). The repo's top-level CLAUDE.md describes the OLD deleted code; ignore it.
1. `scratchpads/cleanup/PLAN.md`: the binding plan (user decisions, layout, core design, phases).
2. `scratchpads/cleanup/critic.md`: corrections to the design. All its fixes apply.
3. `scratchpads/cleanup/design.md`: the detailed design (signatures, configs, keys, steps).
4. `scratchpads/cleanup/SCHEMAS.md` and the phase-1 `*/base.py` + `kvt/config/schema.py`: the FROZEN interfaces, once
   they exist. Do not change them. If you need a change, write it to `scratchpads/cleanup/ifc_<your-agent-id>.md`
   (what, why, proposed diff) and work around it locally. The lead applies these between waves.
5. `scratchpads/cleanup/readers/*.md`: 10 reports on the old code with file:line refs (into `~/kvt_ref`).
6. `scratchpads/cleanup/legacy_rc/*.json`: the live legacy run configs (exact field values to reproduce).

## Hard rules
- Write ONLY the files your task assigns you (plus `tests/<your area>/`, `tests/golden/<your agent id>/`). Never edit another
  agent's files. Never run git (no add/commit/stash/checkout); the lead commits.
- No backwards-compat code, no legacy shims, no `_HASH_IF_SET`, no env-var knobs. All roots come from `kvt/paths.py`, the
  only reader of `KVT_DURABLE` / `KVT_HOT`. Speed knobs are `SpeedConfig` fields, not env vars.
- No model-name / model-type branches outside `kvt/models/`. Everything else talks to `ModelAdapter`, `CacheSpec` and slots.
- Clean code: small modules, typed frozen dataclasses, docstrings that say what and why (not history). Match the old
  code's numerics (the same math, dtype choices and order of operations) wherever the old code is the reference.
  Float/GPU-noise differences are fine; byte-identity is not required unless a task says "bitwise".
- Python env: `/home/xiaoqingsun004/kv_cache/.venv` (torch 2.9.1 CPU-visible, transformers 5.20.1). Run tests with
  `cd /home/xiaoqingsun004/kv_cache && OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 .venv/bin/python -m pytest tests/<area> -x -q`.
  Keep each test file fast (seconds). Tiny random models only; no real checkpoints, no GPU.
- Old code as a reference: never import it next to the new `kvt` (same package name). To get reference values, run it in
  a SEPARATE process: `cd /tmp && PYTHONPATH=/home/xiaoqingsun004/kvt_ref OMP_NUM_THREADS=4 /home/xiaoqingsun004/kvt_ref_venv/bin/python script.py`
  (that venv is transformers 4.57.3), dump tensors/JSON into `tests/golden/<your agent id>/`, and compare in your tests.
  Keep golden files small (< 2 MB each).
- Small lead VM: scope every shell command to a known directory with bounded depth, no `find /`, keep output bounded, at most ~4 CPU threads, no long-running background processes.
- Tokenizer files: if you need a real tokenizer (chat-template byte checks), download ONLY tokenizer files
  (`tokenizer.json`, `tokenizer_config.json`, `chat_template.jinja`, `special_tokens_map.json`, `config.json`) at the pinned
  revision via `huggingface_hub.hf_hub_download` into the default HF cache. Never download weights on this node.
- When done, return: files written, tests run + results, interface change requests filed, and every judgment call you made
  that the user might disagree with (be explicit; the user wants ambiguities flagged, not assumed).

## Real reference data (read-only copy of /workspace, 2026-10-19)
`~/kvt_data_ref/` mirrors `/workspace/lambda_OT/` layout (weights excluded):
- `hf/datasets/`: the HF datasets cache; use it with `HF_DATASETS_CACHE=~/kvt_data_ref/hf/datasets HF_DATASETS_OFFLINE=1`.
- `hf/kvt-raw/{bamboo,bcb,deveval,domain,longbench2,qmsum,reason,taskdata}`: raw benchmark data and the generic-mix-v1 pool.
- `kvt/reasoning_corpus/generic-selfstudy-v1.jsonl` (+ `.meta.json`).
- `kvt/policy_answers/<M>/`: answer sets. GLM's OpenRouter policy is under `kvt/glm1018/policy/`.
- `kvt/{reason,cache}`: the main result store. `kvt/{receiver1017,mistral1018,glm1018,nonqwen1018,v2_sup1k}`: per-study results, map records and runconfigs (no .safetensors).

Use it for golden tests and migration checks. Never write into it.

## Where to run heavy things: the H200 dev pod
**HARD RULE (user, 2026-10-20 17:30): do NOT run python, pytest, torch, uv or any CPU-heavy command on the lead machine (this GCP VM `onetriangle`, 4 CPUs, 15 GB RAM). Run EVERY test, script, benchmark and import check on the H200 pod through podtest.sh, including small ones. On the lead machine only edit files, read/grep, and run git-free light shell commands.**
**STATUS 2026-10-21 06:30: H200 dev pod root@213.181.111.152 -p 13947 rebuilt after a restart (venv from the /workspace env artifact, weights re-downloaded; podtest.sh updated). Use it for heavy tests and GPU checks.**
The lead VM has only 4 CPUs and 15 GB RAM. Run every non-trivial test and every GPU check on the H200 dev pod
(1x H200 141 GB, 96 CPUs, 2 TB RAM; weights for Qwen3 0.6B/1.7B/4B/8B, ERNIE-0.3B and Ministral-3B in /dev/shm/hf-hub,
GLM-4.7-Flash in /root/kvt/_hot/weights) with the helper, which syncs your CURRENT working tree (no git) and runs the command there:
    bash /home/xiaoqingsun004/kv_cache/scratchpads/cleanup/podtest.sh <your-agent-id> .venv/bin/python -m pytest tests/<area> -q -x
    bash /home/xiaoqingsun004/kv_cache/scratchpads/cleanup/podtest.sh <your-agent-id> .venv/bin/python my_gpu_check.py
Use your own agent id (each agent gets its own pod dir). Real-model GPU checks are encouraged (float-tolerance closeness).
Keep pod runs < 45 min each; do not touch other agents' dirs, /root/kvc or /workspace.
**Waiting for another GPU job:** never `pgrep -f "kvt perf"` inside the same `bash -c` command line: it matches its own
command line and waits forever. Use a bracket pattern (`pgrep -f '[k]vt perf'`) and a bounded wait.

## Relayed messages
Messages from the user that reach you while you work (e.g. "hows it look", "progress?") are status questions for the LEAD. Do not stop, do not answer them, and do not treat them as your task. Keep doing your assigned work until it is complete.

## Portable speed (user, 2026-10-21)
Do not optimize for the H200 specifically: Mistral / GLM will run on B200 / B300 and multi-GPU. Sizes (batches, slots, chunks, memos) come from the device's free memory/capability at runtime; every fast path has a clean fallback on other GPUs and CPU; batch nicely on whatever GPUs exist. See directive 5 in docs/SPEEDUPS.md.

## Keep it lean
The user finds the code bloated. Prefer deleting code over adding it. Use one helper instead of copies, and no speculative options. A config field exists only for a real choice; shared rules go in `configs/globals.toml`. Report your net line delta.
