# LADDER-READY: can a fresh pod run configs/pipelines/ladder-qwen1.7b.toml? (2026-10-21)

## 1. Data pins the ladder's step bodies read (all from hot `<hot>/data/<pin>/`, restored as the whole `data/` tree)

| reader | pin | source | on /workspace/kvt/data |
|---|---|---|---|
| answers / stats / fit (stage 2 prompts) | `generic-selfstudy-v1` (`contexts.jsonl`, 1380 rows, prompt_sha 7ddff239c36d) | `kvt migrate apply --only data` | YES (pushed) |
| stats / fit (stage 1 docs; manifest sha enters stats/run keys) | `generic-mix-v1` | `python -m kvt.data.pool pin-units <export>` + `python -m kvt.data.pool build generic-mix-v1` (POOL agent; export still running at 17:40) | **NO** |
| eval items (hellaswag, piqa, arc, quality, contractnli, longhealth) | `eval-hf-datasets` | rsync of `/workspace/lambda_OT/hf/datasets` (no `*.lock`) | YES |
| eval items (bamboo, longbench2, zebralogic, math500, qmsum, deveval, bcb, taskdata) + DevEval scorer env (repos, constraints, punkt) + BCB tests parquet | `eval-raw` | rsync of `/workspace/lambda_OT/hf/kvt-raw` minus fineweb-long, domain, logiqa2, reason/{hendrycks_math, gsm_infinite, lmarena, lmsys} (read by nothing) | YES (277 files, 1.6 GB) |
| QMSum judge | `qmsum-keyfacts` | `/workspace/lambda_OT/kvt/reason/qmsum/keyfacts_gemini-2.5-flash.json` | YES |
| BCB scorer env + plotted lock | `bcb-env` | `/workspace/lambda_OT/kvt/bcb_env` (`~/kvt_data_ref` lacks `bcb_venv_freeze.txt`) | YES |

The plain copies have no kvt writer (ifc_R2-migrate-R4 #2 still open); I made them with `/root/ladder_ready/stage_pins.sh`
on the dev pod: one serial rsync into `KVT_HOT=/root/kvt-ladder-stage`, a `MANIFEST.json` per pin (pin, files with
size + sha256, source, created, provenance = legacy path + exclusions), `kvt migrate apply --only data`, then ONE
`kvt push` (327 files, 1.9 GB, ~10 min). Every core13 eval loads its items from these pins (hellaswag 10042 raw items,
piqa 1838, arc 1172, zebralogic 474, quality 500, contractnli 500, bamboo 84, longhealth 200, longbench2 97,
deveval 500, qmsum 274 (+274 key facts), math500 500, bcb 500 (+1140 parquet rows)).
Caveat: ContractNLI / LongHealth read the Hub parquet URL through `datasets`, which needs `HF_HUB_OFFLINE` UNSET
(env.sh leaves it unset; it makes one metadata request to the Hub, then reads the pinned cache).

## 2. Fresh-pod dry start (KVT_HOT=/root/kvt-ladder-dry, empty; KVT_DURABLE=/workspace/kvt)
- `generic-mix-v1` placed PROVISIONALLY in the dry hot only (the legacy `domain/generic-mix-v1.jsonl`, byte-equal to the
  Qwen build, with a minimal manifest; never pushed).
- `kvt restore --pipeline` : rc 0, 243 s (data/ tree 325 files in ~35 s, then every body built: prompt set, doc sets
  tokenized, eval items, tokenizers of 14B / 32B fetched from the Hub).
- `kvt run --plan`: 0 errors, first pass 137 steps (answers 4, stats 4, fit 4, native screen 50, eval screen 24, score
  screen 39, scorer_env 2, plot screen 5, weights 5), 0 paid. Full pass (`full = true`): 772 steps (adds native full
  372, eval full 192, score full 65, plot full 5, scorer_env bcb), 13 paid QMSum judge steps (3562 rows).
- `kvt run --only scorer_env --no-restore` (private durable): deveval@v2-clean and math500@v1 built, rc 0, ~4 min.
- GPU steps by hand (`kvt step`, private durable, 1x H200): native 1.7B arc screen rc 0 in 48 s, native 1.7B deveval
  screen rc 0 in 89 s, its DevEval score step rc 0 in 172 s (102 rows scored). Nothing else started; GPU left idle.

## 3. What `kvt migrate` would still migrate (NOT applied: user wants fresh answers / natives)
`kvt migrate plan --only answers,results`: the 4 Qwen cap-1024 answer sets (4B, 8B, 14B, 32B: all `ok`, i.e. found
and convertible; with the 8B override gone they match the ladder keys) and legacy result files for the ladder pairs
(native / qonly arms on the core13 selections): 4B 26 ok / 10 missing, 8B 69 ok / 0 missing, 14B 26 / 10, 32B 32 / 4
(missing = mostly qonly arms of the generation evals). Saving if applied: answers ≈3-5 GPU-h (≈1.5-2.5 h of first-pass wall-clock, the
32B set is the critical path) and natives ≈12-16 GPU-h (≈2 h of full-pass wall-clock); migrated rows are plotted as
"(LEGACY)".

## 4. Launch needs (OK / MISSING)
- OpenRouter key: MISSING on the dev pod and the lead VM (`~/.openrouter_key` absent). First pass needs none (0 paid
  steps); the full pass needs it before the 13 qmsum score steps. Fix: `scp ~/.openrouter_key root@<pod>:/root/`.
  Nothing else in the ladder is paid.
- HF token: absent (unauthenticated Hub warnings). Not required (Qwen3 is public); 14B (≈30 GB) + 32B (≈66 GB) download
  under the anonymous rate limit. Fix (optional): `hf auth login` on the pod.
- GitHub: the lead VM has no `id_ed25519_github` and no agent; `pod_setup.sh`'s clone needs agent forwarding from the
  user's machine (`ssh-add ~/.ssh/id_ed25519_github; ssh -A ...`). Not testable from here.
- /dev/shm: the dev pod has 117 GB (< 125 GB of Qwen weights): a new pod needs >= 150 GB (`df -h /dev/shm`).
- Disk: >= 500 GB hot; data pins ≈2 GB, scorer envs a few GB.
- Scorer envs: deveval (py3.9) + math500 built by the runner step on the dev pod (rc 0); bcb (py3.10) only in the full
  pass (bcb is not in screen6), not built here.
- 8B `answers_cap = 4096`: REMOVED (user decision). All four receivers now share one recipe and one answers key rule;
  the 8B set is generated at cap 1024 (≈2-4x less generation than 4096). The 8B rung is no longer the 1016 G2n8-sup1k
  recipe (cut cap-4096 turns). `qwen3-4b__qwen3-8b` still overrides 4096 (not in the ladder; ifc_R2-migrate-R4 #3 says
  its legacy set is cap 1024 too) and the 8B pair's header comment still describes the 4096 set: lead to fix.

## 5. Config / code changes made (user decisions 2026-10-21)
- `configs/evals/suites.toml`: `core13`, `screen6` (= arc, quality_off, longbench2_off, deveval, math500, zebralogic).
- `configs/pairs/qwen3-1.7b__qwen3-{4b,14b,32b}.toml` `[evals] suite = "core13"`; 8B: `suite = "core13"` + `add` of the
  5 long-QA `_think` evals (its task maps / controls are evaluated on them via own_task; without them qwen8b-task does
  not plan), and the 8B `answers_cap` override line deleted. The ladder's 8B job lists the core13 ids in `evals`.
- `kvt/config/schema.py`: `RunnerRules.screen_suite`, `.full`; `PipelineConfig.screen_suite`, `.full` (None = globals).
- `kvt/pipeline/dag.py` (`_Builder.__init__`, `job`, `eval_arms`): only screen-suite evals get a screen node, the others
  go straight to full; `full = false` plans no full nodes / plots.
- `configs/globals.toml [runner]`: `screen_suite = "none"`, `full = true`.
- `configs/pipelines/ladder-qwen1.7b.toml`: `screen_n = 100`, `screen_suite = "screen6"`, `full = false`.
- Tests: `tests/pipelines_ready/test_screen_pass.py` (new), `tests/config/test_presets.py` (suites, selections, caps).
- Docs: `docs/RUN.md` (pins, ladder launch, pods, estimates, paid), `docs/CANONICAL_RUNS.md` (D3 / D4, section 1).

## 6. The pin staging script (as run on the dev pod, /root/ladder_ready/stage_pins.sh)
```bash
#!/bin/bash
# LADDER agent: build the plain-copy data pins of the ladder into a staging hot root (ONE serial /workspace reader).
set -euo pipefail
export KVT_DURABLE=/workspace/kvt KVT_HOT=/root/kvt-ladder-stage HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8
L=/workspace/lambda_OT
D=$KVT_HOT/data
mkdir -p $D/eval-raw $D/eval-hf-datasets $D/qmsum-keyfacts $D/bcb-env
say() { echo "$(date -u +%FT%TZ) $*"; }
say start
R="rsync -rlt --no-owner --no-group --no-perms"
timeout 3600 $R --exclude fineweb-long --exclude domain --exclude logiqa2 \
  --exclude 'reason/EleutherAI__hendrycks_math' --exclude 'reason/InfiniAILab__gsm_infinite_medium_16k' \
  --exclude 'reason/lmarena-ai__arena-human-preference-100k' --exclude 'reason/lmsys__chatbot_arena_conversations' \
  $L/hf/kvt-raw/ $D/eval-raw/
say eval-raw done $(du -sh $D/eval-raw | cut -f1)
timeout 1800 $R --exclude '*.lock' $L/hf/datasets/ $D/eval-hf-datasets/
say eval-hf-datasets done $(du -sh $D/eval-hf-datasets | cut -f1)
timeout 300 cp $L/kvt/reason/qmsum/keyfacts_gemini-2.5-flash.json $D/qmsum-keyfacts/
timeout 300 $R $L/kvt/bcb_env/ $D/bcb-env/
say scorer pins done
cd /root/kvc-lead
PYTHONPATH=/root/kvc-lead .venv/bin/python - <<'PY'
import hashlib, json, os, time
from pathlib import Path
D = Path(os.environ["KVT_HOT"]) / "data"
L = "/workspace/lambda_OT"
PROV = {
 "eval-raw": ({"legacy": f"{L}/hf/kvt-raw", "layout": "the old $HF_HOME/kvt-raw tree, copied verbatim",
               "excluded": ["fineweb-long", "domain", "logiqa2", "reason/EleutherAI__hendrycks_math",
                            "reason/InfiniAILab__gsm_infinite_medium_16k",
                            "reason/lmarena-ai__arena-human-preference-100k",
                            "reason/lmsys__chatbot_arena_conversations"],
               "why_excluded": "read by no kvt loader / scorer (pool build inputs, unused benches)"},
              "rsync of the legacy raw benchmark tree (LADDER agent, 2026-10-21)"),
 "eval-hf-datasets": ({"legacy": f"{L}/hf/datasets", "layout": "a datasets cache_dir (load_dataset reads it offline)",
                       "excluded": ["*.lock"]},
                      "rsync of the legacy HF datasets cache (LADDER agent, 2026-10-21)"),
 "qmsum-keyfacts": ({"legacy": f"{L}/kvt/reason/qmsum/keyfacts_gemini-2.5-flash.json",
                     "built_by": "old tools (facts_build.log: gemini-2.5-flash key facts per QMSum query)"},
                    "copy of the legacy QMSum key-fact file (LADDER agent, 2026-10-21)"),
 "bcb-env": ({"legacy": f"{L}/kvt/bcb_env", "layout": "the old bcb_env dir (bcb_venv_freeze.txt, KEYS.json, ...)"},
             "copy of the legacy BCB scorer-env pins (LADDER agent, 2026-10-21)"),
}
for pin, (prov, source) in PROV.items():
    base = D / pin
    files = []
    for p in sorted(x for x in base.rglob("*") if x.is_file() and x.name != "MANIFEST.json"):
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 23), b""):
                h.update(chunk)
        files.append({"path": p.relative_to(base).as_posix(), "size": p.stat().st_size, "sha256": h.hexdigest()})
    man = {"pin": pin, "files": files, "source": source, "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "provenance": prov}
    (base / "MANIFEST.json").write_text(json.dumps(man, indent=1, sort_keys=True) + "\n")
    print(pin, len(files), "files", sum(f["size"] for f in files) // 2**20, "MiB", flush=True)
PY
say manifests done
PYTHONPATH=/root/kvc-lead .venv/bin/python -m kvt migrate apply --only data
say migrate-data done
ls -la $D $D/generic-selfstudy-v1
say STAGE_DONE
```
Then `KVT_DURABLE=/workspace/kvt KVT_HOT=/root/kvt-ladder-stage python -m kvt push` (one writer).
