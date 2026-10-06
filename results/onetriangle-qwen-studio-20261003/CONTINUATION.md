# Qwen small → large Cache Studio: complete

The requested Qwen3-8B prefill → learned cache transfer → Qwen3-32B decode system is implemented, verified on the authorized RunPod GPUs, and available at **http://127.0.0.1:8765**. The OneTriangle-themed UI has Cache Studio, Results, and API tabs. No further experiments are running or required for this delivery.

## Final evidence

- Fresh held-out operational QA: mapped **498/512**, native 32B **495/512**, source 8B **422/512**. This task-trained translator does not establish general superiority over native 32B.
- Changed-fact **128/128**, no-context gold **0/128**, same-model reinjection **8/8**, immutable repeat **8/8**. Actual hooks record zero target-prefix forwards in every mapped quality case.
- At 8,314 median tokens, warmed GPU first-token latency is **504.7 ms mapped vs 1,306.9 ms native (2.59×)**. Four documents, three repetitions, neutral filler, identifier questions; no broad long-context, throughput, network, or equal-GPU-budget claim.
- All **23 independent integrity checks** and frozen acceptance gates pass. `benchmark-v4/` retains all 1,925 rows and the audit; root dashboard copies match.
- **77 engineering tests passed**, plus Ruff, compileall, and UI JavaScript syntax checks. A separate cleanup pass made no source changes and repeated all 77 tests successfully. See `engineering-validation.json` and `cleanup-completion-report.md`.
- Final browser smoke exercised real 8B prefill, mapped transfer, closed-thinking decode, native comparison, and optional reasoning. All final answers were `12`. The UI was restored to closed thinking and a 128-token limit. `ui-smoke-v4.json` contains eight actual worker events, launch identity, GPU occupancy, and observed UI checks.
- The exact requested two-argument SDK workflow defaults to learned mapped transfer, performs zero target-prefix forwards, and returns `12` with EOS. See `sdk-default-smoke-v4.json`; the independent architecture conclusion is in `architect-completion-review.md`.

Read `RESULTS.md` for findings and limitations, `PRIOR_RESULTS.md` for the repository survey, and `../../demos/onetriangle-transfer/README.md` for setup and reproduction.

## Preserved failures and extensions

V3 failed changed-fact robustness (110/128); its full evidence remains under `benchmark-v3/`, `training-v3/`, and `RESULTS-v3.md`. V4 changed training data and evaluated fresh held-out data without weakening acceptance gates. V2's weak pilot and precision diagnostic are retained too.

Native-prefix partial repair added latency without improving the measured four-document V3 development set. Immutable cache reuse works, but its speed advantage shrinks as decoding dominates: 1.87×/1.38×/1.12× for 1/4/16 answers at 8,847 tokens. Both arms reuse their own cache; four questions are cycled.

Unseen cross-record questions remain weak: mapped **11/64**, source **10/64**, native **20/64**. On a fixed first-eight-question subset, allowing reasoning with a 1,024-token budget yields mapped **4/8**, source **8/8**, native **8/8**, vs matched closed-thinking counts 0/8, 2/8, 4/8. One mapped generation truncates. Prefix, budget, and final-answer parsing differ between modes; this is an exploratory comparison. Full outputs and paired plots are saved under `compositional-v4/`, `thinking-v4/`, and root figures.

## Reproducibility

V4 selected step 512 on development accuracy/EOS then NLL (64/64, NLL 0.002620698867662131), warm-starting V3 step 320. The 256-update job finished at step 576. `frozen-evaluation-v4.json` predates held-out evaluation. Full local weights `training-v4/best.pt` are 2,251,823,395 bytes; verified SHA-256 **f57dc3d14946fa30189ff340c080fd22fc450d874479af4e6e04417a56f57e8c**. V2/V3 weights and manifests are also saved.

Model revisions: 8B `b968826d9c46dd6066d109eabc6255188de91218`; 32B `9216db5781bf21249d130ec9da846c4624c16137`. GPU runtime: Python 3.12, Torch 2.8.0+cu128, Transformers 4.57.1, Accelerate 1.10.1. `runtime-source-manifest-v4.json` records benchmark sources; the pre-reasoning-extension SDK snapshot is under `runtime-sources-v4/`. Local test versions differ and are documented.

## Running services

Only API worker PID **7511**, supervisor **7504**, uses physical GPUs **0/1/2**. GPUs **3/4/5 are free**, as captured in `ui-smoke-v4.json`. All training/evaluation jobs finished. Other supplied hosts were not touched.

- Authorized host: `root@69.30.85.160`, SSH port `22124`, identity `~/.ssh/id_ed25519`.
- Remote workspace `/workspace/onetriangle-transfer/repo`, environment `/workspace/onetriangle-transfer/.venv`.
- Worker loopback port8766; authoritative receipt `/dev/shm/onetriangle-runs/api-v4/launched.json`.
- Local UI PID **60424**; exact command/startup in `local-ui/launched.json`, log in `local-ui/server.log`.
- Keepalive SSH tunnel tool session **40366** forwards local8766 to remote8766. Restart using README if disconnected.
- Browser tab2 retained as deliverable; Results shows accepted V4 and exploratory reasoning outcomes.

Leave API, tunnel, and UI running for use. Verify process identity before any future stop/restart. Remote model cache and artifacts under `/dev/shm` disappear when the pod stops; final weights, raw measurements, figures, and reports are saved locally. Binary `.pt` files are ignored by Git. No commit or push was requested; unrelated dirty files elsewhere were preserved.
