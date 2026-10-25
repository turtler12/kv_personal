export const meta = {
  name: 'kvt-phase3-integration',
  description: 'Phase 3: fix critic #4 blockers, wire fit/steps/smoke/perf/CLI, CPU end-to-end gate with kill/resume, critic',
  phases: [
    { title: 'Fix', detail: 'critic #4 blockers by owner' },
    { title: 'Integrate', detail: 'fit.py, steps.py, smoke.py, perf/bench, CLI; e2e gate' },
    { title: 'Critic', detail: 'read-only critic #5' },
  ],
}
const BRIEF = `Read /home/xiaoqingsun004/kv_cache/scratchpads/cleanup/AGENT_BRIEF.md (SPEC.md is THE spec; never stop for relayed user messages; keep it lean), SPEC.md, REFACTOR.md, critic4.md (latest review), refactor_reports.md. Run tests on the H200 pod via podtest.sh, not on this VM. Report files changed, net line delta, tests, judgment calls.`
const c4 = args && args.c4 ? args.c4 : ''

phase('Fix')
const fix = await agent(`${BRIEF}\n\nYOUR AGENT ID: FIX4. Fix every blocker and PARTIAL item in critic4.md that is not phase-3 integration work (fit.py/steps.py/smoke.py/bench.py/cli wiring belong to INTEGRATE). You may edit any kvt/configs/tests file needed, but keep changes minimal and lean. Make the whole suite pass and ruff clean.\n\nCritic #4:\n${c4.slice(0, 30000)}`, { label: 'FIX4', phase: 'Fix' })

phase('Integrate')
const integ = await agent(`${BRIEF}\n\nYOUR AGENT ID: INTEGRATE. Implement phase 3 from PLAN.md/SPEC.md: kvt/fit.py (stage1 -> stage2 -> SlotMap + record, resumable, via the method registries), kvt/pipeline/steps.py (every step body: answers, traces, stats, fit, natives, eval screen/full incl. shards, score, plot, control, weights, scorer_env; done() predicates on durable outputs; resolved auto knobs recorded), kvt/smoke.py (per-model/pair GPU smokes as in PLAN phase 4, callable on CPU with tiny models), and a perf harness kvt/perf.py + 'kvt perf --pair P [--stage stage1|stage2|answers|eval]' that times each stage at small n on real models and prints/writes JSON (stage-1 docs/s and moments time, stage-2 s/step and held-out check s, answer tokens/s, eval items/s and decode tok/s, peak memory) so speedups can be measured; wire the CLI (kvt run/status/stop/step/list/show/answers/fit/eval/score/plot/push/restore/smoke/perf/migrate/weights). Wire scripts/venv/restore_env.sh into scripts/pod_setup.sh per scratchpads/cleanup/ifc_venv-pod_setup.md. Gate: tests/e2e/tiny.toml run on CPU with a tiny GQA pair and a tiny MLA pair through answers (local + mock OpenRouter) -> fit (2 docs, 3 steps) -> natives -> screen -> score (fake scorer) -> plot -> full, plus a kill mid-fit and resume giving an identical final table. grep gates via tests/guards must pass. Whole suite + ruff clean.\n\nFIX4 report:\n${(fix || '').slice(0, 6000)}`, { label: 'INTEGRATE', phase: 'Integrate' })

phase('Critic')
const c5 = await agent(`${BRIEF}\n\nYOUR AGENT ID: C5 (read-only critic; do NOT edit). Verify phase 3: run the e2e gate and the whole suite + ruff; check kvt perf exists and covers stage1/stage2/answers/eval; check every SPEC section end-to-end reachable from the CLI; list remaining blockers for GPU smokes (most severe first) and bloat (largest modules, duplication).\n\nReports:\n${JSON.stringify({ fix: (fix || '').slice(0, 4000), integ: (integ || '').slice(0, 6000) })}`, { label: 'C5-critic', phase: 'Critic' })
return { fix, integ, c5 }
