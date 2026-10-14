# OMX runtime repair

The user approved the shared OMX repair. The installation was upgraded from **0.20.2 to 0.21.8**, and `omx setup --scope user` completed without `--force`.

**Status: installation repaired; activation in this old task requires a genuine session restart/resume.** This task was opened before native session ownership records were introduced. Its owner record is still absent, and the old selected pointer has indeterminate process identity under the new checks. Neither record was fabricated or rewritten. A real Codex restart followed by resuming this task is needed; the running App was not stopped because it also hosts other tasks.

## Verification

- Eight upstream regression tests passed, covering independent Stop authorization, preservation of the selected pointer, and enforcement of each session's active workflow.
- `omx doctor` reports 19 passed checks, one existing warning about duplicate skill names, and one failure for the still-running old session binding. Native hook coverage and its execution smoke test pass.
- Existing hooks, including the foreign SessionStart hook, are semantically unchanged.
- The selected session pointer is byte-for-byte unchanged.
- No experiment jobs were launched or modified.

See [verification.json](verification.json), [session-regressions.log](session-regressions.log), and [doctor.log](doctor.log). These checks verify the installed repair and preservation of settings; they do not claim successful Stop activation in the old live task.

## Settings preservation

The old configuration enclosed several Codex App settings inside its OMX marker. Setup consequently removed those tables while replacing the managed block. The exact archived `projects`, `plugins`, `desktop`, `marketplaces`, and `mcp_servers` values were restored **after** the new closing marker, preserving both user settings and the refreshed OMX configuration. Parser assertions verified every restored value against the backup and every other current setting against the post-setup file.

The updated OMX `notify` and `developer_instructions` entries were retained. The obsolete `features.child_agents_md` flag and ephemeral model-availability notice state were not restored. Model choices, hook trust state, and the TUI status line were preserved.

The prior installation and settings are backed up privately at `/Users/medha/.omx/backups/native-session-repair/20261011T063725Z/`. Configuration contents are not included in this report.

## Upstream evidence

- [OMX 0.21.8 release](https://github.com/Yeachan-Heo/oh-my-codex/releases/tag/v0.21.8)
- [Installation and setup instructions](https://raw.githubusercontent.com/Yeachan-Heo/oh-my-codex/v0.21.8/README.md)
- [Concurrent Codex App sessions issue #3291](https://github.com/Yeachan-Heo/oh-my-codex/issues/3291)
- [Native hook source](https://raw.githubusercontent.com/Yeachan-Heo/oh-my-codex/v0.21.8/src/scripts/codex-native-hook.ts)

The hook creates ownership evidence during a real SessionStart and uses it to authorize a later Stop without borrowing another task's selected pointer. An already-live session without that evidence is not retroactively authorized by installing the new package.
