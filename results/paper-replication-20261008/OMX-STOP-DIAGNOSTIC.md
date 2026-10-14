# OMX stop-session mismatch

Observed 2026-10-08 after the replication jobs were launched.

- This task's native session: `01a11d71-54b6-7820-8a89-8454100d56fb`.
- Shared workspace pointer `.omx/state/session.json`: `01a11d73-e550-77a0-a2d7-22e5bf64965f`, belonging to another task in the same checkout.
- The OMX log records this task's SessionStart reconciliation at 21:36:41 UTC. The selected pointer records the other task's later start at 21:38:50 UTC. Both record the same desktop process PID 50224.
- Installed `dist/scripts/codex-native-hook.js` resolves Stop only against the selected pointer's canonical/native/owner aliases. An unmatched root task receives `session_scope_unmatched` before ordinary stop handling.
- This task has no active OMX execution workflow to cancel. Replacing the selected pointer would interfere with the other task; no pointer, hook, or other task state was changed.

This is a shared-workspace hook-routing issue. It does not stop the remote GPU supervisors or their dependent one-shot jobs. The separate recurring agent follow-up remains uncreated pending user approval after automatic approval review rejected its future remote-job side effects.

## Official compatibility finding

The installed package is OMX 0.20.2. [Upstream issue #3291](https://github.com/Yeachan-Heo/oh-my-codex/issues/3291) documents this concurrent Codex App/same-workspace failure. [Version 0.20.4](https://github.com/Yeachan-Heo/oh-my-codex/releases/tag/v0.20.4) adds a native owner sidecar so a verified session can handle its own Stop without borrowing the selected pointer or making global changes. [Release source](https://raw.githubusercontent.com/Yeachan-Heo/oh-my-codex/v0.20.4/src/scripts/codex-native-hook.ts).

This already-live 0.20.2 session never created that ownership evidence. The supported future remediation is upgrading OMX and refreshing setup after concurrent active work has ended, followed by a genuine session start/resume. No synthetic owner file, alias, SessionStart, pointer replacement, hook bypass, or global runtime upgrade was performed.

## Subsequent task-status check

At 2026-10-09 03:16 UTC, a native task snapshot reported the task selected by the shared pointer as idle, with its latest turn completed at Unix time 1791507131. The current session still predates the ownership-sidecar fix. This changes the other task's activity status, not this session's missing ownership evidence; no shared pointer, hook, or ownership state was modified.

## Read-only recheck after experiment completion

At 2026-10-09T16:27:45.192915+00:00, installed OMX remained **0.20.2**. The shared selected pointer had advanced to `01a11807-e694-77a3-bee4-2493ccdd9a71`, started at `2026-10-09T15:00:08.840Z`; it still does not identify this task. This task's session directory contains only `notify-hook-state.json` and `hud-state.json`, with no ownership sidecar or active execution workflow. No task-local recovery became available. The replication remains complete, and shared-tooling repair approval is still unanswered. No shared state was changed.

## Approved installation repair

The user subsequently approved the repair. On 2026-10-11 UTC, OMX was upgraded from 0.20.2 to 0.21.8 and user-scope setup refreshed. Eight relevant upstream regression tests passed; hooks and the selected session pointer were preserved. Existing desktop/plugin settings were restored outside the OMX-managed configuration marker after setup exposed an old marker-placement issue. A genuine session restart/resume is still required for this already-open task's missing ownership record and old process binding. See the [repair report](../omx-runtime-repair-20261011/README.md) for verification and backup information. Approval is no longer pending, and the replication experiments remain complete.
