# Proposed persistent GPU SSH permissions

Status: installed through approved execution after the user selected **Ask for
approval**. The installed file matches the validated proposal exactly. Existing
settings and rules were preserved. See `installation-receipt.json`.

An approved A100 observation succeeded at 2026-10-12 02:51 UTC: four training
arms are complete and the 64K arm is running at 2/8. Ordinary sandbox SSH still
failed, so automatic use of the installed rules is not yet verified. Restart
Codex as required by the official rule-loading instructions, then verify access.
The H100 host still needs first-use host-key trust; the registration request was
rejected by automatic review and no key was recorded.

Earlier history: the user explicitly approved this exact installation with “just do it
bro.” A subsequent normal review acknowledged that exact approval but still
rejected installation because the current policy prohibits escalation. User
authorization is now complete. Do not ask for that authorization again; a
supported app permission change is still needed before installation can run.

The requested destination is
`/Users/medha/.codex/rules/gpu-experiments-20261012.rules`.
The proposed file is `gpu-ssh.rules`, SHA-256
`93765da253da9bb771d8e53a2acc5f6016d0b70a16f4d64167006a4933540902`.

It grants persistent execution exceptions for exactly three command prefixes:

- `ssh -o BatchMode=yes -o ConnectTimeout=15 -- ubuntu@82.70.210.241`
- `ssh -o BatchMode=yes -o ConnectTimeout=15 -- ubuntu@192.222.53.65`
- `python3 /Users/medha/Desktop/yc/kv_cache/results/cross-family-long-context-training-20261009/observe_training_v5.py`

The SSH prefixes permit matching remote commands generally, including experiment
launches. They do not enforce which commands can be run on the remote machine.
They are not generic SSH/Python permissions or global network access. The
scientific protocol, occupancy checks, preservation requirements, and restrictions
on private transfers remain in force. The protected host 192.222.52.111 is not
granted an exception. H100 experiment scope remains unresolved.

Eight policy-matching checks passed using the installed Codex CLI 0.144.6 and
the existing user rule file plus this proposal. They cover both approved hosts,
the absolute observer invocation, the protected host, an unapproved host, generic
SSH/Python, and a relative observer path. See `validation.json`. This is a local
configuration check, not proof of connectivity or a training/evaluation audit.

## Activation still required

Installation is complete. Do not reinstall or add a duplicate rule file. The
remaining activation step is to restart Codex and verify the rules are loaded.
The existing task did not automatically gain direct sandbox network access.

After an authorized installation, restart Codex to load the rules, then verify
read-only SSH access and use the existing observer before any experiment action.
Rules are loaded at startup; this proposal does not establish that an existing
task will hot-reload them. Managed restrictions may still take precedence.

Sources:
- https://learn.chatgpt.com/docs/agent-configuration/rules
- https://learn.chatgpt.com/docs/sandboxing#how-permissions-work
- https://learn.chatgpt.com/docs/automations#permissions-and-security-model

Automatic review stated that persistent execution-rule changes broaden the
security boundary, that exact persistent-policy authorization was missing, and
that the current approval policy prohibits escalation. No install retry followed.
