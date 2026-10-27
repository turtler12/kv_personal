# Task Adapter SDK

The task adapter SDK provides a filesystem-backed project lifecycle without adding a
second model implementation. Training plans write explicit `RunConfig` JSON and invoke
the existing task corpus, trace generation, and `kvt learn` paths.

## JSONL input

A project can retain the source rows used to define a task. Each non-empty line must be
a JSON object. Fields are task-specific, but stable `id`, document/context, question,
and answer fields are recommended.

```jsonl
{"id":"paper-01-q1","context":"Paper text ...","question":"Which claim is supported?","answer":"B"}
{"id":"paper-02-q1","context":"Another document ...","question":"Summarize the result.","answer":"The result is ..."}
```

The SDK validates the JSONL container format and stores a canonical copy at
`<project>/data/task.jsonl`. Existing `kvt.taskdata` builders remain responsible for
benchmark-specific validation and conversion.

## Python lifecycle

```python
from kvt.task_sdk import TaskAdapterProject

project = TaskAdapterProject.from_jsonl(
    "runs/paperqa-adapter",
    "data/paperqa.jsonl",
    name="paperqa-adapter",
    bench="bamboo",
    variant="B4",
    prefill="1.7B",
    decode="8B",
)

project.prepare()

# Inspect all commands and configs without running model code.
project.train(dry_run=True)
print(project.status())

# Execute locally. Successful command ids are skipped after an interruption.
project.train(resume=True)

# Uses kvt.task_eval if that optional module is installed.
metrics = project.evaluate(split="test")
package_dir = project.package()
```

`TaskAdapterProject.open(path)` resumes an existing project from
`project-state.json`. `prepare()` and `package()` compose with `kvt.task_project` when
that optional module exists. `evaluate()` composes with `kvt.task_eval`. These modules
are imported only when the corresponding lifecycle operation runs, so they are not a
hard dependency of the SDK.

## Local or scheduled runners

A runner receives a `CommandSpec` plus keyword-only `cwd` and `env`. Return an integer,
a mapping with `returncode`, or a `subprocess.CompletedProcess`.

```python
submitted = []

def scheduler(command, *, cwd, env):
    submitted.append({
        "id": command.id,
        "argv": list(command.argv),
        "cwd": str(cwd),
        "env": dict(env),
    })
    return {"returncode": 0}

project.train(runner=scheduler)
```

The default runner uses `subprocess.run`. Command records are appended to
`training/commands.jsonl`. Only records with `state: "succeeded"` count as complete,
so failed commands are retried and dry-run records never mask real work.

## B0-B4 ladder

| Variant | Existing paths orchestrated |
| --- | --- |
| B0 | task corpus build and validation, train/val native trace generation |
| B1 | B0 plus task-corpus ridge |
| B2 | B1 plus HeteroFold trace calibration |
| B3 | B1 plus KVLingo trace distillation |
| B4 | B1 plus both HeteroFold and KVLingo |

Every fit command points to a materialized config under `training/configs/` and runs:

```text
python -m kvt --device cuda:0 learn --prefill <A> --decode <B> \
  --run-config <config.json> --fit-device cuda:0
```

The corpus and trace phases explicitly invoke `python -m kvt.taskdata` and
`python -m kvt.reason`. Model training remains in the existing `kvt` implementation.

## Artifacts and status

A project contains:

```text
project-state.json
 data/task.jsonl
 training/configs/<bench>-<method>.json
 training/commands.jsonl
 training/package-manifest.json
 package/manifest.json
```

`project.status()` combines lifecycle state with per-command state. The package
manifest includes file sizes and SHA-256 digests, the selected variant, model pair,
and current orchestration status.
