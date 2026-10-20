# ifc R2-gen → core (R4)

## 1. `kvt/gen/base.py::make_generator`: delete it (or pass the globals)
Generators now take the globals sections they read: `LocalGenerator(spec, *, placement, speed, loop)` /
`LocalGenerator.from_adapter(adapter, *, speed, loop)` (the `[loop]` rule for `stop_loops` requests) and
`OpenRouterGenerator(spec, endpoint, *, speed, reask, ...)` (the `[reask]` empty-answer rule). `make_generator` passes
neither, so it raises `TypeError` today. Nothing in `kvt/` calls it (`evals/run.py` builds both generators directly).
Its only test now builds `LocalGenerator` directly.

Proposed: delete `make_generator` and its `__all__` entry. If you want to keep it:
```python
def make_generator(spec, backend, *, placement, speed, rules: GlobalsConfig) -> Generator:
    if backend.kind == "hf":
        ...
        return LocalGenerator(spec, placement=placement, speed=speed, loop=rules.loop)
    if backend.kind != "openrouter":
        raise ValueError(f"backend {backend.spec_str()} never generates")
    return OpenRouterGenerator(spec, backend.endpoint, speed=speed, reask=rules.reask)
```

## 2. `keys.result_globals`: OpenRouter arms read `reask`
On an OpenRouter-backed generating arm, `reask.empty_accept_from` decides whether a finished reply with an empty answer
is kept or asked again. That changes row content. `result_globals(spec)` hashes `sampling` + `loop` but not `reask`.
Proposed: add `"reask"` to the hashed sections for openrouter arms only (`arm_fields` knows the backend), so local
results keep their keys. Until then the rule is unhashed for OpenRouter natives.
