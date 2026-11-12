"""Supported customer model names and gateway routing keys."""

MODEL_ALIASES = {
    "qwen3-8b": "qwen3-8b",
    "qwen3.8-27b": "qwen3.8-27b",
}

ROUTE_ENV_KEYS = {
    "qwen3-8b": "QWEN3_8B",
    "qwen3.8-27b": "QWEN3_8_27B",
}


def resolve_model(model: str) -> str:
    if not isinstance(model, str) or model not in MODEL_ALIASES:
        supported = ", ".join(MODEL_ALIASES)
        raise ValueError(f"unsupported model {model!r}; expected one of: {supported}")
    return MODEL_ALIASES[model]
