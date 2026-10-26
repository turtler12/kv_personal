"""vLLM decode of kvt prefixes: a KV connector injecting exported GLM-5.3 caches (``inject``), the driver (``decode``),
the shared on-disk layout (``layout``, torch + safetensors only) and GPU gates (``gates/``). Never imports ``kvt``."""
