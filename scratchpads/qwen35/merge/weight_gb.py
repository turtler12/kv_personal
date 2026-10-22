"""ModelSpec.weight_gb of the Qwen3.5 models: resident bytes of a meta build of the pinned config, as
tests/models/test_layout.py::test_weight_gb_matches_meta_build counts them (1e9 B)."""
from huggingface_hub import constants

from kvt.models import placement as P
from kvt.models import registry

for name in ("qwen3.5-0.8b", "qwen3.5-4b"):
    spec = registry.model_spec(name)
    cfg = registry.hf_config(spec, cache_dir=constants.HF_HUB_CACHE, local_files_only=True)
    mb = P.module_bytes(P.meta_model(cfg, spec), spec.weights)
    total = sum(mb.layers) + sum(b for _, b in mb.first) + sum(b for _, b in mb.last)
    print(name, round(total / P.GB, 2))
