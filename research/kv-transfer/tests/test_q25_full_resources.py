import importlib.util
import sys
from pathlib import Path


SCRIPT = Path(__file__).parents[3] / "campaign/q25-full-benchmark/resources.py"
SPEC = importlib.util.spec_from_file_location("q25_full_resources", SCRIPT)
assert SPEC and SPEC.loader
resources = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = resources
SPEC.loader.exec_module(resources)


def test_resource_loader_imports_repository_rotary_adapter():
    assert resources.QwenRotaryAdapter.__module__ == "kvt.modeling"
