import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def pytest_runtest_setup(item):
    for name in list(os.environ):
        if name.startswith("ONE_TRIANGLE_"):
            os.environ.pop(name)
