"""Mathematical core for real KV-transfer experiments.

The package intentionally imports no heavy optional dependencies at module import time.
Functions that need PyTorch import it lazily when called.
"""

from __future__ import annotations

__all__ = ["__version__"]

__version__ = "0.1.0"
