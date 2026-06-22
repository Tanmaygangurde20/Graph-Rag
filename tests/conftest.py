"""Shared pytest fixtures and configuration.

Makes the ``src/`` layout importable without requiring ``pip install -e .``
during local development. CI should install the package properly via
``pip install -e .[dev]`` so this shim is harmless there.
"""

import sys
from pathlib import Path

# Add src/ to sys.path so `import graphrag` works without editable-install
SRC_DIR = Path(__file__).parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
