"""
Pytest configuration for Helmet Violation Detection System tests.

Adds the Code_base directory to sys.path so modules import consistently
regardless of where pytest is invoked from.
"""

import sys
from pathlib import Path

CODE_BASE = Path(__file__).resolve().parent.parent
if str(CODE_BASE) not in sys.path:
    sys.path.insert(0, str(CODE_BASE))
