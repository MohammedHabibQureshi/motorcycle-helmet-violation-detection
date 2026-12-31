#!/usr/bin/env python
"""
Helmet Violation Detection System - Main Entry Point
"""

import sys
from pathlib import Path

# Add Code_base to path for imports
sys.path.insert(0, str(Path(__file__).parent))

from settings import load_config
from interface.cli import main

# Load config before running
load_config()

if __name__ == "__main__":
    sys.exit(main())