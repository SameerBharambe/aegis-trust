#!/usr/bin/env python3
"""Run the deterministic AegisTrust control-plane benchmark from scripts/."""

from __future__ import annotations

import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "benchmarks" / "run_bench.py"
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "benchmarks"))
runpy.run_path(str(BENCH), run_name="__main__")
