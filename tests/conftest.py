import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # run from anywhere: `python -m pytest tests`
LAB = ROOT / "tests" / "data" / "lab_2026-12-17"
