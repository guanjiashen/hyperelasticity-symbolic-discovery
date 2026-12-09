"""Paths relative to this checkout, with generated files under output/."""
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = ROOT / "data" / "figure_data" / "current"
FIGURE2 = DATA / "figure2"
FIGURE3 = DATA / "figure3"
FIGURE4 = DATA / "figure4"
OUTPUT = HERE / "output"
