"""Compatibility entry point for the plate Newton and model comparison panels."""
from pathlib import Path
import subprocess
import sys

if __name__ == "__main__":
    target = Path(__file__).resolve().parents[2] / "neural_comparison/figures.py"
    subprocess.run([sys.executable, target, *sys.argv[1:]], check=True)
