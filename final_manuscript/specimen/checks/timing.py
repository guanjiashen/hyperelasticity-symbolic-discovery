"""Benchmark the manuscript material in new directories, preserving all published timings."""
import argparse
from pathlib import Path
import subprocess
import sys

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", required=True, type=Path)
    args = parser.parse_args()
    source = Path(__file__).resolve().parents[2] / "neural_comparison/run_benchmark.py"
    for protocol in ("evaluation", "architecture"):
        subprocess.run([sys.executable, source, "--energy", "pysr", "--protocol", protocol,
                        "--output", args.work / ("timing_" + protocol)], check=True)
