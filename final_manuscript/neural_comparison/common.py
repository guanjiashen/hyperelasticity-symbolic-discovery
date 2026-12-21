"""Paths for the R11.2-verified logarithmic silicone comparisons."""
import importlib.util
import os
from pathlib import Path
import sys

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PUBLIC = ROOT
MATERIAL = PUBLIC / "src/calculix"
EXAMPLE = PUBLIC / "examples/calculix_perforated"
NEURAL_DECK = HERE / "decks"
WORK = Path(os.environ.get("NEURAL_WORK", ROOT / "build/neural")).expanduser().resolve()
PLATE = Path(os.environ.get("PLATE_WORK", ROOT / "build/plate")).expanduser().resolve()
BIN = PLATE / "plate"
LIBRARY = Path(os.environ.get("COMPARISON_LIBRARY",
                              PLATE / "timing_evaluation/build/libcomparison.so")).expanduser().resolve()
ENV_THREADS = dict.fromkeys(("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
    "CCX_NPROC", "CCX_NPROC_RESULTS", "CCX_NPROC_STIFFNESS", "CCX_NPROC_EQUATION_SOLVER",
    "NUMBER_OF_CPUS"), "1")

def module(name, source):
    spec = importlib.util.spec_from_file_location(name, source)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

def verify_kernel():
    if not (BIN / "ccx_trace").is_file():
        raise FileNotFoundError(f"Run specimen/plate.py with --work {PLATE} first")
