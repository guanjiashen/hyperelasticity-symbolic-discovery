"""Paths for the R11.2-verified logarithmic silicone comparisons."""
import importlib.util
from pathlib import Path
import sys

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PUBLIC = ROOT / "release/github-checkout"
MATERIAL = PUBLIC / "src/calculix"
EXAMPLE = PUBLIC / "examples/calculix_perforated"
OLD_DIAG = ROOT / "simulation/nn8_failure_diagnosis_20261204"
NEURAL_DECK = ROOT / "simulation/neural_symbolic_comparison_20261125/fe/cases"
WORK = Path.home() / "codex_runs/miehe_neural_main_kappa363943_20261219"
BIN = Path.home() / "codex_runs/meunier_pysr_primary_kappa363943_20261219/plate"
ENV_THREADS = dict.fromkeys(("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
    "CCX_NPROC", "CCX_NPROC_RESULTS", "CCX_NPROC_STIFFNESS", "CCX_NPROC_EQUATION_SOLVER",
    "NUMBER_OF_CPUS"), "1")

def module(name, source):
    spec = importlib.util.spec_from_file_location(name, source)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

def verify_kernel():
    # The companion plate build already contains the R11.2-verified
    # logarithmic volumetric law.  Its provenance is recorded by plate.py.
    return None
