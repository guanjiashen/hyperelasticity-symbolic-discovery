"""Rebuild the four SI S4 invariant gradients without either impact solver."""
import argparse
import ctypes as ct
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import tempfile

import mpmath as mp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src/openradioss"))
from sympy_bundle import generate_bundle


def reference_energy(expression):
    """Parse only the frozen I1 polynomials, independently of SymPy and its derivatives."""
    terms = []
    for term in expression.split("+"):
        match = re.fullmatch(r"\(([-.\de]+)\)\*I1\*\*\((\d+)\)\*I2\*\*\(0\)", term)
        if not match:
            raise ValueError(f"Not a frozen golf-ball monomial: {term}")
        terms.append((mp.mpf(match[1]), int(match[2])))
    return lambda x, y: sum(c * x**p for c, p in terms)


def audit(gradient, config):
    energy = reference_energy(config["energy"])
    gradient.argtypes = [ct.POINTER(ct.c_double)] * 4
    gradient.restype = None
    domain = config["validation_domain"]
    lo, hi = domain["I1"]
    bottom, top = domain["I2"]
    absolute = scaled = 0.0
    for k in range(128):
        x = lo + (hi - lo) * k / 127
        y = bottom + (top - bottom) * ((73 * k) % 128) / 127
        args = [ct.c_double(v) for v in (x, y, math.nan, math.nan)]
        gradient(*(ct.byref(v) for v in args))
        expected = [float(mp.diff(energy, (mp.mpf(x), mp.mpf(y)), order))
                    for order in ((1, 0), (0, 1))]
        actual = [v.value for v in args[2:]]
        if not all(map(math.isfinite, actual + expected)):
            raise ValueError(f"Nonfinite gradient at state {k}")
        error = max(abs(a - b) for a, b in zip(actual, expected))
        absolute = max(absolute, error)
        scaled = max(scaled, error / max(1.0, *map(abs, expected)))
    return {"states": 128, "domain": domain, "maximum_absolute_error": absolute,
            "maximum_scaled_error": scaled}


def verify():
    archive = json.loads((HERE / "results/fixed_energy_validation.json").read_text())
    results = {}
    with tempfile.TemporaryDirectory() as tmp, mp.workdps(80):
        for model in ("AB", "SR"):
            config = json.loads((HERE / "models" / f"{model}.json").read_text())
            target = Path(tmp) / model
            generate_bundle(config, target)
            # Extract the same two entry points used in USER01. No solver SDK is needed.
            source = (target / "luser01.f90").read_text()
            gradients = source[source.index("subroutine sr_gradient_1("):]
            if model == "SR":
                frozen = (HERE / "generated/SR/luser01.f90").read_text()
                if gradients.strip() != frozen[frozen.index("subroutine sr_gradient_1("):].strip():
                    raise ValueError("Regenerated SR gradients differ from the impact library")
            (target / "gradients.f90").write_text(gradients)
            subprocess.run(["gfortran", "-O3", "-shared", "-fPIC", "gradients.f90", "-o", "check.so"],
                           cwd=target, check=True)
            lib = ct.CDLL(str(target / "check.so"))
            for i, region in enumerate(("core", "cover"), 1):
                name = f"golf_{model}_{region}"
                saved = archive["energies"][name]
                symbol = f"sr_gradient_{i}_"
                if saved["symbol"] != symbol:
                    raise ValueError(f"Unexpected gradient symbol for {name}")
                result = audit(getattr(lib, symbol), config["materials"][region])
                for key in ("states", "domain"):
                    if saved[key] != result[key]:
                        raise ValueError(f"Changed {key} for {name}")
                for record in (result, saved):
                    if not 0 <= record["maximum_scaled_error"] < archive["scaled_tolerance"]:
                        raise ValueError(f"Scaled gradient error for {name}: {record}")
                results[name] = result
    worst = max(r["maximum_scaled_error"] for r in archive["energies"].values())
    if results.keys() != archive["energies"].keys() or worst != archive["maximum_scaled_error"]:
        raise ValueError("Inconsistent four-model gradient archive")
    return {"energies": results, "maximum_scaled_error": max(r["maximum_scaled_error"] for r in results.values())}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = verify()
    text = json.dumps(report, indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    print(text)
