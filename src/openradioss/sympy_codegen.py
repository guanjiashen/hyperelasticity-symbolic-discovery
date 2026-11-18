#!/usr/bin/env python3
"""Generate compiled invariant-energy evaluators from a restricted SR expression.

Python/SymPy runs once before time integration. Generated evaluators contain
fixed double-precision expressions and have no Python/SymPy dependency.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
from typing import Any

import numpy as np
import sympy as sp

SCHEMA = "sr_sympy_codegen_v1"
I1, I2 = sp.symbols("I1 I2", positive=True)
INPUTS = {"I1": I1, "I2": I2}
FUNCTIONS = {"exp": sp.exp, "log": sp.log, "sqrt": sp.sqrt}
TAG = "INVARIANT_GENERATED_SYMPY_V1"
FLAT_HEADER = "SR_SYMPY_MATERIAL_V1"
SOURCE_ARTIFACTS = frozenset({
    "sr_generated.f90", "sr_generated.c", "sr_generated.h",
    "luser01.f90", "lecmuser01.f90", "material.flat", "material_card.rad", "build.sh",
})
# Only these explicitly owned files are replaced on regeneration. In particular,
# a compiled old-model library must not survive a change of model or backend.
MANAGED_ARTIFACTS = SOURCE_ARTIFACTS | {"model.json", "libraduser_sympy.so"}


def _number(value: Any) -> sp.Expr:
    if isinstance(value, bool) or not isinstance(value, (str, int, float)):
        raise ValueError("Parameters must be finite real decimal numbers.")
    text = str(value)
    if not re.fullmatch(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?", text):
        raise ValueError(f"Not a real decimal number: {text!r}")
    if not math.isfinite(float(text)):
        raise ValueError("Parameters must be finite.")
    # Exact decimal rationals keep both symbolic identities and generated hashes
    # reproducible; the printers turn them into floating-point expressions.
    return sp.Rational(text)


def parse_expression(text: str, parameters: dict[str, Any] | None = None) -> sp.Expr:
    """Parse arithmetic with an AST whitelist; never eval/sympify source text."""
    parameters = parameters or {}
    names = dict(INPUTS)
    for name, value in parameters.items():
        if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", name) or name in (*INPUTS, *FUNCTIONS):
            raise ValueError(f"Invalid or reserved parameter name: {name!r}")
        names[name] = _number(value)
    if not isinstance(text, str) or len(text) > 100_000:
        raise ValueError("Energy must be a reasonably sized expression string.")
    # PySR exports use **; accept ^ only as a mathematical power alias.
    tree = ast.parse(text.replace("^", "**"), mode="eval")
    if sum(1 for _ in ast.walk(tree)) > 10_000:
        raise ValueError("Expression is too large.")

    def visit(node: ast.AST) -> sp.Expr:
        if isinstance(node, ast.Constant):
            return _number(node.value)
        if isinstance(node, ast.Name):
            if node.id not in names:
                raise ValueError(f"Unknown symbol: {node.id!r}")
            return names[node.id]
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value = visit(node.operand)
            return value if isinstance(node.op, ast.UAdd) else -value
        if isinstance(node, ast.BinOp):
            left, right = visit(node.left), visit(node.right)
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if isinstance(node.op, ast.Div):
                return left / right
            if isinstance(node.op, ast.Pow):
                if right.free_symbols or right.is_real is not True:
                    raise ValueError("Power exponents must be fixed finite real constants.")
                if not math.isfinite(float(right)) or abs(float(right)) > 1000:
                    raise ValueError("Power exponent is nonfinite or exceeds the supported magnitude 1000.")
                return left**right
            raise ValueError("Supported binary operators are +, -, *, / and **.")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id not in FUNCTIONS or len(node.args) != 1 or node.keywords:
                raise ValueError("Only one-argument exp, log and sqrt calls are supported.")
            return FUNCTIONS[node.func.id](visit(node.args[0]))
        raise ValueError(f"Unsupported expression syntax: {type(node).__name__}")

    expression = visit(tree.body)
    if expression.has(sp.zoo, sp.oo, -sp.oo, sp.nan, sp.I):
        raise ValueError("Energy contains a nonreal or nonfinite constant.")
    return expression


def _payload(config: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    constitutive = config.get("constitutive", {})
    expression = config.get("energy", constitutive.get("isochoric_energy"))
    if not isinstance(expression, str):
        raise ValueError("Provide energy or constitutive.isochoric_energy.")
    return expression, config.get("parameters", {})


def _domain(config: dict[str, Any]) -> dict[str, list[float]]:
    domain = config.get("validation_domain", {})
    valid = config.get("valid_domain", {})
    answer = {}
    for name, default in (("I1", [3.0, 10.0]), ("I2", [3.0, 20.0])):
        bounds = domain.get(name, valid.get(name + "_range", default))
        if len(bounds) != 2:
            raise ValueError(f"{name} validation bounds need two numbers.")
        lower, upper = map(float, bounds)
        if not all(map(math.isfinite, (lower, upper))) or lower < 3.0 or upper < lower:
            raise ValueError(f"Require finite 3 <= {name}_min <= {name}_max.")
        answer[name] = [lower, upper]
    return answer


def _finite_real(expression: sp.Expr, label: str) -> float:
    numeric = sp.N(expression, 50)
    if numeric.is_real is not True:
        raise ValueError(f"{label} is not real at the reference state.")
    value = float(numeric)
    if not math.isfinite(value):
        raise ValueError(f"{label} is nonfinite at the reference state.")
    return value


def _screen(expressions: list[sp.Expr], domain: dict[str, list[float]]) -> dict[str, Any]:
    axes = [np.linspace(*domain[name], 17) for name in ("I1", "I2")]
    x, y = np.meshgrid(*axes, indexing="ij")
    evaluator = sp.lambdify((I1, I2), expressions, modules="numpy", cse=True)
    with np.errstate(all="ignore"):
        values = evaluator(x, y)
    for value in values:
        array = np.asarray(value)
        if np.iscomplexobj(array) or not np.all(np.isfinite(array)):
            raise ValueError("Energy/derivatives are nonreal or nonfinite on the declared validation grid.")
    return {"domain": domain, "grid_per_axis": 17, "grid_points": 289,
            "reference_state": [3.0, 3.0], "all_sampled_values_finite_real": True,
            "scope": "Finite sampled screening, not a domain-wide admissibility or stability proof."}


def _cse(expressions: list[sp.Expr]):
    lower = {I1: sp.Symbol("i1", positive=True), I2: sp.Symbol("i2", positive=True)}
    # Round fixed numerical coefficients once to more than double precision.
    # Otherwise exact decimal rationals may leave huge default-kind integer
    # literals in Fortran products even though their final values are small.
    lowered = [sp.N(expression, 17).xreplace(lower) for expression in expressions]
    reciprocal_temporaries = []
    replacements = {}
    for symbol in lower.values():
        negative_powers = {power for expression in lowered for power in expression.atoms(sp.Pow)
                           if power.base == symbol and power.exp.is_Integer and power.exp < 0}
        if len(negative_powers) > 1:
            reciprocal = sp.Symbol(f"sr_inv{len(reciprocal_temporaries)}")
            reciprocal_temporaries.append((reciprocal, 1/symbol))
            replacements.update({power: reciprocal**(-power.exp) for power in negative_powers})
    lowered = [expression.xreplace(replacements) for expression in lowered]
    temporaries, reduced = sp.cse(lowered, symbols=sp.numbered_symbols("sr_t"),
                                  optimizations="basic", order="canonical")
    return reciprocal_temporaries + temporaries, reduced


def _fortran_routine(name: str, outputs: list[str], expressions: list[sp.Expr]) -> tuple[str, dict[str, int]]:
    temporaries, reduced = _cse(expressions)
    lines = [f"pure subroutine {name}(i1, i2, {', '.join(outputs)})", "  implicit none",
             "  double precision, intent(in) :: i1, i2",
             f"  double precision, intent(out) :: {', '.join(outputs)}"]
    lines += [f"  double precision :: {symbol}" for symbol, _ in temporaries]
    for target, expression in [*temporaries, *zip(outputs, reduced)]:
        printed = sp.fcode(expression, assign_to=str(target), standard=95, source_format="free")
        lines += ["  " + line for line in printed.splitlines()]
    lines += [f"end subroutine {name}", ""]
    return "\n".join(lines), {"cse_temporaries": len(temporaries),
        "symbolic_operations_before": int(sum(sp.count_ops(x) for x in expressions)),
        "symbolic_operations_after": int(sum(sp.count_ops(x) for _, x in temporaries) + sum(sp.count_ops(x) for x in reduced))}


def _c_routine(name: str, outputs: list[str], expressions: list[sp.Expr]) -> tuple[str, str]:
    temporaries, reduced = _cse(expressions)
    signature = f"void {name}(double i1, double i2, " + ", ".join(f"double *{x}" for x in outputs) + ")"
    lines = [signature + " {"]
    lines += [f"  const double {symbol} = {sp.ccode(value, standard='C99')};" for symbol, value in temporaries]
    lines += [f"  *{name} = {sp.ccode(value, standard='C99')};" for name, value in zip(outputs, reduced)]
    lines += ["}", ""]
    return "\n".join(lines), signature + ";"


def _replace_once(text: str, old: str, new: str) -> str:
    if text.count(old) != 1:
        raise ValueError(f"USER01 template anchor must occur once: {old!r}")
    return text.replace(old, new)


def _clear_managed_artifacts(output: Path) -> None:
    """Clear only fixed owned filenames, without recursion or following links."""
    resolved = output.resolve()
    paths = [resolved / name for name in sorted(MANAGED_ARTIFACTS)]
    # Preflight the whole set before changing any existing generated artifact.
    for path in paths:
        if path.parent != resolved:
            raise ValueError("Generated artifact escaped its output directory.")
        if path.exists() and path.is_dir() and not path.is_symlink():
            raise ValueError(f"Generated artifact path is a directory: {path}")
    for path in paths:
        if path.exists() or path.is_symlink():
            path.unlink()


def _starter(model_hash: str, gradient: str) -> str:
    first, second = int(model_hash[:8], 16), int(model_hash[8:16], 16)
    # The common Engine callback uses its existing parameter layout, reserving
    # one zero record internally; no placeholder energy is exported or fitted.
    source = f'''subroutine lecmuser01(iin, iout, uparam, maxuparam, nuparam, &
                      nuvar, ifunc, maxfunc, nfunc, stifint, userbuf)
  use law_user
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
  implicit none
  integer, intent(in) :: iin, iout, maxuparam, maxfunc
  integer, intent(out) :: nuparam, nuvar, nfunc
  integer, intent(inout) :: ifunc(maxfunc)
  double precision, intent(out) :: uparam(maxuparam), stifint
  type(ulawbuf), intent(inout) :: userbuf
  integer :: unit, ios, iform
  character(len=512) :: mode, path, header, tag, model_hash
  double precision :: nu, sigcut, bulk, declared_gref, gref, w1, w2
  double precision :: i1min, i1max, i2min, i2max, rmse
  if (maxuparam < 80) then
    write(iout,*) 'SymPy USER01 needs at least 80 UPARAM entries'
    call arret(1)
    return
  end if
  read(iin,'(A)',iostat=ios) mode
  if (ios /= 0 .or. trim(adjustl(mode)) /= 'PACKAGE') then
    write(iout,*) 'Generated SymPy USER01 requires PACKAGE mode'
    call arret(1)
    return
  end if
  read(iin,'(A)') path
  read(iin,*) nu, sigcut
  read(iin,*) iform
  open(newunit=unit, file=trim(adjustl(path)), status='old', action='read', iostat=ios)
  if (ios /= 0) then
    write(iout,*) 'Cannot open generated SymPy metadata package'
    call arret(1)
    return
  end if
  read(unit,'(A)') header
  read(unit,'(A)') tag
  read(unit,'(A)') model_hash
  if (trim(header) /= '{FLAT_HEADER}' .or. trim(tag) /= '{TAG}' .or. &
      trim(model_hash) /= '{model_hash}') then
    write(iout,*) 'Generated model/package mismatch: regenerate and rebuild together'
    call arret(1)
    return
  end if
  read(unit,*) bulk
  read(unit,*) declared_gref
  read(unit,*) i1min, i1max
  read(unit,*) i2min, i2max
  read(unit,*) rmse
  close(unit)
  call sr_starter_gradient(3.0d0, 3.0d0, w1, w2)
  gref = 2.0d0*(w1+w2)
  if (.not. ieee_is_finite(gref) .or. .not. ieee_is_finite(declared_gref) .or. &
      gref <= 0.0d0 .or. abs(gref-declared_gref) > 1.0d-12*max(1.0d0,abs(gref))) then
    write(iout,*) 'Invalid generated initial modulus or metadata mismatch'
    call arret(1)
    return
  end if
  if (.not. ieee_is_finite(bulk) .or. bulk <= 0.0d0 .or. .not. ieee_is_finite(nu) .or. &
      nu < 0.0d0 .or. nu >= 0.5d0 .or. (iform /= 1 .and. iform /= 2)) then
    write(iout,*) 'Require positive bulk modulus, 0 <= nu < 0.5 and IFORM 1 or 2'
    call arret(1)
    return
  end if
  if (sigcut <= 0.0d0) sigcut=1.0d20
  uparam(:)=0.0d0
  uparam(1)=3.0d0
  uparam(2)=1.0d0
  uparam(6)=bulk
  uparam(7)=sigcut
  uparam(8)=dble(iform)
  uparam(9)=gref
  uparam(10)=nu
  uparam(11)=i1min
  uparam(12)=i1max
  uparam(13)=i2min
  uparam(14)=i2max
  uparam(15)=rmse
  uparam(78)={first}.0d0
  uparam(79)={second}.0d0
  nuparam=80
  nuvar=3
  nfunc=0
  if (maxfunc > 0) ifunc(1)=0
  stifint=bulk+4.0d0*gref/3.0d0
  write(iout,*) 'USER01: generated SymPy invariant energy'
  write(iout,*) 'Model SHA256: {model_hash}'
  write(iout,*) 'Initial shear modulus:',gref
  write(iout,*) 'Bulk modulus:',bulk
end subroutine lecmuser01

'''
    # OpenRadioss arret(1) can finish Starter with process status zero before a
    # restart is written. Use a flushed, unambiguous fatal exit for this backend.
    source = source.replace("call arret(1)",
        "flush(iout)\n    error stop 'Generated SymPy USER01: invalid input or model mismatch'")
    return source + gradient.replace("sr_gradient", "sr_starter_gradient")


def _openradioss(output: Path, metadata: dict[str, Any], gradient: str) -> None:
    template = Path(__file__).resolve().parent / "userlib" / "luser01.f90"
    source = template.read_text(encoding="utf-8")
    old = "call eval_invariant_poly_derivatives(uparam, nterms, i1bar, i2bar, w1, w2)"
    source = _replace_once(source, old, "call sr_gradient(i1bar, i2bar, w1, w2)")
    first, second = metadata["restart_model_id_words"]
    guard = f'''  ! Model identifier is checked once per callback, before material points.
  if (nuparam < 80) error stop 'SymPy USER01: incompatible restart parameter count'
  if (nint(uparam(1)) /= 3 .or. uparam(78) /= {first}.0d0 .or. &
      uparam(79) /= {second}.0d0) error stop 'SymPy USER01: incompatible restart/model'

'''
    source = _replace_once(source, "  if (nint(uparam(1)) /= 2) then", guard + "  if (nint(uparam(1)) /= 3) then")
    # The generic derivative helper remains as an unused reference in the
    # template; only sr_gradient is called for generated models.
    (output / "luser01.f90").write_text(source + "\n" + gradient, encoding="utf-8", newline="\n")
    (output / "lecmuser01.f90").write_text(_starter(metadata["model_sha256"], gradient), encoding="utf-8", newline="\n")
    domain = metadata["sampled_validation"]["domain"]
    lines = [FLAT_HEADER, TAG, metadata["model_sha256"],
             f'{metadata["bulk_kappa"]:.17g}', f'{metadata["initial_shear_modulus"]:.17g}',
             " ".join(f"{v:.17g}" for v in domain["I1"]),
             " ".join(f"{v:.17g}" for v in domain["I2"]),
             f'{metadata["rmse"]:.17g}']
    (output / "material.flat").write_text("\n".join(lines) + "\n", encoding="ascii", newline="\n")
    build = '''#!/usr/bin/env bash
set -euo pipefail
ROOT="${OPENRADIOSS_ROOT:?Set OPENRADIOSS_ROOT to the OpenRadioss source/build tree}"
export RAD_USERLIB_SDK_PATH="$ROOT/tools/userlib/userlib_sdk/userlib_sdk"
export RAD_USERLIB_ARCH="linux64_gfortran"
cd "$(dirname "${BASH_SOURCE[0]}")"
"$RAD_USERLIB_SDK_PATH/$RAD_USERLIB_ARCH/build_userlib.bash" \\
  starter="lecmuser01.f90" engine="luser01.f90" outfile="libraduser_sympy.so" -free
test -s libraduser_sympy.so
'''
    (output / "build.sh").write_text(build, encoding="ascii", newline="\n")
    card = f'''/MAT/USER01/1
Generated_SymPy_energy
# RHO_I (example only: use the actual material density)
1.1e-9
PACKAGE
material.flat
# NU SIGCUT
{metadata["poisson_ratio"]:.17g} 1.0e30
# IFORM
2
'''
    (output / "material_card.rad").write_text(card, encoding="ascii", newline="\n")


def generate_model(config: dict[str, Any], output: str | Path, *,
                   languages: tuple[str, ...] = ("fortran", "c"),
                   hessian: bool = True, openradioss: bool = False) -> dict[str, Any]:
    """Generate fixed scalar evaluators and optional OpenRadioss adapter files.

    Config accepts ``energy``/``parameters`` or an existing material package's
    ``constitutive.isochoric_energy``. Output files are deterministic.
    """
    if not languages or any(language not in ("fortran", "c") for language in languages):
        raise ValueError("languages must contain fortran and/or c.")
    raw, parameters = _payload(config)
    original = parse_expression(raw, parameters)
    reference = original.subs({I1: 3, I2: 3})
    _finite_real(reference, "Energy")
    energy = original - reference
    w1, w2 = sp.diff(energy, I1), sp.diff(energy, I2)
    second = [sp.diff(w1, I1), sp.diff(w1, I2), sp.diff(w2, I2)]
    all_expressions = [energy, w1, w2] + second
    for expression in all_expressions:
        _finite_real(expression.subs({I1: 3, I2: 3}), "Energy or derivative")
    gref = _finite_real(2*(w1+w2).subs({I1: 3, I2: 3}), "Initial shear modulus")
    if gref <= 0:
        raise ValueError("Initial shear modulus must be positive.")
    domain = _domain(config)
    screening = _screen(all_expressions, domain)
    constitutive = config.get("constitutive", {})
    bulk = float(config.get("bulk_kappa", constitutive.get("bulk_kappa", 0)))
    nu = float(config.get("poisson_ratio", 0.495))
    if not math.isfinite(nu) or not 0 <= nu < 0.5:
        raise ValueError("Require 0 <= poisson_ratio < 0.5.")
    if bulk <= 0:
        bulk = 2*gref*(1+nu)/(3*(1-2*nu))
    if not math.isfinite(bulk) or bulk <= 0:
        raise ValueError("Bulk modulus must be finite and positive.")
    canonical = sp.srepr(energy)
    model_hash = hashlib.sha256((SCHEMA + "\n" + canonical).encode("utf-8")).hexdigest()
    metadata = {"schema": SCHEMA, "sympy_version": sp.__version__,
        "source_expression": raw, "parameters": parameters,
        "canonical_energy": str(energy), "canonical_sympy_srepr": canonical,
        "derivatives": {"dW_dI1": str(w1), "dW_dI2": str(w2),
                        "d2W_dI1I1": str(second[0]), "d2W_dI1I2": str(second[1]), "d2W_dI2I2": str(second[2])},
        "reference_state": {"I1": 3, "I2": 3, "energy": 0},
        "initial_shear_modulus": gref, "bulk_kappa": bulk, "poisson_ratio": nu,
        "rmse": float(config.get("diagnostics", {}).get("rmse", config.get("rmse", 0))),
        "model_sha256": model_hash,
        "restart_model_id_words": [int(model_hash[:8], 16), int(model_hash[8:16], 16)],
        "supported_operators": ["+", "-", "*", "/", "fixed real powers", "exp", "log", "sqrt"],
        "sampled_validation": screening,
        "hessian_generated": bool(hessian),
        "openradioss_adapter": bool(openradioss),
        "domain_contract": "Caller must remain in the real, finite domain of the energy and required derivatives; sampled screening is not a proof.",
        "floating_point": "double precision / C double", "cse": {},
        "generator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "generation_options": {"languages": list(languages), "coefficient_digits": 17,
            "cse_optimizations": "basic", "cse_order": "canonical",
            "shared_negative_integer_power_reciprocals": True,
            "maximum_absolute_power_exponent": 1000}}
    routines = [("sr_energy", ["w"], [energy]), ("sr_gradient", ["w1", "w2"], [w1, w2])]
    if hessian:
        routines.append(("sr_hessian", ["w11", "w12", "w22"], second))
    fortran = []
    c_code, c_prototypes = ["#include <math.h>\n"], []
    gradient = ""
    for name, names, expressions in routines:
        fcode, stats = _fortran_routine(name, names, expressions)
        fortran.append(fcode)
        metadata["cse"][name] = stats
        code, prototype = _c_routine(name, names, expressions)
        c_code.append(code)
        c_prototypes.append(prototype)
        if name == "sr_gradient":
            gradient = fcode
    # Validation and source printing above must succeed before an old output is
    # replaced. Unrelated files in a reused output directory remain untouched.
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    _clear_managed_artifacts(output)
    emitted = set()
    if "fortran" in languages:
        (output / "sr_generated.f90").write_text("\n".join(fortran), encoding="ascii", newline="\n")
        emitted.add("sr_generated.f90")
    if "c" in languages:
        (output / "sr_generated.c").write_text("\n".join(c_code), encoding="ascii", newline="\n")
        header = "#ifndef SR_GENERATED_H\n#define SR_GENERATED_H\n#ifdef __cplusplus\nextern \"C\" {\n#endif\n"
        header += "\n".join(c_prototypes) + "\n#ifdef __cplusplus\n}\n#endif\n#endif\n"
        (output / "sr_generated.h").write_text(header, encoding="ascii", newline="\n")
        emitted.update({"sr_generated.c", "sr_generated.h"})
    if openradioss:
        _openradioss(output, metadata, gradient)
        emitted.update({"luser01.f90", "lecmuser01.f90", "material.flat", "material_card.rad", "build.sh"})
    metadata["generated_file_sha256"] = {
        name: hashlib.sha256((output / name).read_bytes()).hexdigest()
        for name in sorted(emitted)}
    (output / "model.json").write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--language", choices=["both", "fortran", "c"], default="both")
    parser.add_argument("--no-hessian", action="store_true")
    parser.add_argument("--openradioss", action="store_true")
    parser.add_argument("--build", action="store_true")
    parser.add_argument("--openradioss-root", type=Path)
    args = parser.parse_args()
    if args.build and not args.openradioss:
        parser.error("--build requires --openradioss")
    config = json.loads(args.config.read_text(encoding="utf-8"))
    languages = ("fortran", "c") if args.language == "both" else (args.language,)
    result = generate_model(config, args.output, languages=languages,
                            hessian=not args.no_hessian, openradioss=args.openradioss)
    print(json.dumps({"output": str(args.output), "model_sha256": result["model_sha256"],
                      "initial_shear_modulus": result["initial_shear_modulus"]}, indent=2))
    if args.build:
        env = dict(os.environ)
        if args.openradioss_root:
            env["OPENRADIOSS_ROOT"] = str(args.openradioss_root.resolve())
        subprocess.run(["bash", "build.sh"], cwd=args.output.resolve(), env=env, check=True)


if __name__ == "__main__":
    main()
