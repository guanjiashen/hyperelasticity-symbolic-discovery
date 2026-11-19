"""Compile generated C/Fortran and compare with independent high precision.

Run from the repository root on Linux/WSL:
    python -m unittest discover -s tests -p 'test_sympy_codegen.py' -v
Compilers are optional for parser tests; compiled tests require gcc/gfortran.
The reference differentiates independently written mpmath energy functions,
not the generator's symbolic expressions or generated derivatives.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import ctypes
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tempfile
import unittest

import mpmath as mp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "openradioss"))
from sympy_codegen import generate_model

mp.mp.dps = 80


def m(value):
    return mp.mpf(str(value))


CASES = {
    "polynomial": (
        "0.1*(I1-3)+0.02*(I2-3)+0.004*(I1-3)**2+0.003*(I1-3)*(I2-3)",
        {},
        lambda x, y: m(".1")*(x-3)+m(".02")*(y-3)+m(".004")*(x-3)**2+m(".003")*(x-3)*(y-3),
    ),
    "laurent": (
        "a*(I1**2-9)-b*(I1/I2**3-1/9)",
        {"a": 0.01679225654297866, "b": 1.1407400035997406},
        lambda x, y: m(".01679225654297866")*(x*x-9)-m("1.1407400035997406")*(x/y**3-m(1)/9),
    ),
    "noninteger_power": (
        "0.06*sqrt(I1)+0.02*I2**(3/2)+0.025*I1**1.25",
        {},
        lambda x, y: m(".06")*mp.sqrt(x)+m(".02")*y**(m(3)/2)+m(".025")*x**m("1.25"),
    ),
    "exponential_logarithmic": (
        "0.05*(exp(0.1*(I1-3))-1)+0.07*log(I2/3)",
        {},
        lambda x, y: m(".05")*(mp.exp(m(".1")*(x-3))-1)+m(".07")*mp.log(y/3),
    ),
    "rational_sum_denominator": (
        "0.4*(I1-3)/(I1+I2)+0.1*(I2-3)/(1+I2)",
        {},
        lambda x, y: m(".4")*(x-3)/(x+y)+m(".1")*(y-3)/(1+y),
    ),
}


def configuration(energy, parameters=None):
    return {
        "energy": energy,
        "parameters": parameters or {},
        "bulk_kappa": 33.209451430092209,
        "validation_domain": {"I1": [3, 10], "I2": [3, 20]},
    }


class CompiledEvaluator:
    def __init__(self, folder, language):
        folder = Path(folder)
        output = folder / ("compiled_" + language + ".so")
        if language == "c":
            command = ["gcc", "-std=c99", "-O3", "-shared", "-fPIC",
                       str(folder / "sr_generated.c"), "-lm", "-o", str(output)]
        else:
            command = ["gfortran", "-O3", "-shared", "-fPIC",
                       str(folder / "sr_generated.f90"), "-o", str(output)]
        subprocess.run(command, check=True, capture_output=True, text=True)
        self.lib = ctypes.CDLL(str(output))
        self.fortran = language == "fortran"

    def call(self, routine, x, y, count):
        pointer = ctypes.POINTER(ctypes.c_double)
        fn = getattr(self.lib, routine + ("_" if self.fortran else ""))
        fn.restype = None
        fn.argtypes = ([pointer, pointer] if self.fortran else [ctypes.c_double, ctypes.c_double]) + [pointer]*count
        outs = [ctypes.c_double() for _ in range(count)]
        first = [ctypes.byref(ctypes.c_double(x)), ctypes.byref(ctypes.c_double(y))] if self.fortran else [x, y]
        fn(*first, *(ctypes.byref(v) for v in outs))
        return tuple(v.value for v in outs)

    def evaluate(self, x, y):
        return (self.call("sr_energy", x, y, 1)
                + self.call("sr_gradient", x, y, 2)
                + self.call("sr_hessian", x, y, 3))


def reference(function, x, y):
    at = (m(x), m(y))
    return tuple(float(value) for value in (
        function(*at)-function(m(3),m(3)),
        mp.diff(function, at, (1,0)), mp.diff(function, at, (0,1)),
        mp.diff(function, at, (2,0)), mp.diff(function, at, (1,1)),
        mp.diff(function, at, (0,2)),
    ))


def points():
    # Deterministic box states plus physically compatible UT/PS/ET invariants.
    rng = random.Random(20261118)
    result = [(3.0,3.0),(3.000001,3.000002),(10.0,20.0)]
    result += [(3+7*rng.random(),3+17*rng.random()) for _ in range(125)]
    for stretch in [1.0,1.05,1.2,1.5]:
        for l2 in [stretch**-0.5,1.0,stretch]:
            squares = [stretch**2,l2**2,(stretch*l2)**-2]
            result.append((sum(squares),squares[0]*squares[1]+squares[1]*squares[2]+squares[2]*squares[0]))
    return result


class ParserAndGenerationTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which('bash'), 'bash required')
    def test_build_rejects_sdk_compiler_error_even_with_zero_exit_status(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            output=root/'generated'
            generate_model(configuration('0.1*(I1-3)+0.02*(I2-3)'),output,openradioss=True)
            sdk=root/'solver/tools/userlib/userlib_sdk/userlib_sdk/linux64_gfortran'
            sdk.mkdir(parents=True)
            script=sdk/'build_userlib.bash'
            script.write_text('#!/usr/bin/env bash\necho "Error: invalid Fortran source"\nprintf stub > libraduser_sympy.so\nexit 0\n')
            script.chmod(0o755)
            result=subprocess.run(['bash','build.sh'],cwd=output,
                                  env=dict(os.environ,OPENRADIOSS_ROOT=str(root/'solver')),
                                  capture_output=True,text=True)
            self.assertNotEqual(result.returncode,0)
            self.assertFalse((output/'libraduser_sympy.so').exists())

    def test_rejects_unsupported_or_unsafe_input(self):
        invalid = ["__import__('os').system('echo unsafe')", "I1.__class__",
                   "I1[0]", "[I1][0]", "sin(I1)", "I3+I1", "I1**I2",
                   "lambda: I1", "log(I1,base=2)"]
        with tempfile.TemporaryDirectory() as tmp:
            for energy in invalid:
                with self.subTest(expression=energy):
                    with self.assertRaises((ValueError, TypeError, SyntaxError)):
                        generate_model(configuration(energy),Path(tmp)/"rejected")

    def test_rejects_undefined_reference_and_nonpositive_shear(self):
        invalid = ["log(I1-4)+I2", "1/(I1-I2)", "-I1-I2", "1.0"]
        with tempfile.TemporaryDirectory() as tmp:
            for energy in invalid:
                with self.subTest(expression=energy):
                    with self.assertRaises((ValueError, TypeError)):
                        generate_model(configuration(energy),Path(tmp)/"rejected")

    def test_existing_material_package_format(self):
        package = {"material_model":"openradioss_invariant_hyperelastic",
                   "constitutive":{"isochoric_energy":"0.1*(I1-3)+0.03*(I2-3)","bulk_kappa":30},
                   "valid_domain":{"I1_range":[3,10],"I2_range":[3,20]}}
        with tempfile.TemporaryDirectory() as tmp:
            generate_model(package,Path(tmp))
            for name in ["sr_generated.f90","sr_generated.c","model.json"]:
                self.assertTrue((Path(tmp)/name).is_file())

    def test_reproducible_sources(self):
        config = configuration(*CASES["laurent"][:2])
        with tempfile.TemporaryDirectory() as tmp:
            a,b = Path(tmp)/"a",Path(tmp)/"b"
            generate_model(config,a)
            generate_model(config,b)
            for name in ["sr_generated.f90","sr_generated.c","sr_generated.h","model.json"]:
                self.assertEqual((a/name).read_bytes(),(b/name).read_bytes(),name)

    def test_reusing_output_removes_only_stale_managed_artifacts(self):
        config_a = configuration("0.1*(I1-3)+0.02*(I2-3)")
        config_b = configuration("0.2*(I1-3)+0.03*(I2-3)")
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            generate_model(config_a, folder, openradioss=True)
            # An old compiled library is also owned by the generated backend.
            (folder/"libraduser_sympy.so").write_text("old model binary")
            (folder/"keep_me.txt").write_text("unrelated user content")
            result = generate_model(config_b, folder, languages=("c",),
                                    hessian=False, openradioss=False)
            self.assertEqual({p.name for p in folder.iterdir()},
                             {"sr_generated.c", "sr_generated.h", "model.json", "keep_me.txt"})
            self.assertEqual((folder/"keep_me.txt").read_text(), "unrelated user content")
            self.assertNotIn("sr_hessian", (folder/"sr_generated.c").read_text())
            self.assertNotIn("sr_hessian", (folder/"sr_generated.h").read_text())
            self.assertEqual(set(result["generated_file_sha256"]),
                             {"sr_generated.c", "sr_generated.h"})
            for name, digest in result["generated_file_sha256"].items():
                self.assertEqual(hashlib.sha256((folder/name).read_bytes()).hexdigest(), digest)
            self.assertEqual(json.loads((folder/"model.json").read_text()), result)
            # Switch back to Fortran with the other model and adapter enabled.
            result = generate_model(config_a, folder, languages=("fortran",),
                                    hessian=False, openradioss=True)
            expected = {"sr_generated.f90", "luser01.f90", "lecmuser01.f90",
                        "material.flat", "material_card.rad", "build.sh"}
            self.assertEqual(set(result["generated_file_sha256"]), expected)
            self.assertEqual({p.name for p in folder.iterdir()},
                             expected | {"model.json", "keep_me.txt"})
            self.assertNotIn("sr_hessian", (folder/"sr_generated.f90").read_text())
            # A rejected new expression must leave the previous result intact.
            before = {p.name: p.read_bytes() for p in folder.iterdir()}
            with self.assertRaises(ValueError):
                generate_model(configuration("1/(I1-I2)"), folder, languages=("c",))
            self.assertEqual(before, {p.name: p.read_bytes() for p in folder.iterdir()})


@unittest.skipUnless(shutil.which("gcc") and shutil.which("gfortran"),"gcc and gfortran required")
class CompiledNumericalTests(unittest.TestCase):
    def test_compiled_energy_gradient_hessian(self):
        all_points = points()
        for name,(energy,parameters,function) in CASES.items():
            with self.subTest(model=name), tempfile.TemporaryDirectory() as tmp:
                generate_model(configuration(energy,parameters),Path(tmp))
                references = [reference(function,x,y) for x,y in all_points]
                for language in ["c","fortran"]:
                    evaluator = CompiledEvaluator(tmp,language)
                    for (x,y),expected in zip(all_points,references):
                        actual = evaluator.evaluate(x,y)
                        for index,(a,b) in enumerate(zip(actual,expected)):
                            error=abs(a-b)/max(1.0,abs(b))
                            self.assertLess(error,3e-12,(name,language,x,y,index,a,b,error))
                    at_reference=evaluator.evaluate(3.0,3.0)
                    self.assertLess(abs(at_reference[0]),1e-14)
                    self.assertGreater(2*(at_reference[1]+at_reference[2]),0)
                    # Thread-locality is observable: identical inputs must stay identical.
                    serial=[evaluator.evaluate(x,y) for x,y in all_points]
                    with ThreadPoolExecutor(max_workers=4) as pool:
                        concurrent=list(pool.map(lambda xy:evaluator.evaluate(*xy),all_points))
                    self.assertEqual(serial,concurrent)


if __name__ == "__main__":
    unittest.main()
