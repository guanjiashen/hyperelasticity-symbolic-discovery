"""Check material dispatch, independent gradients and safe regeneration."""
import ctypes
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src/openradioss'))
from sympy_bundle import generate_bundle


def config(energy):
    return {'energy': energy, 'bulk_kappa': 30,
            'validation_domain': {'I1': [3, 10], 'I2': [3, 20]}}


MATERIALS = {'core': config('.1*(I1-3)+.02*(I2-3)'),
             'cover': config('.03*(I1**2-9)+.07*log(I2/3)')}


class BundleTests(unittest.TestCase):
    def test_rejected_bundle_preserves_previous_sources_and_binary(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'out'
            generate_bundle({'materials': MATERIALS}, out)
            (out / 'libraduser_sympy.so').write_bytes(b'previous compiled artifact')
            before = {str(p.relative_to(out)): p.read_bytes() for p in out.rglob('*') if p.is_file()}
            for invalid in ({}, {'materials': {'a': MATERIALS['core'], 'b': MATERIALS['core']}},
                            {'materials': {'core': MATERIALS['core'], 'bad': config('log(I1-4)')}}):
                with self.assertRaises(ValueError):
                    generate_bundle(invalid, out)
                self.assertEqual(before, {str(p.relative_to(out)): p.read_bytes() for p in out.rglob('*') if p.is_file()})
            (out / 'keep.txt').write_text('unrelated content')
            generate_bundle({'materials': {'new': MATERIALS['cover']}}, out)
            self.assertFalse((out / 'models/core').exists())
            self.assertFalse((out / 'libraduser_sympy.so').exists())
            self.assertTrue((out / 'models/new/model.json').is_file())
            self.assertEqual((out / 'keep.txt').read_text(), 'unrelated content')

    @unittest.skipUnless(shutil.which('gfortran'), 'gfortran required')
    def test_compiled_material_gradients_are_distinct_and_reentrant(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            manifest = generate_bundle({'materials': MATERIALS}, out)
            engine = (out / 'luser01.f90').read_text()
            self.assertNotIn('eval_invariant_poly', engine)
            self.assertNotIn('nterms', engine)
            self.assertIn('select case (model_index)', engine)
            self.assertEqual(len({m['model_sha256'] for m in manifest['materials'].values()}), 2)
            # Compile the exported gradient routines without the separately
            # installed solver SDK; native two-layer smoke tests cover dispatch.
            (out / 'gradients.f90').write_text(engine[engine.index('subroutine sr_gradient_1('):])
            subprocess.run(['gfortran', '-O3', '-shared', '-fPIC', str(out/'gradients.f90'),
                            '-o', str(out/'engine.so')], capture_output=True, check=True)
            lib = ctypes.CDLL(str(out/'engine.so'))
            functions = [lib.sr_gradient_1_, lib.sr_gradient_2_]
            ptr = ctypes.POINTER(ctypes.c_double)
            for fn in functions:
                fn.argtypes = [ptr]*4
                fn.restype = None
            def check(k):
                x, y = 3+7*k/255, 3+17*((73*k)%256)/255
                for fn, expected in zip(functions, ((.1, .02), (.06*x, .07/y))):
                    args = [ctypes.c_double(v) for v in (x, y, 0, 0)]
                    fn(*(ctypes.byref(v) for v in args))
                    for actual, target in zip(args[2:], expected):
                        self.assertAlmostEqual(actual.value, target, places=14)
            with ThreadPoolExecutor(max_workers=8) as pool:
                list(pool.map(check, range(256)))


if __name__ == '__main__':
    unittest.main()
