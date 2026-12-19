"""Time the plate's generated material and the original neural comparators."""
import argparse
import importlib.util
from pathlib import Path
import shutil
import sys

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parents[2] / "release/github-checkout"
ARCHIVE = ("architecture_costs.csv", "evaluation_curve.csv", "raw_trials.csv",
           "results.json", "validation.json", "models_manifest.json")


def benchmark(work, protocol):
    source = PUBLIC / "examples/neural_symbolic_comparison/run_benchmark.py"
    spec = importlib.util.spec_from_file_location("plate_benchmark", source)
    bench = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bench)
    stage = work / "timing_sources"
    stage.mkdir(exist_ok=True)
    for path in (work / "generated/invariant_models.f90", work / "plate/material_kernel.f90",
                 PUBLIC / "src/calculix/generate_material.py"):
        target = stage / path.name
        if not target.exists():
            target.symlink_to(path.resolve(strict=True))
    bench.OLD = stage
    original_path = bench.relative_path

    def relative_path(path):
        path = path.resolve()
        if path.is_relative_to(work):
            return str(path.relative_to(work))
        return original_path(path)

    bench.relative_path = relative_path
    out = work / ("timing_" + protocol)
    sys.argv = [str(source), "--protocol", protocol, "--output", str(out)]
    bench.main()
    archive = HERE / "timing" / protocol
    archive.mkdir(parents=True, exist_ok=True)
    for name in ARCHIVE:
        shutil.copyfile(out / name, archive / name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    args = parser.parse_args()
    for protocol in ("evaluation", "architecture"):
        benchmark(args.work.resolve(), protocol)
