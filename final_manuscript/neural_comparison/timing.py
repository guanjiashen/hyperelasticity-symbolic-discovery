"""Repeat the published timing protocol against the same quadratic-volume reference."""
from common import MATERIAL, PUBLIC, QUAD, WORK, module, verify_kernel

if __name__ == "__main__":
    verify_kernel()
    bench = module("frozen_benchmark", PUBLIC / "examples/neural_symbolic_comparison/run_benchmark.py")
    stage = WORK / "timing_sources"
    stage.mkdir(parents=True, exist_ok=True)
    for name in ("invariant_models.f90", "generate_material.py"):
        if not (stage / name).exists():
            (stage / name).symlink_to(MATERIAL / name)
    kernel = stage / "material_kernel.f90"
    if not kernel.exists():
        kernel.symlink_to(QUAD / kernel.name)
    original = bench.relative_path
    def relative_path(file):
        if file.resolve().is_relative_to(WORK) or file.resolve().is_relative_to(QUAD):
            return str(file)
        return original(file)
    bench.relative_path = relative_path
    bench.OLD = stage
    bench.main()
