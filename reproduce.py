"""Verify archived results and regenerate the data panels of Figures 2–7 and the SI."""
import argparse
import csv
import hashlib
from importlib import metadata
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
DISCOVERY = ROOT / "examples/discovery"
GOLF = ROOT / "examples/golf_ball_cross_solver"
FINAL = ROOT / "final_manuscript"
BUILD = ROOT / "build"


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def integrity():
    records = load(ROOT / "MANIFEST.json")
    for entry in records:
        path = ROOT / entry["path"]
        if not path.is_file() or path.stat().st_size != entry["bytes"]:
            raise ValueError(f"Missing file or unexpected length: {path}")
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != entry["sha256"]:
                raise ValueError(f"SHA-256 mismatch: {path}")
    return len(records)


def check_golf(table):
    def rows(path):
        with path.open(newline="", encoding="utf-8-sig") as stream:
            return list(csv.reader(stream))

    actual, expected = rows(table), rows(GOLF / "results/comparison.csv")
    if actual[0] != expected[0] or len(actual) != len(expected) or len(actual) != 13:
        raise ValueError("Unexpected impact comparison table")
    for a, b in zip(actual[1:], expected[1:]):
        if a[:2] != b[:2] or len(a) != 5 or not all(
                math.isclose(float(x), float(y), rel_tol=1e-10, abs_tol=1e-12)
                for x, y in zip(a[2:], b[2:])):
            raise ValueError(f"Impact comparison differs: {a} vs {b}")


def verify(run, work):
    for script in ("check_training", "check_searches", "verify_nn_weights",
                   "collect_data_to_energy_deletions", "replay_full_basis",
                   "gel_pruning_tolerance", "replay_mr_noise"):
        run(DISCOVERY / (script + ".py"))
    table = work / "comparison.csv"
    run(GOLF / "compare.py", "--output", table)
    check_golf(table)
    fresh = ROOT / "data/reproduction/impact"
    run(GOLF / "run_impact.py", "check")
    check_golf(fresh / "comparison.csv")
    single = ROOT / "examples/lsdyna_mat127_single_element_20261218"
    result = json.loads(run(single / "analyze.py", "--output", work / "mat127.json", capture=True))
    original = load(single / "analysis.json")
    if original != load(fresh / "mat127.json"):
        raise ValueError("Rerun MAT_127 records differ")
    if len(result["records"]) != 6:
        raise ValueError("Expected six MAT_127 elements")
    for row, saved in zip(result["records"], original["records"], strict=True):
        if row["kind"] != saved["kind"]:
            raise ValueError("MAT_127 load case mismatch")
        for key, value in saved.items():
            if isinstance(value, (int, float)) and not math.isclose(row[key], value, rel_tol=1e-9, abs_tol=1e-12):
                raise ValueError(f"MAT_127 result differs for {key}")
    strain = FINAL / "nonproportional_strain"
    summary = load(strain / "summary.json")
    for case in ("moderate", "strong", "strong10"):
        fps = case == "strong10"
        directory = strain / "f_based" / case if fps else strain / case
        flags = ["--fps"] if fps else []
        observed = json.loads(run(strain / "analyze_trace.py", "--case", directory, *flags, capture=True))
        # The FPS control repeats the strong path, but does not use the EPS strain tensor.
        reference = dict(summary["strong" if fps else case])
        keys = ["samples", "max_abs_stress_difference_MPa", "max_abs_true_stress_MPa"]
        if fps:
            reference.update(summary["optional_F_based_switch_check"])
        else:
            keys.extend(["max_abs_trace_minus_left_log_strain", "max_abs_trace_minus_right_log_strain"])
        for key in keys:
            if not math.isclose(observed[key], reference[key.replace("trace", "EPS")],
                                rel_tol=1e-9, abs_tol=1e-12):
                raise ValueError(f"{case} trace differs for {key}")
        (work / (case + ".json")).write_text(json.dumps(observed, indent=2) + "\n", encoding="utf8")
    run(GOLF / "check_gradients.py", "--output", work / "golf_gradients.json")
    run(FINAL / "check_results.py", "--output", work / "plate_and_neural.json")
    material = ROOT / "src/calculix"
    run(material / "generate_material.py", "--energy", "pysr", "--output", work / "generated")
    for name in ("invariant_models.f90", "material_kernel.f90"):
        if (work / "generated" / name).read_text(encoding="utf8") != (material / name).read_text(encoding="utf8"):
            raise ValueError(f"Generated material differs: {name}")
    run("-m", "unittest", "discover", "-s", "tests", "-p", "test_sympy*.py", "-v")


def figures(run, work, publication_fonts):
    folder = work / "figures"
    folder.mkdir()
    for script in ("fig_data_to_energy", "fig_mr_robustness_only", "fig_gel_tolerance"):
        run(DISCOVERY / (script + ".py"))
    for file in (work / "discovery").iterdir():
        if file.suffix in {".pdf", ".png"}:
            file.rename(folder / file.name)
    run(GOLF / "plot_histories.py", folder)
    run(GOLF / "render_sequences.py", folder)
    # Preserve paths to the delivered outputs in the discovery provenance records.
    for path in (work / "discovery").glob("*-provenance.json"):
        record = load(path)
        record["output_sha256"] = {"figures/" + Path(key).name: digest
                                   for key, digest in record["output_sha256"].items()}
        path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf8")
    run(FINAL / "specimen/plot_plate.py", "--output", folder)
    run(FINAL / "neural_comparison/figures.py", "--output", folder)
    expected = {"fig_data_to_energy", "fig3-mr-robustness", "fig4-gel-pruning",
                "fig4_native_impact_histories", "native_impact_histories_si",
                "fig2_ab_impact_native_ab", "sequence_native_ab",
                "fig3_calculix_field", "fig3_calculix_validation_compact", "si_calculix_two_term_mesh",
                "fig3_newton_residuals", "fig3_newton_scaling", "fig4-neural-symbolic-comparison",
                "si-nn8-localization"}
    if publication_fonts:
        run(GOLF / "si_labels.py", folder)
        expected.update({"native-ab-si-histories", "native-ab-si-sequence"})
    for name in sorted(expected):
        path = folder / (name + ".pdf")
        with path.open("rb") as stream:
            if stream.read(5) != b"%PDF-" or path.stat().st_size < 1024:
                raise ValueError(f"Invalid PDF: {name}")
    return sorted(expected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--verify", action="store_true", help="Check numerical results, weights and material code")
    actions.add_argument("--figures", action="store_true", help="Redraw 14 PDF panels from the archive")
    actions.add_argument("--all", action="store_true", help="Run both archive workflows without launching FE solvers")
    parser.add_argument("--publication-fonts", action="store_true",
                        help="Also typeset the two golf SI panels in Computer Modern (extra dependencies)")
    parser.add_argument("--output", type=Path, default=BUILD / "reproduction", help="Destination for generated files")
    args = parser.parse_args()
    if args.verify and args.publication_fonts:
        parser.error("--publication-fonts requires --all or --figures")
    if not __debug__ or os.environ.get("PYTHONOPTIMIZE"):
        parser.error("Run without Python optimization so all scientific assertions execute")
    output = args.output.resolve()
    if output in (ROOT, BUILD) or any((ROOT / row["path"]).is_relative_to(output) for row in load(ROOT / "MANIFEST.json")):
        parser.error("Use a separate output directory outside the tracked inputs")
    report = {"python": sys.version.split()[0], "versions": {}, "completed": []}
    for package in ("numpy", "sympy", "mpmath", "matplotlib", "torch", "scipy", "scikit-learn"):
        try:
            report["versions"][package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            pass
    report["verified_files"] = integrity()
    print(f"Verified {report['verified_files']} files.", flush=True)
    BUILD.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=BUILD) as scratch:
        work = Path(scratch)
        (work / "discovery").mkdir()
        env = dict(os.environ, MPLBACKEND="Agg", PYTHONUTF8="1",
                   DISCOVERY_OUTPUT=str(work / "discovery"))

        def run(script, *args, capture=False):
            label = str(script.relative_to(ROOT)) if isinstance(script, Path) else " ".join((script, *args))
            print(f"Running {label}", flush=True)
            result = subprocess.run([sys.executable, script, *args], cwd=ROOT, env=env, check=True,
                                    stdout=subprocess.PIPE if capture else None, encoding="utf-8")
            report["completed"].append(label)
            return result.stdout

        if args.verify or args.all:
            verify(run, work)
        if args.figures or args.all:
            report["pdf_panels"] = figures(run, work, args.publication_fonts)
        integrity()
        (work / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
        shutil.copytree(work, output, dirs_exist_ok=True)
    print(f"PASS. Results in {output}")


if __name__ == "__main__":
    main()
