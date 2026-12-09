"""Six-case, data-to-explicit-energy overview for the main text.

Uses frozen data, neural predictions, and symbolic search records only.
No learning, symbolic search, or finite-element simulation is performed.
Run: python examples/discovery/fig_data_to_energy.py
"""
import csv
import hashlib
import json

import numpy as np
import sympy as sp
import matplotlib
matplotlib.use("Agg")

import figstyle as fs
from arruda_boyce_network import network

from paths import FIGURE2 as DATA, HERE, OUTPUT, ROOT

OUT = OUTPUT / "fig_data_to_energy"
SOURCES = [
    DATA / "fig2_benchmarks.json", DATA / "fig3_experiments.json",
    DATA / "mooney_rivlin_neural.json", DATA / "ffbp_weights.txt",
    DATA / "activation_study_predictions.csv", DATA / "nn_loadcase_samples.csv",
    DATA / "experiment_predictions.csv", DATA / "two_term_laurent.flat",
    DATA / "brain_nn.csv",
    *[DATA / f"fig3_{key}_predictions.csv" for key in ("treloar", "yohsuke", "brain")],
    DATA / "silicone_laurent_search.json", DATA / "predictions.csv",
]
I1, I2 = sp.symbols("I1 I2")


def read_rows(path):
    with path.open(newline="", encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


def pairs(rows, mode_key="mode", x_key="stretch", y_key="stress_target", mapping=None):
    result = {}
    for row in rows:
        mode = row[mode_key]
        if mapping is not None:
            mode = mapping[mode]
        if mode == "SN":
            mode = "SS"
        result.setdefault(mode, []).append((float(row[x_key]), float(row[y_key])))
    return {k: np.asarray(sorted(v), dtype=float) for k, v in result.items()}


def prepare():
    bench = json.loads((DATA / "fig2_benchmarks.json").read_text())
    traces = json.loads((DATA / "fig3_experiments.json").read_text())
    mr = json.loads(SOURCES[2].read_text())
    assert mr["status"] == "PASS"
    cases = []
    for key, title in (("mooney_rivlin", "Mooney-Rivlin"), ("arruda_boyce", "Arruda-Boyce")):
        record = bench[key]
        data = {m: np.column_stack((r["stretch"], r["stress"])) for m, r in record["data"].items()}
        if key == "mooney_rivlin":
            nn = {m: np.column_stack((v["stretch"], v["nn"])) for m, v in mr["curves"].items()}
        else:
            law = network()
            nn = {m: np.column_stack((x := np.linspace(1, d[:, 0].max(), 241), law(m, x)))
                  for m, d in data.items()}
        cases.append(dict(key=key, title=title, source="Synthetic data", unit="MPa",
                          data=data, nn=nn, trace=record, final=record["final_expression"]))
    activation = read_rows(DATA / "activation_study_predictions.csv")
    for key, title, unit, source in (
        ("treloar", "Vulcanized\nrubber", "MPa", "Treloar"),
        ("meunier", "Unfilled silicone\nrubber", "MPa", "Meunier et al."),
        ("yohsuke", "Polymer gel", "kPa", "Bitoh et al."),
        ("brain", "Brain cortex", "kPa", "Budday et al."),
    ):
        if key == "meunier":
            folder = DATA
            data = pairs(read_rows(folder / "experiment_predictions.csv"))
            nn = pairs(read_rows(folder / "nn_loadcase_samples.csv"), mode_key="mode_id",
                       y_key="nominal_stress", mapping={"1": "UT", "2": "PS", "3": "ET"})
            nn = {m: np.vstack(([1., 0.], d)) for m, d in nn.items()}
            flat = SOURCES[7].read_text().splitlines()
            coeff = [list(map(float, line.split())) for line in flat[3:6]]
            final = sum(c * I1**int(p) * I2**int(q) for c, p, q in coeff)
            rerun = json.loads((DATA / "silicone_laurent_search.json").read_text(
                encoding="utf-8"))["selected_model"]
            fitted = dict(zip(map(tuple, rerun["terms"]),
                              rerun["after_measured_coefficient_refit"]["coefficients_mpa"]))
            exported = {(int(p), int(q)): c for c, p, q in coeff if p or q}
            assert fitted.keys() == exported.keys()
            assert all(abs(fitted[t]-exported[t]) < 1e-12 for t in fitted)
            trace = dict(raw_expression=str(final), final_expression=str(final),
                         pareto=[dict(term_count=2, accepted=True)])
        else:
            data = pairs(read_rows(DATA / f"fig3_{key}_predictions.csv"))
            trace = traces[key]
            final = trace["final_expression"]
            if key == "brain":
                nn = pairs(read_rows(DATA / "brain_nn.csv"),
                           mode_key="mode_id", y_key="nominal_stress",
                           mapping={"1": "UT", "4": "UC", "5": "SS"})
                # Isotropic invariant energies give an odd shear response.
                nn["SS"] = np.vstack((-nn["SS"][::-1], nn["SS"]))
            else:
                dataset = {"treloar": "Treloar_1944", "yohsuke": "Yohsuke_2011"}[key]
                rows = [r for r in activation if r["dataset"] == dataset and
                        r["activation"] == "softplus" and r["series"] == "prediction"]
                nn = pairs(rows, y_key="stress_mpa")
        cases.append(dict(key=key, title=title, source=source, unit=unit,
                          data=data, nn=nn, trace=trace, final=str(final)))
    for case in cases:
        case["peak"] = max(abs(d[:, 1]).max() for d in case["data"].values())
        case["raw"] = sp.expand(sp.sympify(case["trace"]["raw_expression"]))
        case["final_expr"] = sp.expand(sp.sympify(case["final"]))
        case["terms"] = [t for t in case["raw"].as_ordered_terms() if t.has(I1, I2)]
        case["final_terms"] = [t for t in case["final_expr"].as_ordered_terms() if t.has(I1, I2)]
        assert len(case["terms"]) == case["trace"]["pareto"][0]["term_count"]
        case["basis"] = {t.as_coeff_Mul()[1] for t in case["terms"]}
        case["kept"] = {t.as_coeff_Mul()[1] for t in case["final_terms"]}
        assert abs(float(case["final_expr"].subs({I1: 3, I2: 3}))) < 1e-7
        assert set(case["data"]) == set(case["nn"]), (case["key"], case["nn"].keys())
    return cases


def draw():
    from data_to_energy_layout import render
    from data_to_energy_pruning import SOURCE_PATHS as PRUNING_SOURCES
    OUTPUT.mkdir(exist_ok=True)
    cases = prepare()
    graphical_records = render(cases, OUT)
    manifest = dict(
        description="Frozen six-case data-to-energy workflow; no new training, search, fitting, or FE solution.",
        sources={str(p.relative_to(ROOT)).replace("\\", "/"):
                 hashlib.sha256(p.read_bytes()).hexdigest() for p in [*SOURCES, *PRUNING_SOURCES]},
        drawing_sources={str(p.relative_to(ROOT)).replace("\\", "/"):
                         hashlib.sha256(p.read_bytes()).hexdigest()
                         for p in [HERE / name for name in
                                   ("fig_data_to_energy.py", "data_to_energy_layout.py",
                                    "data_to_energy_trees.py", "data_to_energy_pruning.py",
                                    "collect_data_to_energy_deletions.py", "figstyle.py")]},
        graphical_records=graphical_records,
        cases=[dict(key=c["key"], peak_stress=c["peak"], unit=c["unit"],
                    selected_symbolic_term_count=len(c["basis"]),
                    initial_polynomial_term_count=5 if c["key"] == "meunier" else len(c["basis"]),
                    final_term_count=len(c["kept"]),
                    final_expression=c["final"],
                    data_points={m: len(a) for m, a in c["data"].items()},
                    neural_points={m: len(a) for m, a in c["nn"].items()}) for c in cases],
        notes=["Pmax is each case's maximum absolute input stress.",
               "All pruning bars are deletion-and-refit RMSE: accepted deletion steps for removed terms, and further deletions from final support for retained terms.",
               "Experimental deletion diagnostics are recomputed from archived measured-data rows by collect_data_to_energy_deletions.py; recorded pruning budgets and final laws are preserved.",
               "Brain abscissae are lambda1-1 for tension/compression and gamma for shear.",
               "Gel stress_mpa column in archived activation CSV is in kPa, matching original input units.",
               "Silicone: polynomial search precedes supplemental Laurent search against the same neural energy/stress targets; measured-stress coefficient refitting and fixed-budget selection retain two terms.",
               "The neural-target rerun reproduces the displayed/deployed two-term law after coefficient refitting; the silicone tree shows those refitted coefficients."])
    (OUTPUT / "data_to_energy_manifest.json").write_text(json.dumps(manifest, indent=2)+"\n", encoding="utf-8")
    print("Saved", OUT)


if __name__ == "__main__":
    draw()
