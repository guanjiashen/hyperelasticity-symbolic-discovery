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
from data_to_energy_pruning import SILICONE_RUN, SILICONE_SCORE, selected_silicone_model

from paths import FIGURE2 as DATA, HERE, OUTPUT, ROOT

OUT = OUTPUT / "fig_data_to_energy"
AB_SAMPLES = DATA / "predictions.csv"
SOURCES = [
    DATA / "fig2_benchmarks.json", DATA / "fig3_experiments.json",
    DATA / "mooney_rivlin_neural.json",
    DATA / "ffbp_weights.txt",
    DATA / "treloar_nn.csv",
    DATA / "nn_loadcase_samples.csv",
    DATA / "experiment_predictions.csv",
    DATA / "brain_nn.csv",
    DATA / "yohsuke_nn.csv",
    *[DATA / f"fig3_{key}_predictions.csv" for key in ("treloar", "yohsuke", "brain")],
    SILICONE_RUN / "selection.json", SILICONE_SCORE, AB_SAMPLES,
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


def sampling_example(cases):
    """Read the UT block of the archived Arruda--Boyce neural targets."""
    rows = read_rows(AB_SAMPLES)
    # Each loading path starts at unit stretch. UT is the first block.
    end = next(i for i, row in enumerate(rows) if i and float(row["stretch"]) == 1)
    ut = rows[:end]
    assert len(ut) == 16 and all(r["lambda2"] == r["lambda3"] for r in ut)
    samples = np.array([[float(r[k]) for k in ("stretch", "nominal_stress_target")]
                        for r in ut])
    curve = next(c["nn"]["UT"] for c in cases if c["key"] == "arruda_boyce")
    assert np.all(np.diff(samples[:, 0]) > 0)
    np.testing.assert_allclose(samples[:, 1], np.interp(samples[:, 0], *curve.T),
                               rtol=1e-5, atol=1e-6)
    return curve, samples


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
            selected = selected_silicone_model()
            final = selected["retained"]["energy"]
            trace = dict(raw_expression=selected["raw"]["energy"],
                         raw_term_count=selected["raw"]["terms"])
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
                nn = pairs(read_rows(DATA / f"{key}_nn.csv"),
                           mode_key="mode_id", y_key="nominal_stress",
                           mapping={"1": "UT", "2": "PS", "3": "ET"})
                nn = {m: np.vstack(([1., 0.], d)) for m, d in nn.items()}
        cases.append(dict(key=key, title=title, source=source, unit=unit,
                          data=data, nn=nn, trace=trace, final=str(final)))
    for case in cases:
        case["peak"] = max(abs(d[:, 1]).max() for d in case["data"].values())
        case["raw"] = sp.expand(sp.sympify(case["trace"]["raw_expression"]))
        case["final_expr"] = sp.expand(sp.sympify(case["final"]))
        case["terms"] = [t for t in case["raw"].as_ordered_terms() if t.has(I1, I2)]
        case["final_terms"] = [t for t in case["final_expr"].as_ordered_terms() if t.has(I1, I2)]
        trace = case["trace"]
        expected_count = trace["raw_term_count"] if "raw_term_count" in trace else trace["pareto"][0]["term_count"]
        assert len(case["terms"]) == expected_count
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
    graphical_records = render(cases, OUT, sampling_example(cases))
    manifest = dict(
        description="Six-case data-to-energy workflow using archived neural predictions and selected symbolic models. Deletion tests use measured-stress refits.",
        sources={str(p.relative_to(ROOT)).replace("\\", "/"):
                 hashlib.sha256(p.read_bytes()).hexdigest() for p in dict.fromkeys([*SOURCES, *PRUNING_SOURCES])},
        drawing_sources={str(p.relative_to(ROOT)).replace("\\", "/"):
                         hashlib.sha256(p.read_bytes()).hexdigest()
                         for p in [HERE / name for name in
                                   ("fig_data_to_energy.py", "data_to_energy_layout.py",
                                    "data_to_energy_trees.py", "data_to_energy_pruning.py",
                                    "collect_data_to_energy_deletions.py", "figstyle.py",
                                    "arruda_boyce_network.py", "paths.py")]},
        graphical_records=graphical_records,
        cases=[dict(key=c["key"], peak_stress=c["peak"], unit=c["unit"],
                    selected_symbolic_term_count=len(c["basis"]),
                    final_term_count=len(c["kept"]),
                    final_expression=c["final"],
                    data_points={m: len(a) for m, a in c["data"].items()},
                    neural_points={m: len(a) for m, a in c["nn"].items()}) for c in cases],
        notes=["Pmax is each case's maximum absolute input stress.",
               "The sampling illustration uses all 16 archived Arruda--Boyce UT states on the neural nominal stress curve. Each state supplies both an energy and a stress target.",
               "All pruning bars are deletion-and-refit RMSE: accepted deletion steps for removed terms, and further deletions from final support for retained terms.",
               "Experimental deletion diagnostics use the archived measured stresses. The red lines use the raw initial symbolic RMSE for all cases.",
               "Brain abscissae are lambda1-1 for tension/compression and gamma for shear.",
               "Rubber and gel use the archived neural targets from SR_output_division with a zero anchor.",
               "Silicone uses the best tree from the prespecified original-budget PySR run (seed 42). Both single-term deletion trials exceed its fixed budget, so its two original terms and coefficients are retained."])
    (OUTPUT / "data_to_energy_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    print("Saved", OUT)


if __name__ == "__main__":
    draw()
