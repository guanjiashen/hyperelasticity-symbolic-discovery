"""Data checks and panel functions extracted from the original MR study."""
import gzip
import hashlib
import json

import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator
import numpy as np

import figstyle as fs

BASE = {"C10": .18, "C01": .02}
RATIOS = np.arange(.5, 2.001, .25)
NOISE = np.array([0., .005, .01, .02, .05])
PLOT_NOISE = np.array([0., .005, .01, .02])
COEFFICIENTS = ("C10", "C01")
FINAL_STATUSES = {"complete", "completed", "done", "success", "failed", "error", "timeout"}
EXPECTED_RUNS = 265
REPLICATES = 5


def panel_heading(fig, x, y, letter, title):
    """Match Figure 3's compact, left-aligned letter and stage heading."""
    fs.panel_letter(fig, x, y, letter, fontsize=10)
    fig.text(x + .029, y - .002, title, fontsize=8.5,
             fontweight="bold", color=fs.INK, va="top")


def finite(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if np.isfinite(number) else None


def boolean(value):
    return value.strip().lower() in {"true", "yes", "1", "success"} if isinstance(value, str) else bool(value)


def normalize(row, case_by_id):
    case = case_by_id.get(str(row.get("case_id")), {})
    truth = row.get("coefficients_true") or case.get("coefficients_MPa") or {}
    estimated = row.get("coefficients_estimated") or {}
    raw_errors = row.get("coefficient_absolute_relative_errors_percent") or {}
    errors = {key: finite(raw_errors.get(key)) for key in COEFFICIENTS}
    if not raw_errors and estimated:
        errors = {key: 100 * abs(float(estimated[key]) - float(truth[key])) / abs(float(truth[key]))
                  if key in estimated and key in truth else None for key in COEFFICIENTS}
    noise = finite(row.get("noise_sigma_fraction", row.get("noise_fraction", 0.)))
    replicate = row.get("replicate_id", row.get("replicate"))
    run_id = str(row.get("run_id", f"{row.get('case_id')}_r{replicate}_n{noise:g}"))
    return dict(run_id=run_id, case_id=str(row.get("case_id")), replicate_id=replicate,
                model=str(row.get("model", case.get("model", "mooney_rivlin"))),
                status=str(row.get("status", "complete")).lower(),
                truth={key: finite(truth.get(key)) for key in COEFFICIENTS},
                errors=errors, noise=noise, structure_success=boolean(row.get("structure_success", False)),
                stress_nrmse=finite(row.get("stress_nrmse")))


def is_baseline(row):
    return all(row["truth"][key] is not None and np.isclose(row["truth"][key], value, rtol=1.e-9, atol=1.e-12)
               for key, value in BASE.items())


def load_summary(path, allow_partial=False):
    raw = gzip.decompress(path.read_bytes())
    summary = json.loads(raw)
    cases = summary.get("cases", [])
    case_by_id = {str(case["case_id"]): case for case in cases}
    original = summary.get("runs", [])
    if not original:
        raise ValueError("No measured runs are present; no figure was written.")
    rows = [normalize(row, case_by_id) for row in original]
    ids = [row["run_id"] for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate run IDs are not valid observations.")
    expected = int(summary.get("expected_runs", EXPECTED_RUNS))
    complete = (str(summary.get("status", "")).lower() == "complete"
                and expected == EXPECTED_RUNS and len(rows) == expected
                and all(row["status"] in FINAL_STATUSES for row in rows))
    if complete and str((summary.get("integrity") or {}).get("status", "")).upper() != "PASS":
        raise ValueError("The publication figure requires the summary integrity audit to pass.")
    if not complete and not allow_partial:
        raise ValueError(f"Study is incomplete ({len(rows)}/{expected}); use an explicitly labelled partial preview.")
    rows = [row for row in rows if row["status"] in FINAL_STATUSES]
    if any("yeoh" in row["model"].lower() for row in rows):
        raise ValueError("The MR robustness figure does not accept Yeoh observations.")
    if any(any(value is None for value in row["truth"].values()) for row in rows):
        raise ValueError("Every measured run must identify both prescribed MR coefficients.")
    grid = [row for row in rows if np.isclose(row["noise"], 0., atol=1.e-12)]
    noise = [row for row in rows if is_baseline(row)
             and any(np.isclose(row["noise"], level, atol=1.e-12) for level in NOISE)]
    if complete:
        if len(grid) != 245 or len(noise) != 25:
            raise ValueError(f"Unexpected cohort sizes: grid={len(grid)}, baseline noise={len(noise)}.")
        for c10 in RATIOS:
            for c01 in RATIOS:
                if len(grid_cell(grid, c10, c01)) != REPLICATES:
                    raise ValueError(f"The grid cell ({c10}, {c01}) is not a five-run cohort.")
        for level in NOISE:
            if len(noise_level(noise, level)) != REPLICATES:
                raise ValueError(f"Noise level {level} is not a five-run cohort.")
    return summary, rows, grid, noise, complete, hashlib.sha256(raw).hexdigest()


def grid_cell(rows, c10, c01):
    return [row for row in rows if np.isclose(row["truth"]["C10"] / BASE["C10"], c10)
            and np.isclose(row["truth"]["C01"] / BASE["C01"], c01)]


def noise_level(rows, level):
    return [row for row in rows if np.isclose(row["noise"], level, atol=1.e-12)]


def load_noise_summary(path, original_summary_hash):
    summary = json.loads(gzip.decompress(path.read_bytes()))
    if summary.get("status") != "COMPLETE" or summary.get("integrity", {}).get("status") != "PASS":
        raise ValueError("The 6% noise reanalysis must be complete and audited.")
    if not np.isclose(summary.get("pruning_tolerance", 0), .06):
        raise ValueError("Noise analysis must use a 6% pruning tolerance.")
    if summary["original_summary_sha256"] != original_summary_hash:
        raise ValueError("Noise reanalysis does not match the frozen original study.")
    rows = [normalize(row, {}) for row in summary["runs"]]
    if len(rows) != 25 or len({row["run_id"] for row in rows}) != 25 or not all(is_baseline(row) for row in rows):
        raise ValueError("Noise reanalysis must contain all 25 original baseline runs.")
    if any(len(noise_level(rows, level)) != 5 for level in NOISE):
        raise ValueError("Each noise level must retain all five original runs.")
    return summary, rows


def error_label(value):
    return f"{value:.2e}"


def grid_panel(fig, rows):
    panel_heading(fig, .018, .38, "D", "Coefficient recovery")
    fig.text(.075, .345, "Mean largest coefficient error (%)", fontsize=7, color=fs.INK2, va="top")
    values = np.full((7, 7), np.nan)
    labels = [["–" for _ in RATIOS] for _ in RATIOS]
    records = []
    for j, c01 in enumerate(RATIOS):
        for i, c10 in enumerate(RATIOS):
            selected = grid_cell(rows, c10, c01)
            comparable = [row for row in selected if all(row["errors"][key] is not None for key in COEFFICIENTS)]
            maxima = [max(row["errors"].values()) for row in comparable]
            value = float(np.mean(maxima)) if len(selected) == REPLICATES and len(comparable) == REPLICATES else None
            if value is not None:
                values[j, i] = value
                labels[j][i] = error_label(value)
            elif selected and len(selected) == REPLICATES:
                labels[j][i] = f"N/A\n{len(comparable)}/5"
            records.append(dict(C10_ratio=float(c10), C01_ratio=float(c01), terminal_runs=len(selected),
                                comparable_runs=len(comparable), mean_maximum_error_percent=value,
                                structure_successes=sum(row["structure_success"] for row in selected)))
    observed = values[np.isfinite(values)]
    maximum = max(observed, default=0.)
    upper = 1. if maximum <= 1. else float(np.ceil(maximum / 5.) * 5.)
    displayed = values
    norm = Normalize(vmin=0, vmax=upper)
    cmap = plt.get_cmap("Blues")
    ax = fig.add_axes([.075, .065, .405, .255])
    im = ax.imshow(np.ma.masked_invalid(displayed), origin="lower", aspect="auto", cmap=cmap, norm=norm, interpolation="nearest")
    for j in range(7):
        for i in range(7):
            value = values[j, i]
            if labels[j][i].startswith("N/A"):
                ax.add_patch(Rectangle((i-.5, j-.5), 1, 1, facecolor="#e2e2e2", edgecolor="white", hatch="///", lw=.3))
            ax.text(i, j, labels[j][i], ha="center", va="center", fontsize=7,
                    color="white" if np.isfinite(value) and value > .6 * upper else fs.INK2)
    ticks = [f"{level:g}" for level in RATIOS]
    ax.set(xticks=range(7), xticklabels=ticks, yticks=range(7), yticklabels=ticks,
           xlabel=r"$C_{10}/C_{10}^{0}$", ylabel=r"$C_{01}/C_{01}^{0}$")
    ax.tick_params(length=0, pad=2)
    ax.set_xticks(np.arange(-.5, 7, 1), minor=True)
    ax.set_yticks(np.arange(-.5, 7, 1), minor=True)
    ax.tick_params(which="minor", bottom=False, left=False)
    ax.grid(which="minor", color="#e1e5e8", lw=.35)
    ax.xaxis.labelpad = 2; ax.yaxis.labelpad = 2
    for spine in ax.spines.values():
        spine.set_visible(False)
    return dict(cells=records, color_min_percent=0., color_max_percent=float(upper),
                display_format="scientific notation, three significant figures", colorbar=False,
                mean_definition="mean over all five runs of max(C10 absolute relative error, C01 absolute relative error)",
                not_applicable_cells=sum(row["terminal_runs"] == 5 and row["comparable_runs"] < 5 for row in records))


def summary_stats(values):
    observed = [value for value in values if value is not None]
    return dict(n=len(observed), mean=float(np.mean(observed)) if observed else None,
                minimum=float(min(observed)) if observed else None, maximum=float(max(observed)) if observed else None)


def draw_range(axis, x, stats, color, marker, label=None, ls="-", size=3.2):
    valid = [(xx, row) for xx, row in zip(x, stats) if row["n"]]
    if not valid:
        return []
    xx = np.array([v[0] for v in valid]); means = np.array([v[1]["mean"] for v in valid])
    lower = np.array([v[1]["minimum"] for v in valid]); upper = np.array([v[1]["maximum"] for v in valid])
    axis.errorbar(xx, means, yerr=[np.maximum(0, means-lower), np.maximum(0, upper-means)],
                   color=color, marker=marker, ms=size, mfc="white", mec=color, mew=.8,
                   lw=.95, ls=ls, elinewidth=.7, capsize=2, capthick=.7, label=label)
    return upper.tolist()


def readable_error_axis(axis, values, symlog_threshold):
    top = max(values, default=0.)
    if top > symlog_threshold:
        axis.set_yscale("symlog", linthresh=.1, linscale=.6)
        ticks = [value for value in [0, .1, 1, 10, 100, 1000, 10000] if value <= max(1., top*1.2)]
        axis.set_yticks(ticks, [f"{value:g}" for value in ticks])
    else:
        axis.yaxis.set_major_locator(MaxNLocator(nbins=3))
    axis.set_ylim(0, max(1., top*1.2))


def noise_panel(fig, original_rows, revised_rows):
    for level in PLOT_NOISE:
        original_ids = {row["run_id"] for row in noise_level(original_rows, level)}
        revised_ids = {row["run_id"] for row in noise_level(revised_rows, level)}
        if original_ids != revised_ids:
            raise ValueError("Pruning-tolerance comparisons must use the same paired candidate runs.")
    panel_heading(fig, .535, .38, "E", "Noise analysis")
    axes = [fig.add_axes([.595, .065, .16, .24]), fig.add_axes([.805, .065, .16, .24])]
    x = 100 * PLOT_NOISE
    upper, comparisons = [], {}
    for axis, rows, tau, key, title_x in zip(axes, [original_rows, revised_rows], [.02, .06],
                                            ["tau02", "tau06"], [.675, .885]):
        fig.text(title_x, .346, f"Pruning tolerance: {100*tau:g}%", ha="center", va="top", fontsize=7)
        levels = [noise_level(rows, level) for level in PLOT_NOISE]
        if any(len(selected) != 5 for selected in levels):
            raise ValueError("The plotted noise comparison must retain five runs per level and tolerance.")
        stats = {coefficient: [summary_stats([row["errors"][coefficient] for row in selected]) for selected in levels]
                 for coefficient in COEFFICIENTS}
        for coefficient, color, marker, ls, size in [("C10", fs.PATHS["UT"][0], "o", "-", 3.4),
                                                   ("C01", fs.PATHS["PS"][0], "s", "--", 2.6)]:
            upper.extend(draw_range(axis, x, stats[coefficient], color, marker,
                                    label="$C_{"+coefficient[1:]+"}$", ls=ls, size=size))
        axis.set(xticks=x, xticklabels=["0", "0.5", "1", "2"], xlim=(-.13, 2.15))
        for xx, selected in zip(x, levels):
            axis.text(xx, 1.04, f"{sum(row['structure_success'] for row in selected)}/5",
                      transform=axis.get_xaxis_transform(), fontsize=7, ha="center", va="bottom", color=fs.INK2)
        fs.style_axes(axis)
        axis.tick_params(pad=2)
        comparisons[key] = dict(pruning_tolerance=tau, noise_sigma_fractions=PLOT_NOISE.tolist(),
                               plotted_runs=sum(len(selected) for selected in levels),
                               structure_counts=[dict(successes=sum(row["structure_success"] for row in selected),
                                                      terminal_runs=len(selected)) for selected in levels],
                               coefficient_absolute_relative_error_percent=stats)
    for axis in axes:
        readable_error_axis(axis, upper, symlog_threshold=5.)
    axes[0].set_ylabel("Coefficient error (%)", labelpad=3)
    axes[1].tick_params(labelleft=False)
    axes[0].legend(frameon=False, fontsize=7, loc="upper left", ncol=1, handlelength=1.2,
                   columnspacing=.5, handletextpad=.35, labelspacing=.15)
    fig.text(.78, .025, "Noise standard deviation (% of path peak)", fontsize=7, ha="center", va="top")
    return dict(noise_sigma_fractions=PLOT_NOISE.tolist(), noise_sigma_definition="per-path clean peak stress",
                uncertainty="minimum to maximum across five paired measured runs; marker is mean",
                comparisons=comparisons, coefficient_y_scale=axes[0].get_yscale(),
                shared_y_limits=list(axes[0].get_ylim()))


def validate_aggregates(summary, noise_summary, panels):
    """Cross-check independent plot aggregation against the measured summary."""
    cohorts = summary.get("cohorts") or {}
    grid = cohorts.get("clean_grid", {}).get("cells", [])
    levels = noise_summary.get("cohorts", {}).get("baseline_noise", {}).get("levels", [])
    if not grid or not levels:
        return "NOT_AVAILABLE"

    def same(a, b, label):
        if a is None or b is None:
            if a is not None or b is not None:
                raise ValueError(f"Summary/plot N/A mismatch for {label}.")
        elif not np.isclose(a, b, rtol=1.e-11, atol=1.e-12):
            raise ValueError(f"Summary/plot value mismatch for {label}: {a} versus {b}.")

    for cell in grid:
        a, b = cell["multipliers"]
        plotted = next(row for row in panels["D"]["cells"] if np.isclose(row["C10_ratio"], a)
                       and np.isclose(row["C01_ratio"], b))
        recorded = cell["maximum_coefficient_absolute_relative_error_percent"]
        same(plotted["mean_maximum_error_percent"], recorded["mean_all_runs"], f"grid {a},{b} mean-max")
        same(plotted["comparable_runs"], recorded["available_runs"], f"grid {a},{b} valid n")
        same(plotted["structure_successes"], cell["support"]["structure_success"]["successes"], f"grid {a},{b} support n")
    for comparison_key, recorded_summary in [("tau02", summary), ("tau06", noise_summary)]:
        comparison = panels["E"]["comparisons"][comparison_key]
        levels = recorded_summary["cohorts"]["baseline_noise"]["levels"]
        for i, value in enumerate(PLOT_NOISE):
            level = next(row for row in levels if np.isclose(float(row["noise_sigma_fraction"]), value))
            same(comparison["structure_counts"][i]["successes"], level["support"]["structure_success"]["successes"],
                 f"{comparison_key} noise {value} support n")
            same(comparison["structure_counts"][i]["terminal_runs"], level["observed_terminal_runs"],
                 f"{comparison_key} noise {value} terminal n")
            for key in COEFFICIENTS:
                plotted = comparison["coefficient_absolute_relative_error_percent"][key][i]
                recorded = level["coefficients"][key]["absolute_relative_error_percent"]
                for ours, theirs in [("mean", "mean_available_outputs"), ("minimum", "minimum"), ("maximum", "maximum"), ("n", "available_runs")]:
                    same(plotted[ours], recorded[theirs], f"{comparison_key} noise {value} {key} {ours}")
    return "PASS"
