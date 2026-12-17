"""Figure 4A/B: tolerance-specific gel prune/refit columns and kernel cost."""
import hashlib
import json

import numpy as np
from matplotlib.lines import Line2D

import figstyle as fs
from data_to_energy_pruning import draw_pruning

from paths import FIGURE4, ROOT
ANALYSIS = FIGURE4 / "gel_pruning_tolerance.json"
EFFICIENCY = FIGURE4 / "gel_pruning_efficiency.json"
COLORS = ("#2f6db3", "#765197", "#a46719")
BASIS_ORDER = ("I1", "I2/I1", "I2", "I1**2", "I2**2/I1**2")
ENERGY_ORDER = ("I1**2", "I1", "I2", "I2/I1")
BASIS_TEX = {"I1**2": r"I_1^2", "I1": "I_1", "I2": "I_2", "I2/I1": r"I_2/I_1"}


def draw_gel_panels(fig, bg):
    """Use one prune-to-refit column per tolerance, matching Figure 2D/E."""
    height = fig.get_figheight()

    def text(x, y, value, **kw):
        options = dict(ha="left", va="center", fontsize=6.6, color=fs.INK)
        options.update(kw)
        return bg.text(x, y/height, value, **options)

    def axes(x, y, width, h):
        return fig.add_axes([x, y/height, width, h/height], zorder=3)

    def style(ax, grid=False):
        fs.style_axes(ax, grid=grid)
        ax.tick_params(pad=1.3, length=2.1, width=.4, labelsize=6.3)
        ax.xaxis.label.set_size(6.6)
        ax.yaxis.label.set_size(6.6)

    study = json.loads(ANALYSIS.read_text(encoding="utf-8"))
    timing = json.loads(EFFICIENCY.read_text(encoding="utf-8"))
    runs = study["runs"]
    assert [r["tolerance"] for r in runs] == [.02, .15, .85]
    assert [r["final"]["term_count"] for r in runs] == [4, 3, 2]
    displayed_runs = [r for r in runs if r["tolerance"] in (.15, .85)]
    column_width = .240
    prune_bottom, prune_height = 1.88, .64
    # Leave a clear gap below the pruning axes and their tick labels.
    # The refit curves and cost panel share this bottom alignment.
    refit_bottom, refit_height = .68, .82

    text(.018, 2.85, "A", fontsize=10, weight="bold")
    text(.756, 2.85, "B", fontsize=10, weight="bold")
    handles = [Line2D([], [], color=fs.PATHS[m][0], marker=fs.PATHS[m][1],
                      mfc="white", ms=3, mew=.6, lw=.85, label=m)
               for m in ("UT", "PS", "ET")]
    fig.legend(handles=handles, loc="center right", bbox_to_anchor=(.699, 2.85/height),
               ncol=3, frameon=False, fontsize=6.6, handlelength=1.7,
               columnspacing=1., handletextpad=.4, borderaxespad=0)

    column_records = []
    for index, (run, x) in enumerate(zip(displayed_runs, (.100, .430))):
        center = x+column_width/2
        text(center, 2.62, rf"Pruning tolerance $\tau={run['tolerance_percent']:g}\%$", ha="center",
             fontsize=7.4, weight="bold")
        rows = {row["basis"]: row for row in run["diagnostic_rows"]}
        entry = dict(rows=[rows[key] for key in BASIS_ORDER], xscale="linear",
                     budget_percent=run["budget_percent_peak"])
        ax = axes(x+.015, prune_bottom, column_width-.015, prune_height)
        draw_pruning(ax, {"key": "yohsuke"}, entry)
        ax.tick_params(axis="x", labelsize=6.1, pad=1.5)
        ax.tick_params(axis="y", labelsize=6.5, pad=1.8)
        ax = axes(x, refit_bottom, column_width, refit_height)
        for mode in ("UT", "PS", "ET"):
            color, marker = fs.PATHS[mode]
            points = run["final"]["point_predictions"][mode]
            curve = run["final"]["curves"][mode]
            ax.plot(points["stretch"], np.asarray(points["stress_target"])/study["peak_stress"],
                    marker, ms=2.5, mfc="white", mec=color, mew=.5, ls="none", zorder=4)
            ax.plot(curve["stretch"], np.asarray(curve["stress"])/study["peak_stress"],
                    color=color, lw=.9, zorder=3)
        ax.set(xlim=(.95, 4.10), ylim=(-.035, 1.08), xticks=[1.5, 3.0],
               yticks=[0, .5, 1], xlabel=r"$\lambda_1$")
        if index == 0:
            ax.set_ylabel(r"$P/P_{\max}$", labelpad=1.4)
        style(ax, grid=True)
        ax.set_xlabel(r"$\lambda_1$", labelpad=1.0, fontsize=6.6)
        terms = []
        for basis in ENERGY_ORDER:
            value = run["final"]["coefficients"].get(basis, 0)
            if value == 0:
                continue
            sign = "-" if value < 0 else ("+" if terms else "")
            if abs(value) < .01:
                mantissa, exponent = f"{abs(value):.3e}".split("e")
                number = rf"{mantissa}\!\times\!10^{{{int(exponent)}}}"
            else:
                number = f"{abs(value):.4f}"
            terms.append(rf"{sign}{number}\,\Delta({BASIS_TEX[basis]})")
        text(center, refit_bottom-.33, rf"$\Psi={''.join(terms)}$", ha="center", fontsize=6.4)
        column_records.append(dict(tolerance=run["tolerance"],
                                   budget_percent_peak=run["budget_percent_peak"],
                                   diagnostic_rows=entry["rows"],
                                   expression=run["final"]["expression"]))

    # The cost panel continues to show the same recorded five-derivative task.
    # Align the cost axis with the top of the prune row and bottom of the refit row.
    cost_height = prune_bottom+prune_height-refit_bottom
    ax = axes(.809, refit_bottom, .177, cost_height)
    keys = ["unpruned", "tau_02", "tau_15", "tau_85"]
    values = [timing["summary"][key+"_gradient_hessian"] for key in keys]
    median = np.array([v["median_ns"] for v in values])
    q1 = np.array([v["q1_ns"] for v in values])
    q3 = np.array([v["q3_ns"] for v in values])
    bars = ax.bar(np.arange(4), median, width=.62, color=["#b0b5bc", *COLORS], zorder=3)
    ax.errorbar(np.arange(4), median, yerr=[median-q1, q3-median], fmt="none",
                ecolor="#333942", elinewidth=.6, capsize=1.6, capthick=.6, zorder=4)
    for i, value in enumerate(median):
        ax.text(i, q3[i]+.12, f"{value:.2f}", ha="center", va="bottom", fontsize=6.3)
    ax.set(xlim=(-.6, 3.6), ylim=(0, max(q3)*1.22), xticks=np.arange(4),
           xticklabels=["5*", "4", "3", "2"], ylabel="Time (ns / call)",
           xlabel="Number of terms")
    ax.set_title(r"$\Psi_{,i},\;\Psi_{,ij}$", fontsize=7, pad=5)
    style(ax)
    legend_labels = ["Raw SR", r"$\tau=2\%$", r"$\tau=15\%$", r"$\tau=85\%$"]
    # Matplotlib fills columns first; retain the bar order when read by rows.
    legend_order = [0, 2, 1, 3]
    fig.legend([bars[i] for i in legend_order], [legend_labels[i] for i in legend_order],
               loc="upper center", bbox_to_anchor=(.8975, (refit_bottom-.38)/height),
               ncol=2, frameon=False, fontsize=6.4, handlelength=1.0,
               handleheight=.75, handletextpad=.45, columnspacing=1.1,
               labelspacing=.45, borderaxespad=0)
    return dict(
        panel_labels=["A", "B"],
        source_sha256={str(p.relative_to(ROOT)).replace("\\", "/"):
                       hashlib.sha256(p.read_bytes()).hexdigest() for p in (ANALYSIS, EFFICIENCY)},
        tolerance=[r["tolerance"] for r in runs],
        displayed_prune_refit_tolerance=[r["tolerance"] for r in displayed_runs],
        term_counts=[r["final"]["term_count"] for r in runs],
        final_rmse_kpa=[r["final"]["rmse"] for r in runs],
        prune_refit_columns=column_records,
        cost_task="gradient_hessian", cost_models=keys,
        cost_median_ns=median.tolist(), cost_q1_ns=q1.tolist(), cost_q3_ns=q3.tolist(),
    )
