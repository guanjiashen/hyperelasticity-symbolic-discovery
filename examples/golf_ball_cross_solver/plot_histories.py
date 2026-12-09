"""Plot the native LS-DYNA AB baseline against the OpenRadioss SR runs."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FormatStrFormatter


HERE = Path(__file__).resolve().parent
from compare import FIELDS_COLUMNS, HISTORY_COLUMNS, read_numeric_csv


MODELS = ("LS-DYNA AB", "OpenRadioss SR")
COLORS = ("#24639a", "#c85a36")
AXES = (
    ("Normal force (kN)", (-1.0, 21.7), (0, 5, 10, 15, 20)),
    ("Normal velocity (m/s)", (-72, 66), (-60, -40, -20, 0, 20, 40, 60)),
    ("Ball internal energy (J)", (-4, 101), (0, 20, 40, 60, 80, 100)),
    ("Axial compression (mm)", (-7, 17), (-5, 0, 5, 10, 15)),
)
MAIN_TICKS = ((0, 10, 20), (-50, 0, 50), (0, 50, 100))


def load_curves(mesh):
    """Return time and response pairs in model and panel order."""
    results = HERE / "results" / mesh
    paths = (
        (results / "lsdyna_history.csv", results / "lsdyna_fields.csv"),
        (results / "radioss_history.csv", results / "radioss_fields.csv"),
    )
    runs = []
    for history_path, fields_path in paths:
        t, force, velocity, energy, _ = read_numeric_csv(history_path, HISTORY_COLUMNS).T
        field_time, diameter = read_numeric_csv(fields_path, FIELDS_COLUMNS).T
        runs.append((
            (t, force / 1000),
            (t, velocity),
            (t, energy),
            (field_time, diameter[0] - diameter),
        ))
    return runs


def plot_line_set(axes, curves, color, linestyle, linewidth, label):
    return [
        axis.plot(t, ordinate, color=color, linestyle=linestyle, linewidth=linewidth,
                  label=label)[0]
        for axis, (t, ordinate) in zip(axes, curves)
    ][0]


def style_axis(axis, ordinate_ticks, limits):
    axis.set(xlim=(0, 1), ylim=limits, yticks=ordinate_ticks)
    axis.xaxis.set_major_locator(FixedLocator([0, .2, .4, .6, .8, 1]))
    axis.xaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    axis.grid(color="#dedede", linewidth=.48)
    axis.set_axisbelow(True)
    axis.tick_params(length=2.4, width=.55, pad=2.2)


def plot_main(output, fine):
    """Match the aspect ratio and panel order of manuscript Fig. 4C."""
    with plt.rc_context({
        "font.serif": ["cmr10"],
        "axes.formatter.use_mathtext": True,
        "mathtext.fontset": "cm",
        "font.size": 7.5,
    }):
        fig, axes = plt.subplots(1, 3, figsize=(7.3, 1.38))
        fig.subplots_adjust(left=.066, right=.992, bottom=.279, top=.753, wspace=.36)
        handles = [
            plot_line_set(axes, values, color, style, width, model)
            for values, color, style, width, model in zip(
                fine, COLORS, ("-", (0, (3, 1.9))), (1.22, 1.0), MODELS
            )
        ]
        for axis, (title, limits, _), ticks in zip(axes, AXES, MAIN_TICKS):
            style_axis(axis, ticks, limits)
            axis.set_title(title, fontsize=8.25, pad=2.8)
            axis.set_xlabel("Time (ms)", labelpad=1.8)
            axis.spines[["top", "right"]].set_visible(False)
            axis.spines[["left", "bottom"]].set_color("#8c8c8c")
            axis.tick_params(colors="#444444")

        fig.legend(
            handles=handles, loc="upper center", bbox_to_anchor=(.53, 1.005), ncol=2,
            frameon=False, fontsize=7.3, handlelength=2.3, columnspacing=1.8, borderaxespad=.26,
        )
        save_plot(output, fig, "fig4_native_impact_histories", "Fine-mesh LS-DYNA AB and OpenRadioss SR impact histories")


def plot_si(output, fine, coarse):
    """Display the three main responses and axial compression for both meshes."""
    fig, panels = plt.subplots(2, 2, figsize=(7.1, 4.75), sharex=True)
    fig.subplots_adjust(left=.108, right=.983, bottom=.109, top=.893, wspace=.28, hspace=.24)
    axes = list(panels.flat)
    dashes = (0, (4.0, 2.4))
    styles = {}
    for mesh, runs, style, width in (("fine", fine, "-", 1.3), ("coarse", coarse, dashes, 1.0)):
        for model, color, values in zip(MODELS, COLORS, runs):
            label = f"{model}, {mesh}"
            styles[model, mesh] = plot_line_set(axes, values, color, style, width, label)

    for letter, axis, (label, limits, ticks) in zip("ABCD", axes, AXES):
        style_axis(axis, ticks, limits)
        axis.set_ylabel(label)
        axis.text(.029, .944, letter, transform=axis.transAxes,
                  va="top", fontsize=10, fontweight="bold")
    for axis in panels[1]:
        axis.set_xlabel("Time (ms)")

    fig.legend(
        handles=[styles[model, mesh] for model in MODELS for mesh in ("coarse", "fine")],
        loc="upper center", bbox_to_anchor=(.5, .986), ncol=4, frameon=False,
        fontsize=7.9, handlelength=2.0, columnspacing=1.17, handletextpad=.52,
    )
    save_plot(output, fig, "native_impact_histories_si", "Coarse and fine golf-ball impact histories")


def save_plot(output, fig, name, title):
    fig.savefig(output / f"{name}.pdf", metadata={"Title": title}, facecolor="white")
    fig.savefig(output / f"{name}.png", dpi=300, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["DejaVu Serif"],
        "font.size": 8.9,
        "axes.linewidth": .64,
        "pdf.fonttype": 42,
    })
    fine = load_curves("fine")
    coarse = load_curves("coarse")
    plot_main(args.output, fine)
    plot_si(args.output, fine, coarse)
