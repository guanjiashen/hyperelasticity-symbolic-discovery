"""Plot the matched-workload comparison and plate Newton convergence tests."""
from pathlib import Path
import json
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter
from matplotlib.colors import LogNorm
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "examples/discovery"))
import figstyle as fs

COLORS = {'SR': fs.C_ACCENT, 'NN8': fs.PATHS['PS'][0], 'NN4x2': fs.PATHS['ET'][0]}
LABELS = {'SR': 'SR', 'NN8': r'NN$_8$', 'NN4x2': r'NN$_{4,4}$'}
LINESTYLES = {'SR': '-', 'NN8': '--', 'NN4x2': '-.'}
DISPLAYED_MODELS = ('SR', 'NN8')
ARCHITECTURE_WIDTHS = (8, 16, 32, 64)
ARCHITECTURE_DEPTHS = (1, 2, 4, 8)


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf8'))


def load_kernel(path, architecture_path):
    """Normalize actual measurements, without a timing model or extrapolation.

    Controlled architecture points are medians across the three seed-specific
    measured CPU medians. Their bands span those three seed medians, rather
    than the repetitions within a single seed.
    """
    measured = read_json(path)
    data = {'evaluation_scaling': [], 'architecture_scaling': []}
    for row in measured['evaluation_curve']:
        if row['model'] not in DISPLAYED_MODELS:
            continue
        data['evaluation_scaling'].append({
            'model': row['model'], 'evaluations': row['evaluations_per_trial'],
            **{key: row[key] for key in ['trials', 'cpu_seconds_median',
                                        'cpu_seconds_min', 'cpu_seconds_max']},
        })
    architecture_measured = read_json(architecture_path)
    assert architecture_measured['status'] == 'PASS'
    costs = architecture_measured['architecture_costs']
    controlled = [row for row in costs if row['kind'] == 'controlled_untrained']
    topologies = sorted({(row['hidden_depth'], row['width']) for row in controlled})
    assert topologies == [(d, w) for d in ARCHITECTURE_DEPTHS for w in ARCHITECTURE_WIDTHS]
    for depth, width in topologies:
        rows = [row for row in controlled if row['hidden_depth'] == depth and row['width'] == width]
        assert len(rows) == 3 and len({row['seed'] for row in rows}) == 3
        values = np.array([row['cpu_ns_per_evaluation_median'] for row in rows])
        data['architecture_scaling'].append({
            'depth': depth, 'width': width, 'seed_count': len(rows),
            'cpu_ns_per_evaluation': float(np.median(values)),
            'cpu_ns_per_evaluation_min': float(values.min()),
            'cpu_ns_per_evaluation_max': float(values.max()),
            'seed_medians_ns': values.tolist(),
            'measurement_source': Path(architecture_path).name,
        })
    sr = [row for row in costs if row['kind'] == 'frozen' and row['name'] == 'SR']
    assert len(sr) == 1
    data['architecture_SR_cpu_ns_per_evaluation'] = sr[0]['cpu_ns_per_evaluation_median']
    data['architecture_SR_measurement'] = sr[0]
    for row in data['architecture_scaling']:
        row['cost_relative_to_SR'] = row['cpu_ns_per_evaluation'] / data['architecture_SR_cpu_ns_per_evaluation']
    data['frozen_reference_measurements'] = [row for row in costs if row['kind'] == 'frozen'
                                              and row['name'] in DISPLAYED_MODELS]
    for row in data['evaluation_scaling']:
        assert row['model'] in COLORS
        assert row['evaluations'] > 0
        assert 0 < row['cpu_seconds_min'] <= row['cpu_seconds_median'] <= row['cpu_seconds_max']
    for model in DISPLAYED_MODELS:
        rows = [r for r in data['evaluation_scaling'] if r['model'] == model]
        assert len(rows) >= 3, f'At least three measured evaluation counts are required for {model}'
        assert len({r['evaluations'] for r in rows}) == len(rows)
    for row in data['architecture_scaling']:
        assert row['depth'] > 0 and row['width'] > 0 and row['cpu_ns_per_evaluation'] > 0
    assert data['architecture_SR_cpu_ns_per_evaluation'] > 0
    return data


def title(ax, text):
    ax.set_title(text, fontsize=8, pad=8)


def structural_panel(ax, cases):
    for item, history in cases:
        model = item['model']
        ax.plot(history['grip_displacement_mm'], history['total_top_constraint_force_N'],
                color=COLORS[model], ls=LINESTYLES[model], lw=1.2,
                label=LABELS[model], zorder=3 if model == 'SR' else 2)
        if not item['completed']:
            x, y = item['final_grip_displacement_mm'], item['final_force_N']
            ax.plot(x, y, marker='x', color=COLORS[model], ms=5, mew=1.1, zorder=5)
            ax.annotate('Not completed', xy=(x, y), xytext=(36, 23.0),
                        color=COLORS[model], fontsize=6,
                        arrowprops={'arrowstyle': '-', 'lw': .6, 'color': COLORS[model]},
                        ha='left', va='center')
    ax.axhline(20, color=fs.INK3, lw=.65, ls=':', zorder=1)
    ax.set(xlim=(0, 67), ylim=(0, 26), xlabel='Grip displacement (mm)',
           ylabel='Grip force (N)', xticks=[0, 20, 40, 60], yticks=[0, 10, 20])
    ax.legend(loc='upper left', frameon=False, handlelength=2.4, fontsize=6)
    title(ax, 'Structural response')


def newton_panels(ax_residual, ax_mapping, data):
    length_mm = data['reference_length_mm']
    styles = [(fs.C_ACCENT, '-', 'o'), ('#6e9ed0', '--', 's')]
    normalized_residuals, normalized_errors = [], []
    for state, (color, style, marker) in zip(data['times'], styles):
        label = rf'$t={state["time_s"]:.3f}$ s'
        residual = np.array(state['production_residuals_N'])
        normalized_residuals.extend(residual / residual[0])
        ax_residual.semilogy(np.arange(len(residual)), residual / residual[0],
                            color=color, ls=style, marker=marker, ms=3.5, lw=1.05, label=label)
        scales = [s for s in state['scales'] if s['epsilon_mm'] > 0]
        eps = np.array([s['epsilon_mm'] for s in scales]) / length_mm
        err = np.array([s['first_update_error_mm'] for s in scales]) / length_mm
        normalized_errors.extend(err)
        ax_mapping.loglog(eps, err, color=color, ls=style, marker=marker,
                          ms=3.5, lw=1.05, label=label)
    eps = np.array([s['epsilon_mm'] for s in data['times'][0]['scales']
                    if s['epsilon_mm'] > 0]) / length_mm
    reference = np.array([s['first_update_error_mm'] for s in data['times'][0]['scales']
                          if s['epsilon_mm'] > 0])[0] / length_mm * .42 * (eps / eps[0]) ** 2
    ax_mapping.loglog(eps, reference, '--', color=fs.INK2, lw=.85, label='Slope 2 reference')
    residual_updates = max(state['production_updates'] for state in data['times'])
    residual_minimum = min(value for value in normalized_residuals if value > 0)
    mapping_values = np.concatenate([normalized_errors, reference])
    ax_residual.set(xlabel='Newton update $j$', ylabel=r'$\|\mathbf{R}_j\|_2/\|\mathbf{R}_0\|_2$',
                    xticks=np.arange(residual_updates + 1),
                    xlim=(-.1, residual_updates + .1), ylim=(residual_minimum * .4, 2.3))
    ax_mapping.set(xlabel=r'Initial perturbation $\varepsilon/L_0$',
                   ylabel=r'Single-update error $e_1/L_0$', xticks=eps,
                   xlim=(eps.min() * .9, eps.max() * 1.1),
                   ylim=(mapping_values.min() * .6, mapping_values.max() * 1.7))
    formatter = ScalarFormatter(useMathText=True)
    formatter.set_powerlimits((0, 0))
    formatter.set_useOffset(False)
    ax_mapping.xaxis.set_major_formatter(formatter)
    ax_mapping.minorticks_off()
    for ax in [ax_residual, ax_mapping]:
        ax.legend(loc='upper right' if ax is ax_residual else 'upper left',
                  frameon=False, fontsize=5.8, handlelength=2.1)
        ax.text(.04, .04, '2,962-element C3D6 mesh', transform=ax.transAxes,
                fontsize=5.8, color=fs.INK2, va='bottom')
    title(ax_residual, 'Newton residuals')
    title(ax_mapping, 'Local Newton scaling')


def timing_count_panel(ax, data):
    for model in DISPLAYED_MODELS:
        rows = sorted([r for r in data['evaluation_scaling'] if r['model'] == model],
                      key=lambda r: r['evaluations'])
        n = np.array([r['evaluations'] for r in rows])
        median = np.array([r['cpu_seconds_median'] for r in rows])
        low = np.array([r['cpu_seconds_min'] for r in rows])
        high = np.array([r['cpu_seconds_max'] for r in rows])
        # Open markers and wider caps keep small ranges visible on log axes;
        # retain the exact five-trial min/max values.
        ax.errorbar(n, median, yerr=np.vstack([median-low, high-median]),
                    color=COLORS[model], ls=LINESTYLES[model], marker='o',
                    ms=3.0, mfc='white', mew=.8, lw=1.05,
                    elinewidth=.85, capsize=3.0,
                    capthick=.85, barsabove=True, label=LABELS[model])
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set(xlabel='Constitutive evaluations', ylabel='CPU time (s)')
    ax.legend(loc='upper left', frameon=False, fontsize=6, handlelength=2.4)
    title(ax, 'Evaluation-count scaling')


def architecture_heatmap(ax, color_ax, data):
    """Show all measured topologies once, normalized by the same-batch SR."""
    lookup = {(row['depth'], row['width']): row['cost_relative_to_SR']
              for row in data['architecture_scaling']}
    ratios = np.array([[lookup[depth, width] for width in ARCHITECTURE_WIDTHS]
                       for depth in ARCHITECTURE_DEPTHS])
    maximum = 10. ** np.ceil(np.log10(ratios.max()))
    norm = LogNorm(vmin=1., vmax=maximum)
    cmap = plt.get_cmap('viridis')
    mesh = ax.pcolormesh(np.arange(len(ARCHITECTURE_WIDTHS) + 1),
                         np.arange(len(ARCHITECTURE_DEPTHS) + 1), ratios,
                         cmap=cmap, norm=norm, edgecolors='white', linewidth=.45)
    for row, depth in enumerate(ARCHITECTURE_DEPTHS):
        for column, width in enumerate(ARCHITECTURE_WIDTHS):
            value = lookup[depth, width]
            label = f'{value:.1f}' if value < 10 else f'{value:.0f}'
            ax.text(column + .5, row + .5, label, ha='center', va='center',
                    fontsize=6.5, color='white')
    ax.set(xlabel='Neurons per hidden layer', ylabel='Hidden layers',
           xticks=np.arange(len(ARCHITECTURE_WIDTHS)) + .5,
           xticklabels=ARCHITECTURE_WIDTHS,
           yticks=np.arange(len(ARCHITECTURE_DEPTHS)) + .5,
           yticklabels=ARCHITECTURE_DEPTHS)
    ax.tick_params(length=0)
    title(ax, 'Untrained model cost')
    ticks = 10. ** np.arange(int(np.log10(maximum)) + 1)
    colorbar = ax.figure.colorbar(mesh, cax=color_ax, ticks=ticks)
    colorbar.ax.set_yticklabels([f'{tick:g}' for tick in ticks])
    colorbar.ax.minorticks_off()
    colorbar.ax.tick_params(labelsize=6, length=2, pad=2)
    colorbar.ax.set_title('Time / SR', fontsize=6.5, pad=7)
    colorbar.outline.set_linewidth(.5)
    return ratios


def render(cases, kernel, folder):
    output = folder / "fig4-neural-symbolic-comparison"
    fs.use_latex_fonts()
    plt.rcParams.update({'font.size': 7, 'axes.labelsize': 7,
                         'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5})
    fig = plt.figure(figsize=(7.2, 2.5))
    axes = [fig.add_axes([.065, .24, .235, .58]),
            fig.add_axes([.395, .24, .235, .58]),
            fig.add_axes([.735, .24, .200, .58])]
    color_ax = fig.add_axes([.947, .24, .013, .58])
    structural_panel(axes[0], cases)
    timing_count_panel(axes[1], kernel)
    architecture_heatmap(axes[2], color_ax, kernel)
    for letter, ax in zip('ABC', axes):
        fs.style_axes(ax, grid=letter != 'C')
        p = ax.get_position()
        fs.panel_letter(fig, p.x0-.035, .98, letter, fontsize=10)
    fs.prepare_latex_text(fig)
    fig.savefig(output.with_suffix('.pdf'), dpi=400)
    fig.savefig(output.with_suffix('.png'), dpi=300, facecolor='white')
    plt.close(fig)
    return [output.with_suffix('.pdf'), output.with_suffix('.png')]


def render_newton(data, folder):
    paths = [folder / "fig3_newton_residuals", folder / "fig3_newton_scaling"]
    """Two compact, unlabeled vector panels to place together in Fig. 3D."""
    fs.use_latex_fonts()
    figures, axes = [], []
    for _ in paths:
        fig, ax = plt.subplots(figsize=(7.6/2.54, 3.0/2.54))
        fig.subplots_adjust(left=.18, right=.98, bottom=.31, top=.78)
        figures.append(fig)
        axes.append(ax)
    newton_panels(*axes, data)
    outputs = []
    for index, (fig, ax, path) in enumerate(zip(figures, axes, paths)):
        fs.style_axes(ax)
        for text in list(ax.texts):
            text.remove()
        ax.set_title('Newton residuals' if index == 0 else 'Local Newton scaling',
                     fontsize=7, pad=3)
        ax.set_xlabel('Newton update $j$' if index == 0 else r'Perturbation $\varepsilon/L_0$',
                      fontsize=6.8, labelpad=1.5)
        ax.set_ylabel(r'$\|\mathbf{R}_j\|_2/\|\mathbf{R}_0\|_2$' if index == 0
                      else r'Error $e_1/L_0$', fontsize=6.8, labelpad=2)
        ax.tick_params(axis='both', labelsize=6.8, pad=1, length=2)
        if index == 0:
            ax.set_yticks([1., 1.e-3, 1.e-6])
            ax.minorticks_off()
        handles, labels = ax.get_legend_handles_labels()
        if index == 1:
            handles, labels = handles[:2], labels[:2]
            ax.xaxis.get_offset_text().set_fontsize(6.8)
            ax.text(.75, .07, r'$\propto(\varepsilon/L_0)^2$', transform=ax.transAxes,
                    color=fs.INK2, fontsize=6.8, ha='center', va='bottom')
        ax.legend(handles, labels, loc='upper right' if index == 0 else 'upper left',
                  frameon=False, fontsize=6.8, handlelength=1.8,
                  borderpad=.15, labelspacing=.1, handletextpad=.45)
        fs.prepare_latex_text(fig)
        fig.savefig(path.with_suffix('.pdf'), dpi=400)
        fig.savefig(path.with_suffix('.png'), dpi=400, facecolor='white')
        outputs += [path.with_suffix('.pdf'), path.with_suffix('.png')]
        plt.close(fig)
    return outputs
