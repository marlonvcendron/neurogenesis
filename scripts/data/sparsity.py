import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, FuncFormatter

from scipy.stats import sem

from utils.data import load_pattern_data
from utils.plot_styles import (
    cell_colors, igc_conn_prob_label, apply_paper_style, fig_size, panel_label,
)
from utils.sparsity import gini_index, hoyer

apply_paper_style()


def compute_sparsity(spike_counts, fn, has_neurogenesis):
    """Compute sparsity for each cell type and the combined gc population."""
    mgc = spike_counts.get('mgc', np.array([]))
    igc = spike_counts.get('igc', np.array([]))
    pca3 = spike_counts.get('pca3', np.array([]))

    gc = np.concatenate([mgc, igc]) if has_neurogenesis and len(igc) > 0 else mgc

    return {
        'mgc': fn(mgc) if len(mgc) > 0 else np.nan,
        'igc': fn(igc) if has_neurogenesis and len(igc) > 0 else np.nan,
        'pca3': fn(pca3) if len(pca3) > 0 else np.nan,
        'gc': fn(gc) if len(gc) > 0 else np.nan,
    }


def collect_sparsity(fn, data, groups):
    """Collect mean sparsity and SEM per group for each cell type."""
    group_values = {g: {'mgc': [], 'igc': [], 'pca3': [], 'gc': []} for g in groups}
    set_means = {g: {'mgc': [], 'igc': [], 'pca3': [], 'gc': []} for g in groups}  # per pattern set, the unit for the SEM

    for group in groups:
        has_neurogenesis = 'neurogenesis' in group
        for trial in data[group]:
            trial_values = {ct: [] for ct in set_means[group]}
            for pattern in trial['patterns'][:-1]:
                sc = pattern.get('spike_counts', {})
                if not sc:
                    continue
                vals = compute_sparsity(sc, fn, has_neurogenesis)
                for ct in vals:
                    if not np.isnan(vals[ct]):
                        group_values[group][ct].append(vals[ct])
                        trial_values[ct].append(vals[ct])
            for ct, v in trial_values.items():
                if v:
                    set_means[group][ct].append(np.mean(v))

    means = {ct: [] for ct in ['mgc', 'igc', 'pca3', 'gc']}
    errors = {ct: [] for ct in ['mgc', 'igc', 'pca3', 'gc']}

    for group in groups:
        for ct in means:
            vals = group_values[group][ct]
            means[ct].append(np.mean(vals) if vals else np.nan)
            sets = set_means[group][ct]
            errors[ct].append(sem(sets) if len(sets) > 1 else 0.0)

    return means, errors


panel_specs = [
    ('gc',   cell_colors['gc'],   'All GC', '-'),
    ('mgc',  cell_colors['mgc'],  'mGC',    '-'),
    ('igc',  cell_colors['igc'],  'iGC',    '-'),
    ('pca3', cell_colors['pca3'], 'pCA3',   '-'),
]


def _draw_panel(ax, ct, color, label, fn_means, fn_errs, ng_groups):
    ng_idx = slice(1, None)
    ctrl_val = fn_means[ct][0]
    ng_vals = np.array(fn_means[ct][ng_idx])
    ng_err  = np.array(fn_errs[ct][ng_idx])

    ctrl_line = None
    if not np.isnan(ctrl_val):
        ctrl_line, = ax.plot([], [], color=cell_colors['control'], linestyle='--')
        ax.axhline(y=ctrl_val, color=cell_colors['control'], linestyle='--')

    ax.plot(range(len(ng_groups)), ng_vals, color=color, linestyle='-')
    ax.fill_between(range(len(ng_groups)), ng_vals - ng_err, ng_vals + ng_err,
                    color=color, alpha=0.2)

    ax.set_xticks(range(len(ng_groups)))
    ax.set_xticklabels([10, '', '', 40, '', '', 70, '', '', 100])
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f'{x:.2f}'.lstrip('0')))

    label_x = 0.9 if label == 'iGC' else 0.03
    ax.text(label_x, 0.97, label, transform=ax.transAxes, ha='left', va='top', color=color, fontweight='bold', fontsize=16)
    ax.spines['right'].set_visible(False)
    ax.spines['top'].set_visible(False)

    return ctrl_line


_MEASURES = {
    'gini': (gini_index, 'Gini Sparsity'),
    'hoyer': (hoyer, 'Hoyer Sparsity'),
}


def draw(fig, spec, data, groups, measure='gini', label=None):
    fn, ylabel = _MEASURES[measure]
    means, errs = collect_sparsity(fn, data, groups)
    ng_groups = groups[1:]

    inner = spec.subgridspec(4, 1, hspace=0.15)
    axes = [fig.add_subplot(inner[i]) for i in range(4)]

    ctrl_line = None
    for ax, (ct, color, lab, _) in zip(axes, panel_specs):
        line = _draw_panel(ax, ct, color, lab, means, errs, ng_groups)
        if line is not None:
            ctrl_line = line

    for ax in axes[:-1]:
        ax.tick_params(labelbottom=False)

    host = fig.add_subplot(spec, frameon=False)
    host.tick_params(labelcolor='none', top=False, bottom=False, left=False, right=False)
    host.set_xticks([])
    host.set_yticks([])
    host.set_ylabel(ylabel, labelpad=42, y=0.54)

    axes[-1].set_xlabel(igc_conn_prob_label)

    if ctrl_line is not None:
        axes[0].legend([ctrl_line], ['Control'], loc='lower right', frameon=False)

    if label:
        panel_label(axes[0], label)

    return axes


def main():
    data = load_pattern_data('june_final')
    groups = sorted(list(data.keys()))

    for measure in ('gini', 'hoyer'):
        fig = plt.figure(figsize=fig_size(0.25, aspect=2.5), dpi=300)
        draw(fig, fig.add_gridspec(1, 1)[0], data, groups, measure=measure)
        # fig.savefig(f'figures/plots/sparsity_{measure}.jpg', dpi=300, format='jpg', bbox_inches='tight')
        fig.savefig(f'figures/plots/sparsity_{measure}.pdf', format='pdf', bbox_inches='tight')
        plt.close(fig)


if __name__ == '__main__':
    main()
