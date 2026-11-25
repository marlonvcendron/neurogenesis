import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from scipy.stats import sem

from utils.data import load_pattern_data
from utils.patterns import orthogonalization_degree
from utils.plot_styles import apply_paper_style, cell_colors, fig_size, panel_label

apply_paper_style()

LEVELS = ["neurogenesis_0.1_ca3", "neurogenesis_0.5_ca3", "neurogenesis_1.0_ca3"]
POPULATIONS = [("mgc_pattern", "mGC", "mgc"), ("pca3_pattern", "pCA3", "pca3")]


# Mean output orthogonalization per input similarity, with the SEM across the pattern sets
def _curve(data, group, key):
    o_in, o_out = {}, {}
    for trial in data[group]:
        orig = trial["original_pattern"]
        for pattern in trial["patterns"][:-1]:
            sim = pattern["in_similarity"]
            o_in.setdefault(sim, []).append(
                orthogonalization_degree(orig["pp_pattern"], pattern["pp_pattern"])
            )
            o_out.setdefault(sim, []).append(
                orthogonalization_degree(orig[key], pattern[key])
            )
    sims = sorted(o_in)
    return (
        np.array([np.mean(o_in[s]) for s in sims]),
        np.array([np.mean(o_out[s]) for s in sims]),
        np.array([sem(o_out[s]) for s in sims]),
    )


def draw(fig, spec, data, key, name, color_key, label=None):
    ax = fig.add_subplot(spec)
    ax.plot([0, 0.55], [0, 0.55], color="gray", linestyle="--", label="Identity")

    x, y, e = _curve(data, "control_ca3", key)
    ax.errorbar(
        x,
        y,
        yerr=e,
        color=cell_colors["control"],
        linestyle="--",
        marker="o",
        markersize=4,
        label="Control",
    )

    cmap = LinearSegmentedColormap.from_list(
        "levels", ["#d9d9d9", cell_colors[color_key]]
    )
    for i, group in enumerate(LEVELS):
        x, y, e = _curve(data, group, key)
        level = int(round(float(group.split("_")[1]) * 100))
        ax.errorbar(
            x,
            y,
            yerr=e,
            color=cmap(0.35 + 0.65 * i / (len(LEVELS) - 1)),
            marker="o",
            markersize=4,
            label=f"EC→iGC {level}% of mGC",
        )

    ax.set_xlim(0, 0.55)
    ax.set_ylim(0, 0.55)
    ax.set_aspect("equal")
    ax.spines["right"].set_visible(False)
    ax.spines["top"].set_visible(False)
    ax.set_xlabel("Input orthogonalization ($\\mathcal{O}^{(in)}$)")
    ax.set_ylabel(f"{name} output orthogonalization ($\\mathcal{{O}}^{{(out)}}$)")
    # Input similarity X maps to O_in = (1 - X) / 1.8 for patterns with 10% active cells
    top = ax.secondary_xaxis(
        "top", functions=(lambda o: 100 * (1 - 1.8 * o), lambda s: (1 - s / 100) / 1.8)
    )
    top.set_xlabel("Input similarity (%)")
    top.set_xticks([90, 70, 50, 30, 10])
    ax.legend(loc="lower right", frameon=False)

    if label:
        panel_label(ax, label)

    return ax


def main():
    data = load_pattern_data("june_final")

    fig = plt.figure(figsize=fig_size(0.8, aspect=0.5), dpi=300)
    gs = fig.add_gridspec(1, 2, wspace=0.35)
    for i, (key, name, color_key) in enumerate(POPULATIONS):
        draw(fig, gs[i], data, key, name, color_key, label=f"({'ab'[i]})")
    fig.savefig(
        "figures/plots/orthogonalization_identity.pdf",
        format="pdf",
        bbox_inches="tight",
    )
    plt.close(fig)


if __name__ == "__main__":
    main()
