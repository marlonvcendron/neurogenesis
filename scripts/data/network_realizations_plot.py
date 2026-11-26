import csv
import os

import matplotlib.pyplot as plt
import numpy as np

from utils.plot_styles import apply_paper_style, cell_colors, fig_size, igc_conn_prob_label, panel_label

ROOT = os.environ.get("ROOT", "network_realizations")
CSV = os.path.join("reports", ROOT, "per_network.csv")
OUT = f"figures/plots/{ROOT}.pdf"
PANELS = [
    ("act_mgc", "mGC activation (%)", "mgc"),
    ("sd_mgc", "mGC pattern separation ($\\mathcal{S}_D$)", "mgc"),
    ("sd_gc", "All GC pattern separation ($\\mathcal{S}_D$)", "gc"),
    ("sd_pca3", "pCA3 pattern separation ($\\mathcal{S}_D$)", "pca3"),
]


def main():
    apply_paper_style()
    with open(CSV) as f:
        rows = list(csv.DictReader(f))
    conditions = list(dict.fromkeys(r["condition"] for r in rows))
    labels = ["Control" if c == "control" else f"{round(100 * float(c))}" for c in conditions]
    seeds = list(dict.fromkeys(r["seed"] for r in rows if r["seed"] != "main"))
    x = np.arange(len(conditions))

    def values(seed, key):
        return np.array([float(next(r[key] for r in rows if r["seed"] == seed and r["condition"] == c)) for c in conditions])

    fig, axes = plt.subplots(2, 2, figsize=fig_size(0.7, aspect=0.8), dpi=300)
    for ax, (key, ylabel, color), letter in zip(axes.flat, PANELS, "abcd"):
        per_seed = np.array([values(s, key) for s in seeds])
        for y in per_seed:
            ax.plot(x, y, color="0.75", linewidth=0.6, zorder=1)
        mean, sd = per_seed.mean(0), per_seed.std(0, ddof=1)
        ax.errorbar(x, mean, yerr=sd, color=cell_colors[color], linewidth=2, marker="o", markersize=6, capsize=4,
                    zorder=3, label=f"Realizations (n = {len(seeds)}), mean $\\pm$ SD")
        ax.plot(x, values("main", key), color=cell_colors["control"], linestyle="--", marker="*", markersize=9,
                zorder=4, label="Network of the main results")
        if key.startswith("sd_"):
            ax.axhline(1, color="gray", linestyle=":", linewidth=1.5)
        ax.set_xticks(x, labels)
        ax.set_xlim(-0.3, len(conditions) - 0.7)
        ax.set_xlabel(igc_conn_prob_label)
        ax.set_ylabel(ylabel)
        ax.spines["right"].set_visible(False)
        ax.spines["top"].set_visible(False)
        panel_label(ax, f"({letter})")

    axes[0, 0].legend(frameon=False, fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT, format="pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()
