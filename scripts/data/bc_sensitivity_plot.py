import csv

import matplotlib.pyplot as plt
import numpy as np

from scripts.data.scale_sensitivity_plot import GROUPS, PANELS
from utils.plot_styles import apply_paper_style, fig_size, panel_label

CSV = "reports/bc_sensitivity/summary.csv"
OUT = "figures/plots/bc_sensitivity.pdf"
N_BCS = [40, 60, 80]


def main():
    apply_paper_style()
    with open(CSV) as f:
        rows = list(csv.DictReader(f))

    fig, axes = plt.subplots(2, 2, figsize=fig_size(0.7, aspect=0.8), dpi=300)
    for ax, (key, ylabel, _), letter in zip(axes.flat, PANELS, "abcd"):
        ax.axvline(60, color="0.6", linewidth=1, zorder=0)
        for group, label, color, ls in GROUPS:
            rs = sorted((r for r in rows if r["group"] == group), key=lambda r: int(r["n_bc"]))
            x = np.array([int(r["n_bc"]) for r in rs])
            y = np.array([float(r[key]) for r in rs])
            ax.plot(x, y, color=color, linestyle=ls, linewidth=2, marker="o", markersize=5, label=label)
            if f"{key}_se" in rs[0]:
                se = np.array([float(r[f"{key}_se"]) for r in rs])
                ax.fill_between(x, y - se, y + se, color=color, alpha=0.2, linewidth=0)
        if key.startswith("sd_"):
            ax.axhline(1, color="gray", linestyle=":", linewidth=1.5)
        ax.set_xlabel("Number of BCs")
        ax.set_ylabel(ylabel)
        ax.set_xticks(N_BCS)
        ax.spines["right"].set_visible(False)
        ax.spines["top"].set_visible(False)
        panel_label(ax, f"({letter})")

    axes[0, 0].legend(frameon=False, fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT, format="pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()
