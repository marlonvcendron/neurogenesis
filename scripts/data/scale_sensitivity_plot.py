import csv

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from utils.plot_styles import apply_paper_style, cell_colors, fig_size, panel_label

CSV = "reports/scale_sensitivity/summary.csv"
OUT = "figures/plots/scale_sensitivity.pdf"

cmap = LinearSegmentedColormap.from_list(
    "neuro_cmap", [cell_colors["igc"], cell_colors["mgc"]]
)
GROUPS = [
    ("control", "Control", cell_colors["control"], "--"),
    ("0.1", "iGC 10%", cmap(0.0), "-"),
    ("0.5", "iGC 50%", cmap(4 / 9), "-"),
    ("1.0", "iGC 100%", cmap(1.0), "-"),
]

PANELS = [
    ("sd_mgc", "mGC pattern separation ($\\mathcal{S}_D$)", True),
    ("act_mgc", "mGC activation (%)", False),
    ("sd_pca3", "pCA3 pattern separation ($\\mathcal{S}_D$)", False),
    ("med_igc", "Median iGC firing rate (Hz)", False),
]


def load():
    with open(CSV) as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k, v in r.items():
            if k != "group":
                r[k] = float(v)
    return rows


def main():
    apply_paper_style()
    rows = load()

    fig, axes = plt.subplots(2, 2, figsize=fig_size(0.7, aspect=0.8), dpi=300)
    for ax, (key, ylabel, log), letter in zip(axes.flat, PANELS, "abcd"):
        ax.axvspan(9, 11, color="0.9", zorder=0)
        ax.axvline(10, color="0.6", linewidth=1, zorder=0)
        for group, label, color, ls in GROUPS:
            if key == "med_igc" and group == "control":
                continue
            rs = sorted(
                (r for r in rows if r["group"] == group), key=lambda r: r["scale"]
            )
            x = np.array([r["scale"] for r in rs])
            y = np.array([r[key] for r in rs])
            ax.plot(
                x,
                y,
                color=color,
                linestyle=ls,
                linewidth=2,
                marker="o",
                markersize=5,
                label=label,
            )
            se_key = f"{key}_se"
            if se_key in rs[0]:
                se = np.array([r[se_key] for r in rs])
                ax.fill_between(x, y - se, y + se, color=color, alpha=0.2, linewidth=0)
        if key.startswith("sd_"):
            ax.axhline(1, color="gray", linestyle=":", linewidth=1.5)
        if log:
            ax.set_yscale("log")
        ax.set_xlabel("Synaptic scaling factor $s$")
        ax.set_ylabel(ylabel)
        ax.set_xlim(4.5, 20.5)
        ax.set_xticks([5, 7.5, 10, 15, 20], ["5", "7.5", "10", "15", "20"])
        ax.spines["right"].set_visible(False)
        ax.spines["top"].set_visible(False)
        panel_label(ax, letter)

    axes[0, 0].legend(frameon=False, fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT, format="pdf", bbox_inches="tight")
    fig.savefig(OUT.replace(".pdf", ".png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()
