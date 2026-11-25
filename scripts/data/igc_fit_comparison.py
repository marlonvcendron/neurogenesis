import matplotlib.pyplot as plt
import numpy as np
from brian2 import Network, SpikeMonitor, StateMonitor, defaultclock, ms, mV, pA

from models.cells.igc import create_igc
from params.cells import cell_params
from utils.plot_styles import apply_paper_style, cell_colors, fig_size, panel_label

apply_paper_style()

# Current steps and target spike counts in 500 ms, from Esposito et al. (2005), used to fit the iGC parameters
CURRENTS = [20, 40, 60, 80]
TARGET_SPIKES = [1, 5, 10, 16]
PRE, STEP, POST = 100, 500, 100  # ms


# Simulates one model iGC per current step, built and integrated as in the network
def simulate():
    defaultclock.dt = 0.1 * ms
    group = create_igc(N=len(CURRENTS))

    spikes = SpikeMonitor(group)
    trace = StateMonitor(group, "Vm", record=True)
    net = Network(group, spikes, trace)
    net.run(PRE * ms)
    group.I_ext = np.array(CURRENTS) * pA
    net.run(STEP * ms)
    group.I_ext = 0 * pA
    net.run(POST * ms)

    t = trace.t / ms
    times = [np.array(spikes.spike_trains()[i] / ms) for i in range(len(CURRENTS))]
    counts = [int(np.sum((ts >= PRE) & (ts < PRE + STEP))) for ts in times]
    # Spikes are drawn at the peak value, since the reset happens within the same time step
    v = trace.Vm / mV
    for i, ts in enumerate(times):
        v[i, np.searchsorted(t, ts)] = cell_params["igc"]["Vpeak"] / mV
    return t, v, times, counts


def main():
    t, v, times, counts = simulate()
    for current, target, count, ts in zip(CURRENTS, TARGET_SPIKES, counts, times):
        first = ts[0] - PRE if len(ts) else float("nan")
        print(
            f"{current} pA: model {count} spikes (target {target}), first spike {first:.0f} ms after onset"
        )

    fig = plt.figure(figsize=fig_size(0.8, aspect=0.5), dpi=300)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.6, 1], wspace=0.35)

    inner = gs[0].subgridspec(len(CURRENTS), 1, hspace=0.15)
    for i, current in enumerate(CURRENTS):
        ax = fig.add_subplot(inner[i])
        ax.plot(t - PRE, v[i], color=cell_colors["igc"], linewidth=1)
        ax.axvspan(0, STEP, color="0.92", zorder=0)
        ax.text(
            1.0, 0.85, f"{current} pA", transform=ax.transAxes, ha="right", va="top"
        )
        ax.set_xlim(-PRE, STEP + POST)
        ax.set_yticks([-60, 0, 60])
        ax.spines["right"].set_visible(False)
        ax.spines["top"].set_visible(False)
        if i == 0:
            panel_label(ax, "(a)")
        if i < len(CURRENTS) - 1:
            ax.set_xticklabels([])
        else:
            ax.set_xlabel("Time from step onset (ms)")
        if i == len(CURRENTS) // 2:
            ax.set_ylabel("Membrane potential (mV)", y=1.1)

    ax = fig.add_subplot(gs[1])
    ax.plot(
        CURRENTS,
        TARGET_SPIKES,
        color=cell_colors["control"],
        linestyle="--",
        marker="s",
        markersize=6,
        label="Espósito et al. (2005)",
    )
    ax.plot(
        CURRENTS,
        counts,
        color=cell_colors["igc"],
        marker="o",
        markersize=6,
        label="Model iGC",
    )
    ax.set_xticks(CURRENTS)
    ax.set_xlabel("Injected current (pA)")
    ax.set_ylabel("Spikes in 500 ms")
    ax.spines["right"].set_visible(False)
    ax.spines["top"].set_visible(False)
    ax.legend(frameon=False, loc="upper left")
    panel_label(ax, "(b)")

    fig.savefig(
        "figures/plots/igc_fit_comparison.pdf", format="pdf", bbox_inches="tight"
    )
    plt.close(fig)


if __name__ == "__main__":
    main()
