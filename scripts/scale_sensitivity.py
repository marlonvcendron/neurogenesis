import argparse
import csv
import os
import subprocess
import sys

DEFAULT_SCALES = [10, 9, 11, 9.5, 10.5, 7.5, 15, 5, 20]
DEFAULT_GROUPS = ["control", "0.1", "0.5", "1.0"]
RUN_ROOT = "scale_sensitivity"
N_PATTERNS = 10
CELL_TYPES = ["mgc", "igc", "mc", "bc", "hipp", "pca3", "ica3"]
OUT_CSV = os.path.join("reports", "scale_sensitivity", "summary.csv")
STATS_CSV = os.path.join("reports", "scale_sensitivity", "stats.csv")


def _parse():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["run", "analyse"])
    p.add_argument("--scales", type=float, nargs="+", default=DEFAULT_SCALES)
    p.add_argument("--groups", type=str, nargs="+", default=DEFAULT_GROUPS)
    p.add_argument("--trials", type=int, default=5)
    return p.parse_args()


def _prefix(scale):
    return f"{RUN_ROOT}/s_{scale:g}"


def _group_dirname(group):
    return "control_ca3" if group == "control" else f"neurogenesis_{group}_ca3"


def _is_complete(scale, group, trials):
    run_dir = os.path.join("res", _prefix(scale))
    name = _group_dirname(group)
    return all(
        os.path.exists(
            os.path.join(run_dir, f"{name}_trial_{t}_pattern_{p}", "patterns.h5")
        )
        for t in range(trials)
        for p in range(N_PATTERNS)
    )


def run(scales, groups, trials):
    log_dir = os.path.join("res", RUN_ROOT, "logs")
    os.makedirs(log_dir, exist_ok=True)
    for scale in scales:
        for group in groups:
            if _is_complete(scale, group, trials):
                continue
            cmd = [
                sys.executable,
                "-m",
                "main",
                "--trials",
                str(trials),
                "--prefix",
                _prefix(scale),
                "--tsodyks-scale",
                str(scale),
            ]
            cmd += (
                ["--no-neurogenesis"] if group == "control" else [f"--igc-conn={group}"]
            )
            with open(os.path.join(log_dir, f"s_{scale:g}_{group}.log"), "w") as f:
                rc = subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT)
            print(f"s={scale:g} {group}: exit {rc}", flush=True)


def analyse(scales, groups):
    # Project modules parse sys.argv at import time, so hide this script's arguments from them
    sys.argv = sys.argv[:1]
    import numpy as np
    from scipy.stats import spearmanr

    from utils.data import load_pattern_data
    from utils.patterns import activation_degree, pattern_separation_degree

    def sd_stats(trials, key):
        """Mean and SEM over trials of S_D, plus the number of patterns with a silent output."""
        per_trial, n_bad = [], 0
        for trial in trials:
            orig = trial["original_pattern"]
            vals = []
            for pat in trial["patterns"][:-1]:
                a, b = orig[key], pat[key]
                # A population that never spiked is saved as an empty array: S_D is undefined
                if a.size == 0 or b.size != a.size or not a.any() or not b.any():
                    n_bad += 1
                    continue
                vals.append(
                    pattern_separation_degree(
                        orig["pp_pattern"], pat["pp_pattern"], a, b
                    )
                )
            if vals:
                per_trial.append(np.mean(vals))
        if len(per_trial) < 2:
            return np.nan, np.nan, n_bad, per_trial
        return (
            np.mean(per_trial),
            np.std(per_trial, ddof=1) / np.sqrt(len(per_trial)),
            n_bad,
            per_trial,
        )

    def rate_stats(trials, ct):
        """Median rate of active cells and mean activation (%); empty arrays are silent runs."""
        all_r = [
            p["rates"].get(ct, np.array([])) for t in trials for p in t["patterns"]
        ]
        r = np.concatenate(all_r)
        act = 100 * np.mean(
            [activation_degree(x > 0) if len(x) else 0.0 for x in all_r]
        )
        med = np.median(r[r > 0]) if np.any(r > 0) else 0.0
        return med, act

    rows, stats = [], []
    for scale in scales:
        if not os.path.isdir(os.path.join("res", _prefix(scale))):
            continue
        data = load_pattern_data(_prefix(scale))
        levels = {name: ([], []) for name in ["mgc", "gc", "pca3"]}
        for group in groups:
            trials = data.get(_group_dirname(group))
            if not trials:
                continue
            row = {
                "scale": scale,
                "group": group,
                "igc": 0.0 if group == "control" else float(group),
                "n_trials": len(trials),
            }
            for ct in CELL_TYPES:
                row[f"med_{ct}"], row[f"act_{ct}"] = rate_stats(trials, ct)
            for name in ["mgc", "gc", "pca3"]:
                (
                    row[f"sd_{name}"],
                    row[f"sd_{name}_se"],
                    row[f"sd_{name}_bad"],
                    per_trial,
                ) = sd_stats(trials, f"{name}_pattern")
                levels[name][0].extend([row["igc"]] * len(per_trial))
                levels[name][1].extend(per_trial)
            rows.append(
                {k: f"{v:.4g}" if isinstance(v, float) else v for k, v in row.items()}
            )

        # Spearman correlation of S_D with the EC->iGC level (control = 0), over the per-pattern-set means
        for name, (x, y) in levels.items():
            rho, p = spearmanr(x, y) if len(y) > 2 else (np.nan, np.nan)
            stats.append(
                {
                    "scale": scale,
                    "population": name,
                    "n": len(y),
                    "rho": f"{rho:.3g}",
                    "p": f"{p:.3g}",
                }
            )

    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    with open(OUT_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    with open(STATS_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(stats[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(stats)


if __name__ == "__main__":
    a = _parse()
    if a.cmd == "run":
        run(a.scales, a.groups, a.trials)
    else:
        analyse(a.scales, a.groups)
