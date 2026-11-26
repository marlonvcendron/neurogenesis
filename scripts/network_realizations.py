import csv
import os
import sys

sys.argv = sys.argv[:1]  # project modules parse sys.argv at import time

import numpy as np
from scipy.stats import wilcoxon

from utils.data import load_pattern_data
from utils.patterns import activation_degree, pattern_separation_degree

ROOT = os.environ.get("ROOT", "network_realizations")
CONDITIONS = os.environ.get("CONDITIONS", "control 0.5 1.0").split()
TRIALS = int(os.environ.get("TRIALS", "2"))
REFERENCE = "june_final"
OUT_DIR = os.path.join("reports", ROOT)
METRICS = ["act_mgc", "sd_mgc", "sd_gc", "sd_pca3"]


def group_name(cond):
    return "control_ca3" if cond == "control" else f"neurogenesis_{cond}_ca3"


def metrics(trials):
    out = {
        "act_mgc": 100
        * np.mean(
            [
                activation_degree(p["mgc_pattern"])
                for t in trials
                for p in t["patterns"][:-1]
            ]
        )
    }
    for pop in ["mgc", "gc", "pca3"]:
        key = f"{pop}_pattern"
        out[f"sd_{pop}"] = np.mean(
            [
                pattern_separation_degree(
                    t["original_pattern"]["pp_pattern"],
                    p["pp_pattern"],
                    t["original_pattern"][key],
                    p[key],
                )
                for t in trials
                for p in t["patterns"][:-1]
            ]
        )
    return out


def complete(trials):
    return len(trials) == TRIALS and all(len(t["patterns"]) == 10 for t in trials)


def main():
    rows = []
    seeds = sorted(
        int(d.split("_")[1])
        for d in os.listdir(os.path.join("res", ROOT))
        if d.startswith("seed_")
    )
    for seed in seeds:
        data = load_pattern_data(f"{ROOT}/seed_{seed}")
        groups = [data.get(group_name(c), []) for c in CONDITIONS]
        if not all(complete(g) for g in groups):
            print(f"seed {seed}: incomplete, skipped")
            continue
        for cond, trials in zip(CONDITIONS, groups):
            rows.append({"seed": seed, "condition": cond, **metrics(trials)})

    ref = load_pattern_data(REFERENCE)
    for cond in CONDITIONS:
        trials = [t for t in ref[group_name(cond)] if t["trial"] < TRIALS]
        rows.append({"seed": "main", "condition": cond, **metrics(trials)})

    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, "per_network.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(
            {k: f"{v:.5g}" if isinstance(v, float) else v for k, v in r.items()}
            for r in rows
        )

    real = [r for r in rows if r["seed"] != "main"]
    n = len(real) // len(CONDITIONS)
    stats = []
    for m in METRICS:
        base = np.array([r[m] for r in real if r["condition"] == "control"])
        for cond in CONDITIONS:
            vals = np.array([r[m] for r in real if r["condition"] == cond])
            row = {
                "metric": m,
                "condition": cond,
                "n": n,
                "mean": vals.mean(),
                "sd": vals.std(ddof=1),
                "cv_pct": 100 * vals.std(ddof=1) / vals.mean(),
            }
            if cond != "control":
                diff = vals - base
                row.update(
                    {
                        "change_pct": 100 * (vals.mean() / base.mean() - 1),
                        "n_up": int(np.sum(diff > 0)),
                        "n_down": int(np.sum(diff < 0)),
                        "p_wilcoxon": wilcoxon(vals, base).pvalue,
                    }
                )
            stats.append(row)
            print(
                " ".join(
                    f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}"
                    for k, v in row.items()
                )
            )

    with open(os.path.join(OUT_DIR, "stats.csv"), "w", newline="") as f:
        fields = [
            "metric",
            "condition",
            "n",
            "mean",
            "sd",
            "cv_pct",
            "change_pct",
            "n_up",
            "n_down",
            "p_wilcoxon",
        ]
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(
            {k: f"{v:.4g}" if isinstance(v, float) else v for k, v in r.items()}
            for r in stats
        )


if __name__ == "__main__":
    main()
