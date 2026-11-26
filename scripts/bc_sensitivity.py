import argparse
import csv
import os
import subprocess
import sys

N_BCS = [40, 60, 80]
GROUPS = ["control", "0.1", "0.5", "1.0"]
TRIALS = 5
RUN_ROOT = "bc_sensitivity"
OUT_CSV = os.path.join("reports", "bc_sensitivity", "summary.csv")


def _prefix(n_bc):
    return f"{RUN_ROOT}/bc_{n_bc}"


def _group_dirname(group):
    return "control_ca3" if group == "control" else f"neurogenesis_{group}_ca3"


def run():
    log_dir = os.path.join("res", RUN_ROOT, "logs")
    os.makedirs(log_dir, exist_ok=True)
    for n_bc in N_BCS:
        for group in GROUPS:
            if os.path.isdir(
                os.path.join(
                    "res",
                    _prefix(n_bc),
                    f"{_group_dirname(group)}_trial_{TRIALS - 1}_pattern_9",
                )
            ):
                continue
            cmd = [
                sys.executable,
                "-m",
                "main",
                "--trials",
                str(TRIALS),
                "--prefix",
                _prefix(n_bc),
                "--n-bc",
                str(n_bc),
                "--skip-conn",
            ]
            cmd += (
                ["--no-neurogenesis"] if group == "control" else [f"--igc-conn={group}"]
            )
            with open(os.path.join(log_dir, f"bc_{n_bc}_{group}.log"), "w") as f:
                rc = subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT)
            print(f"n_bc={n_bc} {group}: exit {rc}", flush=True)


def analyse():
    sys.argv = sys.argv[:1]
    import numpy as np
    from scipy.stats import spearmanr

    from utils.data import load_pattern_data
    from utils.patterns import activation_degree, pattern_separation_degree

    rows = []
    for n_bc in N_BCS:
        data = load_pattern_data(_prefix(n_bc))
        per_set = {name: ([], []) for name in ["mgc", "gc", "pca3"]}
        for group in GROUPS:
            trials = data[_group_dirname(group)]
            level = 0.0 if group == "control" else float(group)
            row = {"n_bc": n_bc, "group": group}
            row["act_mgc"] = 100 * np.mean(
                [
                    activation_degree(p["mgc_pattern"])
                    for t in trials
                    for p in t["patterns"]
                ]
            )
            for name in per_set:
                key = f"{name}_pattern"
                sets = [
                    np.mean(
                        [
                            pattern_separation_degree(
                                t["original_pattern"]["pp_pattern"],
                                p["pp_pattern"],
                                t["original_pattern"][key],
                                p[key],
                            )
                            for p in t["patterns"][:-1]
                        ]
                    )
                    for t in trials
                ]
                row[f"sd_{name}"] = np.mean(sets)
                row[f"sd_{name}_se"] = np.std(sets, ddof=1) / np.sqrt(len(sets))
                per_set[name][0].extend([level] * len(sets))
                per_set[name][1].extend(sets)
            rows.append(row)
        for name, (x, y) in per_set.items():
            rho, p = spearmanr(x, y)
            print(f"n_bc={n_bc} {name:4s} rho={rho:+.2f} p={p:.3g}")

    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    with open(OUT_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(
            {k: f"{v:.4g}" if isinstance(v, float) else v for k, v in r.items()}
            for r in rows
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["run", "analyse"])
    run() if p.parse_args().cmd == "run" else analyse()
