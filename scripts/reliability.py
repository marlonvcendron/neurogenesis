import csv
import itertools
import os
import sys

sys.argv = sys.argv[:1]

import numpy as np
from scipy.stats import wilcoxon

from utils.data import load_pattern_data
from utils.patterns import correlation_degree

ROOT = os.environ.get("ROOT", "reliability")
CONDITIONS = ["control", "0.2", "0.4", "0.5", "0.6", "0.8", "1.0"]
POPS = ["mgc", "pca3"]
OUT = os.path.join("reports", ROOT, "stats.csv")


def group_name(cond):
    return "control_ca3" if cond == "control" else f"neurogenesis_{cond}_ca3"


def main():
    seeds = sorted(
        d for d in os.listdir(os.path.join("res", ROOT)) if d.startswith("seed_")
    )
    runs = [load_pattern_data(f"{ROOT}/{s}") for s in seeds]
    stats = []
    for pop in POPS:
        key = f"{pop}_pattern"
        per_cond = {}
        for cond in CONDITIONS:
            # outputs[repeat][pattern], patterns sorted by input similarity, the original last
            outputs = [
                [p[key] for p in r[group_name(cond)][0]["patterns"]] for r in runs
            ]
            assert all(len(o) == 10 for o in outputs)
            same = np.array(
                [
                    np.mean(
                        [
                            correlation_degree(a[k], b[k])
                            for a, b in itertools.combinations(outputs, 2)
                        ]
                    )
                    for k in range(10)
                ]
            )
            diff = np.array(
                [
                    np.mean([correlation_degree(o[-1], o[k]) for o in outputs])
                    for k in range(9)
                ]
            )
            pairs = list(itertools.permutations(range(len(outputs)), 2))
            cross = np.array(
                [
                    np.mean(
                        [
                            correlation_degree(outputs[a][-1], outputs[b][k])
                            for a, b in pairs
                        ]
                    )
                    for k in range(9)
                ]
            )
            norm = cross / np.sqrt(same[-1] * same[:9])
            act = 100 * np.mean([x.mean() for o in outputs for x in o])
            per_cond[cond] = (same, norm)
            row = {
                "pop": pop,
                "condition": cond,
                "repeats": len(runs),
                "act_pct": act,
                "r_same": same.mean(),
                "r_diff": diff.mean(),
                "r_cross": cross.mean(),
                "r_norm": norm.mean(),
                "r_norm_by_similarity": " ".join(f"{x:.2f}" for x in norm),
            }
            if cond != "control":
                same_c, norm_c = per_cond["control"]
                row.update(
                    {
                        "p_r_same": wilcoxon(same, same_c).pvalue,
                        "p_r_norm": wilcoxon(norm, norm_c).pvalue,
                    }
                )
            stats.append(row)
            print(
                " ".join(
                    f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}"
                    for k, v in row.items()
                )
            )

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    fields = [
        "pop",
        "condition",
        "repeats",
        "act_pct",
        "r_same",
        "r_diff",
        "r_cross",
        "r_norm",
        "p_r_same",
        "p_r_norm",
        "r_norm_by_similarity",
    ]
    with open(OUT, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(
            {k: f"{v:.4g}" if isinstance(v, float) else v for k, v in r.items()}
            for r in stats
        )


if __name__ == "__main__":
    main()
