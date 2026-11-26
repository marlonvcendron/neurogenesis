import csv
import os
import sys

sys.argv = sys.argv[:1]

import numpy as np
from scipy.stats import wilcoxon

from utils.data import load_pattern_data
from utils.patterns import pattern_separation_degree

RUN = "june_final"
CONTROL = "control_ca3"
GROUPS = ["neurogenesis_0.5_ca3", "neurogenesis_1.0_ca3"]
POPS = ["mgc", "pca3"]
REPEATS = 50
OUT = os.path.join("reports", "activity_matched", "stats.csv")


def thin(pattern, counts, n, method, rng):
    """Keep n of the active cells of a binary pattern: those with the most spikes, or chosen at random."""
    active = np.flatnonzero(pattern)
    if method == "threshold":
        order = np.lexsort(
            (rng.random(len(active)), -counts[active])
        )  # most spikes first, random among ties
        keep = active[order[:n]]
    else:
        keep = rng.choice(active, n, replace=False)
    out = np.zeros_like(pattern)
    out[keep] = 1
    return out


def matched(a, b, pop, method, rng):
    """Thin the more active of two outputs (pattern dicts) to the activity of the other."""
    key = f"{pop}_pattern"
    pa, pb = a[key], b[key]
    na, nb = int(pa.sum()), int(pb.sum())
    if na > nb:
        pa = thin(pa, a["spike_counts"][pop], nb, method, rng)
    elif nb > na:
        pb = thin(pb, b["spike_counts"][pop], na, method, rng)
    return pa, pb


def consistent(p, pop):
    """Whether the saved spike counts agree with the saved binary pattern (not so in a few files of the main results)."""
    return np.array_equal(p[f"{pop}_pattern"] > 0, p["spike_counts"][pop] > 0)


def set_means(control, neuro, pop, method, rng):
    """Per pattern set: mean S_D of control and neurogenesis, raw and activity-matched."""
    key = f"{pop}_pattern"
    repeats = REPEATS if method == "random" else 1
    rows = []
    for tc, tn in zip(control, neuro):
        assert tc["trial"] == tn["trial"]
        oc, on = tc["original_pattern"], tn["original_pattern"]
        o_in = oc["pp_pattern"]
        by_sim = {
            p["in_similarity"]: p for p in tn["patterns"][:-1]
        }  # a pattern may be missing
        raw_c, raw_n, m_c, m_n = [], [], [], []
        for pc in tc["patterns"][:-1]:
            pn = by_sim.get(pc["in_similarity"])
            if pn is None:
                continue
            if method == "threshold" and not all(
                consistent(p, pop) for p in (oc, on, pc, pn)
            ):
                continue
            p_in = pc["pp_pattern"]
            assert np.array_equal(p_in, pn["pp_pattern"])
            raw_c.append(pattern_separation_degree(o_in, p_in, oc[key], pc[key]))
            raw_n.append(pattern_separation_degree(o_in, p_in, on[key], pn[key]))
            sc, sn = [], []
            for _ in range(repeats):
                oc_m, on_m = matched(oc, on, pop, method, rng)
                pc_m, pn_m = matched(pc, pn, pop, method, rng)
                sc.append(pattern_separation_degree(o_in, p_in, oc_m, pc_m))
                sn.append(pattern_separation_degree(o_in, p_in, on_m, pn_m))
            m_c.append(np.mean(sc))
            m_n.append(np.mean(sn))
        if not raw_c:
            continue
        rows.append([np.mean(raw_c), np.mean(raw_n), np.mean(m_c), np.mean(m_n)])
    return np.array(rows)


def main():
    data = load_pattern_data(RUN)
    rng = np.random.default_rng(0)
    stats = []
    for group, pop, method in [
        (g, p, m) for g in GROUPS for p in POPS for m in ["threshold", "random"]
    ]:
        act_c = np.mean(
            [p[f"{pop}_pattern"].mean() for t in data[CONTROL] for p in t["patterns"]]
        )
        act_n = np.mean(
            [p[f"{pop}_pattern"].mean() for t in data[group] for p in t["patterns"]]
        )
        r = set_means(data[CONTROL], data[group], pop, method, rng)
        raw_c, raw_n, m_c, m_n = r.mean(0)
        row = {
            "group": group,
            "pop": pop,
            "method": method,
            "n_sets": len(r),
            "act_control_pct": 100 * act_c,
            "act_neuro_pct": 100 * act_n,
            "sd_control": raw_c,
            "sd_neuro": raw_n,
            "change_pct": 100 * (raw_n / raw_c - 1),
            "p_raw": wilcoxon(r[:, 1], r[:, 0]).pvalue,
            "sd_control_matched": m_c,
            "sd_neuro_matched": m_n,
            "change_matched_pct": 100 * (m_n / m_c - 1),
            "n_up_matched": int(np.sum(r[:, 3] > r[:, 2])),
            "p_matched": wilcoxon(r[:, 3], r[:, 2]).pvalue,
        }
        stats.append(row)
        print(
            " ".join(
                f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}"
                for k, v in row.items()
            )
        )

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(stats[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(
            {k: f"{v:.4g}" if isinstance(v, float) else v for k, v in r.items()}
            for r in stats
        )


if __name__ == "__main__":
    main()
