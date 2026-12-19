"""two_level_bootstrap.py - two-level bootstrap of the mean adaptation gain (Section 4.3).

Resamples pairs with replacement and, within each drawn pair, its valid seeds with replacement; the statistic is the
mean over drawn pairs of the seed-mean gain (E2(0), method - no adaptation, 14 pairs, S1 run folders).
Fixed random state, 10,000 resamples.

    python run.py two_level_bootstrap.py            # -> two_level_bootstrap.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import verify_paper_numbers as v  # noqa: E402  (same loaders and aggregation rules as the paper)

B = 10_000
SEED = 0


def main():
    a = pd.read_csv("results_rescored_v16.csv", low_memory=False)
    S1 = v.stage(a, "S1", v.S1SRC)
    S1 = S1.assign(x=v.metric(S1, "auroc_nopool_temporal"))
    c = S1.pivot_table(index=["pair", "seed"], columns="method", values="x")
    g = c.sub(c["source_only"], axis=0)
    rows = []
    for m in ("adapter_latent", "full_ft"):
        cells = [grp[m].dropna().to_numpy() for _, grp in g.groupby(level=0)]
        rng = np.random.default_rng(SEED)
        stat = np.empty(B)
        for b in range(B):
            pick = rng.integers(0, len(cells), len(cells))
            stat[b] = np.mean([rng.choice(cells[k], len(cells[k])).mean() for k in pick])
        lo, hi = np.percentile(stat, [2.5, 97.5])
        rows.append(dict(method=m, n_pairs=len(cells), B=B, seed=SEED, ci_lo=lo, ci_hi=hi))
    out = pd.DataFrame(rows)
    out.to_csv("two_level_bootstrap.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
