#!/usr/bin/env python3
"""s5_rescore_v16.py (manuscript v16, Table 13).

final_36_rescore_timeidx.py rescores the score dumps of the cross-domain runs, whose dumps carry
the method/seed/contamination keys. The dumps of the external reference methods (stage S5, TranAD
and USAD) store only (y, s, pair), so they are matched here to their rows in results.csv by the
full-set AUROC, which is identical bit for bit (a dump without a unique match is reported and skipped).
Each matched dump is then scored on E1 and E2(g) with the masks of time_masks.npz.

Only SMAP_G-6toE-1 (named MSL_G-6toE-1 in the result files) has removed windows among the eight
pairs of Table 13; on the other seven E1 = E2(0) = E0.

Run from work/ (python run.py s5_rescore_v16.py):
    --dumps   jobs_out/final/S5_baseline/scores_dump      (default)
    --results jobs_out/final/S5_baseline/results.csv      (default)
    --out     s5_rescored_v16.csv                          (default)
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import os

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def labels_hash(y) -> str:
    y = np.ascontiguousarray(np.asarray(y).astype(np.int8))
    return f"{len(y)}_{hashlib.blake2b(y.tobytes(), digest_size=12).hexdigest()}"


def auc(y, s):
    y = np.asarray(y).astype(int)
    if y.sum() == 0 or (1 - y).sum() == 0:
        return np.nan
    return float(roc_auc_score(y, np.asarray(s, dtype=float)))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dumps", default="jobs_out/final/S5_baseline/scores_dump")
    ap.add_argument("--results", default="jobs_out/final/S5_baseline/results.csv")
    ap.add_argument("--masks", default="time_masks.npz")
    ap.add_argument("--out", default="s5_rescored_v16.csv")
    a = ap.parse_args()

    z = np.load(a.masks, allow_pickle=True)          # True = removed
    rows = pd.read_csv(a.results)
    out = []
    for f in sorted(glob.glob(os.path.join(a.dumps, "*.npz"))):
        d = np.load(f, allow_pickle=True)
        y, s, pair = d["y"].astype(np.int8), d["s"], str(d["pair"])
        h = labels_hash(y)
        if f"{h}|g=0" not in z.files:
            continue                                   # target without a stored mask: E2 = E0
        e0 = auc(y, s)
        cand = rows[(rows.pair == pair) & np.isclose(rows.auroc, e0, rtol=0, atol=1e-9)]
        if len(cand) != 1:
            print(f"[skip] {os.path.basename(f)}: {len(cand)} matching rows")
            continue
        r = cand.iloc[0]
        rec = dict(stage=r.stage, pair=pair, seed=int(r.seed), method=r.method, contam=r.contam,
                   dump=os.path.basename(f), auroc=e0)
        ex = z[f"{h}|exact"].astype(bool)
        rec["auroc_nopool_exact"] = auc(y[~ex], s[~ex])
        rec["frac_removed_exact"] = ex.mean()
        for g, tag in [(0, ""), (100, "_g2L"), (400, "_g5L")]:
            k = f"{h}|g={g}"
            if k in z.files:
                m = z[k].astype(bool)
                rec[f"auroc_nopool_temporal{tag}"] = auc(y[~m], s[~m])
                rec[f"frac_removed_temporal{tag}"] = m.mean()
        out.append(rec)
    res = pd.DataFrame(out)
    res.to_csv(a.out, index=False)
    print(f"[ok] {len(res)} dumps rescored -> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
