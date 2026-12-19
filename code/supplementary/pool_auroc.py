"""AUROC under actual-pool masks vs candidate masks, from stored window-level scores.

S2 (contamination, seeds 0-2, rho 0..40%): Boiler x6 + MSL_G-6toE-1  -> slopes
S1 (rho = 0, seeds 0-4 where dumps exist): Boiler x6 + MSL_G-6toE-1   -> adaptation gains
Dumps carry (y, s, pair) only; each dump is matched to its result row by AUROC on the full set.
"""
import glob
from pathlib import Path
import os
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
WORK = Path(os.environ.get("AD_WORK", ROOT / "work"))
FIN = WORK / "jobs_out/final"          # needs the per-window score dumps (scores_dump/*.npz), not in the repository
OUT = WORK / "supplementary_checks"   # masks_<pair>.npz from pool_verify.py; outputs written here
PAIRS = ["Boiler_1to2", "Boiler_1to3", "Boiler_2to1", "Boiler_2to3", "Boiler_3to1", "Boiler_3to2", "MSL_G-6toE-1"]
M = {p: dict(np.load(OUT / f"masks_{p}.npz")) for p in PAIRS}


def auc(y, s):
    if y.sum() == 0 or y.sum() == len(y) or not np.isfinite(s).all():
        return np.nan
    return float(roc_auc_score(y, s))


def load(stage_dirs):
    res = pd.concat([pd.read_csv(FIN / d / "results.csv") for d in stage_dirs if (FIN / d / "results.csv").exists()],
                    ignore_index=True)
    res = res[res.pair.isin(PAIRS)]
    if "stage" in res: res = res[res.stage.isin(["S1", "S2"])]
    cells = []
    for d in stage_dirs:
        for f in sorted(glob.glob(str(FIN / d / "scores_dump" / "*.npz"))):
            z = np.load(f, allow_pickle=True); pair = str(z["pair"])
            if pair not in PAIRS: continue
            y = z["y"].astype(int); s = z["s"].astype(float); a0 = auc(y, s)
            cand = res[(res.pair == pair) & ((res.auroc - a0).abs() < 1e-9)]
            if len(cand) == 0: continue
            r = cand.iloc[0]
            cells.append(dict(pair=pair, seed=int(r.seed), method=r.method, contam=float(r.contam), y=y, s=s, a0=a0))
    return cells


def score(cells, tag):
    rows = []
    seen = set()
    for c in cells:
        key = (c["pair"], c["seed"], c["method"], c["contam"])
        if key in seen: continue
        seen.add(key)
        mk = M[c["pair"]]; y, s = c["y"], c["s"]
        rk = f"r{int(round(c['contam'] * 100))}_s{c['seed']}"
        act = mk.get(rk)
        rec = dict(stage=tag, pair=c["pair"], seed=c["seed"], method=c["method"], contam=c["contam"],
                   E0=c["a0"], E2_cand=auc(y[~mk["cand"]], s[~mk["cand"]]),
                   E2_union=auc(y[~mk["union"]], s[~mk["union"]]),
                   E2_act=auc(y[~act], s[~act]) if act is not None else np.nan,
                   E2_act0=auc(y[~mk["r0_s0"]], s[~mk["r0_s0"]]))
        rows.append(rec)
    return pd.DataFrame(rows)


s2 = score(load(["S2_dump_main", "BOILER6_S2", "MSL_S2"]), "S2")
s1 = score(load(["S1_main", "BOILER6_S1", "MSL_S1"]), "S1")
s2.to_csv(OUT / "auroc_S2_masks.csv", index=False); s1.to_csv(OUT / "auroc_S1_masks.csv", index=False)
print("S2 cells", len(s2), s2.groupby(["pair", "method"]).size().unstack().to_string())
print("S1 cells", len(s1), s1.groupby(["pair", "method"]).seed.nunique().unstack().to_string())

# ---- contamination slopes (rho 0 -> 20 %), Boiler 6 pairs, mean over seeds then pairs
B6 = [p for p in PAIRS if p.startswith("Boiler")]
def slopes(df, cols, lo=0.0, hi=0.2, pairs=B6):
    out = []
    for m in ["adapter_latent", "adapter_isca", "full_ft"]:
        for col in cols:
            g = df[(df.method == m) & df.pair.isin(pairs)].groupby(["pair", "contam"])[col].mean().unstack()
            if lo not in g or hi not in g: continue
            d = (g[hi] - g[lo]).dropna()
            out.append(dict(method=m, mask=col, rho=f"{lo:g}->{hi:g}", n_pairs=len(d), mean=d.mean(), min=d.min(), max=d.max()))
    return pd.DataFrame(out)

cols = ["E0", "E2_cand", "E2_act", "E2_union"]
sl = pd.concat([slopes(s2, cols, 0.0, 0.2), slopes(s2, cols, 0.05, 0.4), slopes(s2, cols, 0.0, 0.4)])
sl.to_csv(OUT / "slopes_masks.csv", index=False)
print(sl.round(4).to_string(index=False))

# ---- adaptation gain at rho = 0 (S1 seeds available) under cand vs actual (rho=0 pool = all clean windows)
def gains(df, col):
    piv = df[df.contam == 0.0].groupby(["pair", "method"])[col].mean().unstack()
    out = {}
    for m in ["adapter_latent", "full_ft"]:
        if m in piv: out[m] = (piv[m] - piv["source_only"]).rename(col)
    return out
g_rows = []
for col in ["E2_cand", "E2_act0", "E0"]:
    for m, ser in gains(s1, col).items():
        for p, v in ser.items(): g_rows.append(dict(mask=col, method=m, pair=p, gain=v))
G = pd.DataFrame(g_rows)
G.to_csv(OUT / "gains_rho0_masks.csv", index=False)
print(G.pivot_table(index=["method", "pair"], columns="mask", values="gain").round(4).to_string())
print(G.groupby(["method", "mask"]).gain.agg(["mean", "median", "min", "max", "count"]).round(4).to_string())
