"""a4_rank_v16.py (manuscript v16, Table 11): ranking-region metrics on E2(0) from time_masks.npz,
with the adapter-minus-baseline difference formed only on seeds that have stored scores for both methods.
Usage: python a4_rank_v16.py <results_rescored.csv> [out_dir] [seeds e.g. 0,1,2,3,4]"""
import sys, glob, os, hashlib, json
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve

RES = sys.argv[1]
OUT = sys.argv[2] if len(sys.argv) > 2 else "results_a4_new"
SEEDS = [int(x) for x in (sys.argv[3].split(",") if len(sys.argv) > 3 else ["0","1","2"])]
METHODS = ["source_only", "adapter_latent"]
KEYS = ["AUROC", "pAUROC", "R-precision", "recall@1%FAR", "AUPR"]

def lhash(y):
    y = np.ascontiguousarray(np.asarray(y).astype(np.int8))
    return "%d_%s" % (len(y), hashlib.blake2b(y.tobytes(), digest_size=12).hexdigest())

def dilate(mask, radius):
    if radius <= 0 or not mask.any(): return mask.copy()
    n = mask.size; diff = np.zeros(n+1, np.int32); idx = np.flatnonzero(mask)
    np.add.at(diff, np.maximum(idx-radius, 0), 1)
    np.add.at(diff, np.minimum(idx+radius+1, n), -1)
    return np.cumsum(diff[:-1]) > 0

def pauroc(y, s, mx=0.1):
    fpr, tpr, _ = roc_curve(y, s); stop = np.searchsorted(fpr, mx, "right")
    if stop < 2: return np.nan
    x, t = fpr[:stop], tpr[:stop]
    if x[-1] < mx: t = np.append(t, np.interp(mx, fpr, tpr)); x = np.append(x, mx)
    a = np.trapezoid(t, x) if hasattr(np, "trapezoid") else np.trapz(t, x)
    return 0.5*(1+(a-0.5*mx*mx)/(mx-0.5*mx*mx))

def mets(y, s):
    if len(np.unique(y)) < 2: return None
    k = int(y.sum()); thr = np.quantile(s[y == 0], 0.99)
    return {"AUROC": roc_auc_score(y, s), "pAUROC": pauroc(y, s),
            "R-precision": float(y[np.argsort(-s)[:k]].mean()),
            "recall@1%FAR": float((s[y == 1] >= thr).mean()),
            "AUPR": average_precision_score(y, s)}

r = pd.read_csv(RES, low_memory=False)
if "stage" in r: r = r[r["stage"].astype(str) == "S1"]
if "contam" in r: r = r[pd.to_numeric(r["contam"], errors="coerce") == 0]
r = r[r["method"].isin(METHODS) & pd.to_numeric(r["seed"], errors="coerce").isin(SEEDS)]
r = r[["pair","method","seed","auroc","n_eval_windows"]].dropna().drop_duplicates()
r["_k"] = list(zip(r["n_eval_windows"].round(0), r["auroc"].round(12)))
lut = r.drop_duplicates("_k").set_index("_k")
print("[lut] rows=%d pairs=%d seeds=%s" % (len(r), r.pair.nunique(), sorted(r.seed.unique())))

z = np.load("time_masks.npz", allow_pickle=True)
removed = {k.split("|")[0]: z[k].astype(bool) for k in z.files if k.endswith("|g=0")}   # E2(0) = E1 with the span criterion
print("[time masks, g = 0] %d targets" % len(removed))

files = [f for d in glob.glob("jobs_out/final/*/scores_dump") for f in sorted(glob.glob(os.path.join(d, "*.npz")))]
print("[dump] %d" % len(files))
rows, mt, nm, nk, ne = [], [], 0, 0, 0
for f in files:
    try:
        z = np.load(f, allow_pickle=True)
        y = np.asarray(z["y"]).astype(int); s = np.asarray(z["s"]).astype(float); pair = str(z["pair"])
    except Exception: continue
    if len(np.unique(y)) < 2: continue
    au = float(roc_auc_score(y, s)); key = (round(float(y.size), 0), round(au, 12))
    if key not in lut.index: nm += 1; continue
    row = lut.loc[[key]].iloc[0]
    rm = removed.get(lhash(y))
    if rm is None or rm.size != y.size: nk += 1; continue
    keep = ~rm
    m = mets(y[keep], s[keep])
    if m is None: ne += 1; continue
    m.update(pair=pair, method=row["method"], seed=int(row["seed"]),
             n_eval=int(y.size), n_keep=int(keep.sum()))
    rows.append(m)
    mt.append({"file": os.path.basename(f), "pair": pair, "method": row["method"],
               "seed": int(row["seed"]), "auroc_all": au, "n_eval": int(y.size),
               "n_keep_temporal": int(keep.sum())})
print("[match] ok=%d no_result=%d no_mask=%d not_evaluable=%d" % (len(rows), nm, nk, ne))
if not rows: sys.exit("no matched dumps")

os.makedirs(OUT, exist_ok=True)
df = pd.DataFrame(rows).drop_duplicates(subset=["pair","method","seed"])
df.to_csv(os.path.join(OUT, "a4_cells.csv"), index=False)
# v16: keep only (pair, seed) with stored scores for both methods, so each difference is formed on the same seeds
both = df.groupby(["pair","seed"]).method.nunique()
df = df.set_index(["pair","seed"]).loc[both[both == 2].index].reset_index()
print("[common seeds] cells kept: %d" % len(df))
pd.DataFrame(mt).to_csv(os.path.join(OUT, "a4_matched.csv"), index=False)
cov = df.pivot_table(index="pair", columns="method", values="seed", aggfunc="count")
print("\n[coverage]"); print(cov.fillna(0).astype(int).to_string())
print("\npairs with both methods: %d" % len(cov.dropna()))
per = df.groupby(["pair","method"], as_index=False)[KEYS].mean()
per["n_seed"] = df.groupby(["pair","method"])["seed"].nunique().values
per.to_csv(os.path.join(OUT, "a4_per_pair.csv"), index=False)
piv = per.pivot_table(index="pair", columns="method", values=KEYS)
lines = ["| metric | n pair | mean diff | median | win/loss | Wilcoxon p |", "| --- | --- | --- | --- | --- | --- |"]
summ = []
for k in KEYS:
    try: v = (piv[(k,"adapter_latent")] - piv[(k,"source_only")]).dropna().values
    except KeyError: continue
    if len(v) < 3: continue
    p = wilcoxon(v).pvalue if np.any(v != 0) else np.nan
    summ.append({"metric": k, "n": len(v), "mean": v.mean(), "median": float(np.median(v)),
                 "win": int((v > 1e-4).sum()), "loss": int((v < -1e-4).sum()), "p": p})
    lines.append("| %s | %d | %+.4f | %+.4f | %d/%d | %.3f |" % (k, len(v), v.mean(),
                 np.median(v), (v > 1e-4).sum(), (v < -1e-4).sum(), p))
pd.DataFrame(summ).to_csv(os.path.join(OUT, "a4_summary.csv"), index=False)
md = "\n".join(lines)
open(os.path.join(OUT, "a4_summary.md"), "w", encoding="utf-8").write(
    "# ranking region (adapter_latent - source_only, E2(g))\n\n" + md + "\n")
print("\n" + md); print("\nsaved: " + os.path.abspath(OUT))
