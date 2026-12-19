"""Independent raw-data audit of the 14 evaluable pairs (own loaders, no project code).
For each target: channels, spacecraft (NASA), anomaly ratio of target-train windows, exact matches between
target-train candidate windows (stride 5) and evaluation windows (stride 1) computed on RAW values,
and whether they share time (constant offset = same time grid)."""
import numpy as np, pandas as pd
import os
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
U = os.environ.get("AD_DATA", str(ROOT / "work/data/benchmark")) + "/"   # public benchmark files (see work/data/README.md)
L, S = 100, 5
la = pd.read_csv(U + "MSL_SMAP/labeled_anomalies.csv")
def boiler(k):
    tr = pd.read_csv(U + f"SASA-pytorch/datasets/Boiler/{k}/train.csv"); te = pd.read_csv(U + f"SASA-pytorch/datasets/Boiler/{k}/test.csv")
    lab = "Abnormal Blow Down"; drop = ["boiler_no", "TIME", lab]
    return (tr.drop(columns=drop).values.astype(np.float32), tr[lab].values.astype(int),
            te.drop(columns=drop).values.astype(np.float32), te[lab].values.astype(int))
def smd(m):
    D = U + "OmniAnomaly/ServerMachineDataset/"
    tr = np.loadtxt(D + f"train/{m}.txt", delimiter=",", dtype=np.float32); te = np.loadtxt(D + f"test/{m}.txt", delimiter=",", dtype=np.float32)
    lb = np.loadtxt(D + f"test_label/{m}.txt", delimiter=",").astype(int)
    return tr, np.zeros(len(tr), int), te, lb
def nasa(ch):
    D = U + "MSL_SMAP/"
    tr = np.load(D + f"data/data/train/{ch}.npy").astype(np.float32); te = np.load(D + f"data/data/test/{ch}.npy").astype(np.float32)
    lb = np.zeros(len(te), int)
    for a, b in eval(la[la.chan_id == ch].anomaly_sequences.iloc[0]): lb[a:b + 1] = 1
    return tr, np.zeros(len(tr), int), te, lb
PAIRS = {"Boiler_1to2": ("b", "2"), "Boiler_2to1": ("b", "1"), "Boiler_3to1": ("b", "1"), "Boiler_3to2": ("b", "2"),
         "Boiler_1to3": ("b", "3"), "Boiler_2to3": ("b", "3"),
         "SMD_1-1to1-2": ("s", "machine-1-2"), "SMD_1-2to1-1": ("s", "machine-1-1"), "SMD_2-1to2-2": ("s", "machine-2-2"),
         "SMD_3-1to3-2": ("s", "machine-3-2"),
         "MSL_P-11toP-10": ("n", "P-10"), "MSL_P-10toP-11": ("n", "P-11"), "MSL_G-6toE-13": ("n", "E-13"), "MSL_G-6toE-1": ("n", "E-1")}
cache, rows = {}, []
for pair, (kind, tgt) in PAIRS.items():
    if tgt not in cache:
        tr, trl, te, tel = {"b": boiler, "s": smd, "n": nasa}[kind](tgt)
        cand = {}
        for i in range(0, len(tr) - L + 1, S): cand.setdefault(tr[i:i + L].tobytes(), []).append(i)
        cl = np.array([trl[i:i + L].max() for i in range(0, len(tr) - L + 1, S)])
        m = [(j, cand[te[j:j + L].tobytes()]) for j in range(len(te) - L + 1) if te[j:j + L].tobytes() in cand]
        offs = sorted({j - i for j, ii in m for i in ii})
        evy = np.array([tel[j:j + L].max() for j in range(len(te) - L + 1)])
        mj = np.array([j for j, _ in m], int)
        cache[tgt] = dict(C=tr.shape[1], n_cand=len(cl), cand_anom=round(cl.mean() * 100, 2), n_eval=len(evy),
                          eval_anom=round(evy.mean() * 100, 2), exact=len(m), exact_pct=round(len(m) / len(evy) * 100, 2),
                          offsets=len(offs), same_time=(len(m) > 0 and offs == [0]),
                          exact_anom_pct=round(evy[mj].sum() / max(evy.sum(), 1) * 100, 1) if len(m) else 0.0,
                          spacecraft=(la[la.chan_id == tgt].spacecraft.iloc[0] if kind == "n" else ""))
    rows.append(dict(pair=pair, target=tgt, **cache[tgt]))
df = pd.DataFrame(rows); df.to_csv(ROOT / "work/supplementary_checks/raw_data_audit.csv", index=False); print(df.to_string(index=False))
