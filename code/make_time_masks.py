"""make_time_masks.py — evaluation masks E1 and E2(g) from raw time indices (manuscript v16, Section 3.5).

E1     removes evaluation windows identical, as arrays, to a candidate pool window (exact match).
E2(g)  removes, in addition, every evaluation window whose time span lies within g samples of the span of
       a candidate pool window, with spans taken on the raw time axis of the recording:
           E2(g) = E1  minus  { x : dist(span(x), span(x')) <= g for some pool window x' }
       The two criteria are applied together, so E2(g) is a subset of E1 for every g.

Raw time axis per benchmark (checked by this script where the data allow it)
    Boiler          the test file of each boiler begins with the rows of its train file, so train row i
                    and test row i are the same time step (checked value by value).
    SMD             train and test are the two consecutive halves of one recording.
    MSL / SMAP      the test split of a channel follows its training split; it is placed directly after it,
                    which is the conservative choice for g > 0.

The hash-dilation of Algorithm 1 (final_35_rescore.py) is an equivalent shortcut only when the evaluation
stream and the pool lie on the same time axis (Boiler). It does not see a purge gap across the train/test
boundary (SMD, MSL, SMAP at g > 0), and it treats repeated content at other offsets as time overlap
(SMAP E-1). This script therefore computes the time-span criterion from the time indices themselves and
compares the result with the stored exact-match masks and with the dilation.

Output: <work>/time_masks.npz  (keys: "<labels_hash>|g=<g>" -> bool array, True = removed by E2(g);
        "<labels_hash>|exact" -> True = removed by E1; "__meta__" -> JSON)
        <work>/time_mask_check.csv (per target and g: counts and agreement with the stored masks)

Run (from the repository root):  python run.py make_time_masks.py
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

L, STRIDE_POOL = 100, 5
GAPS = (0, 100, 400)                     # g = 0, L, 4L
B = Path("data/benchmark")


def labels_hash(y) -> str:               # same key as final_35_rescore.py
    y = np.ascontiguousarray(np.asarray(y).astype(np.int8))
    return f"{len(y)}_{hashlib.blake2b(y.tobytes(), digest_size=12).hexdigest()}"


def dilate(mask: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0 or not mask.any():
        return mask.copy()
    n = mask.size
    diff = np.zeros(n + 1, dtype=np.int32)
    idx = np.flatnonzero(mask)
    np.add.at(diff, np.maximum(idx - radius, 0), 1)
    np.add.at(diff, np.minimum(idx + radius + 1, n), -1)
    return np.cumsum(diff[:-1]) > 0


# ---------------------------------------------------------------- loaders: values, test labels, raw time indices
def boiler(k):
    tr = pd.read_csv(B / f"SASA-pytorch/datasets/Boiler/{k}/train.csv")
    te = pd.read_csv(B / f"SASA-pytorch/datasets/Boiler/{k}/test.csv")
    lab, drop = "Abnormal Blow Down", ["boiler_no", "TIME", "Abnormal Blow Down"]
    xtr = tr.drop(columns=drop).values.astype(np.float32)
    xte = te.drop(columns=drop).values.astype(np.float32)
    prefix = bool(np.array_equal(xte[:len(xtr)], xtr) and (te.TIME.values[:len(tr)] == tr.TIME.values).all())
    assert prefix, f"Boiler {k}: test file does not start with the train file"
    return xtr, xte, te[lab].values.astype(int), np.arange(len(xtr)), np.arange(len(xte))


def smd(m):
    d = B / "OmniAnomaly/ServerMachineDataset"
    tr = np.loadtxt(d / f"train/{m}.txt", delimiter=",", dtype=np.float32)
    te = np.loadtxt(d / f"test/{m}.txt", delimiter=",", dtype=np.float32)
    lb = np.loadtxt(d / f"test_label/{m}.txt", delimiter=",").astype(int)
    return tr, te, lb, np.arange(len(tr)), len(tr) + np.arange(len(te))


def nasa(ch):
    d = B / "MSL_SMAP"
    la = pd.read_csv(d / "labeled_anomalies.csv")
    tr = np.load(d / f"data/data/train/{ch}.npy").astype(np.float32)
    te = np.load(d / f"data/data/test/{ch}.npy").astype(np.float32)
    lb = np.zeros(len(te), int)
    for a, b in eval(la[la.chan_id == ch].anomaly_sequences.iloc[0]):
        lb[a:b + 1] = 1
    return tr, te, lb, np.arange(len(tr)), len(tr) + np.arange(len(te))


TARGETS = {  # target -> loader, pairs that use it
    "Boiler 1": (lambda: boiler("1"), ["Boiler_2to1", "Boiler_3to1"]),
    "Boiler 2": (lambda: boiler("2"), ["Boiler_1to2", "Boiler_3to2"]),
    "Boiler 3": (lambda: boiler("3"), ["Boiler_1to3", "Boiler_2to3"]),
    "SMD 1-2": (lambda: smd("machine-1-2"), ["SMD_1-1to1-2"]),
    "SMD 1-1": (lambda: smd("machine-1-1"), ["SMD_1-2to1-1"]),
    "SMD 2-2": (lambda: smd("machine-2-2"), ["SMD_2-1to2-2"]),
    "SMD 3-2": (lambda: smd("machine-3-2"), ["SMD_3-1to3-2"]),
    "MSL P-10": (lambda: nasa("P-10"), ["MSL_P-11toP-10"]),
    "MSL P-11": (lambda: nasa("P-11"), ["MSL_P-10toP-11"]),
    "SMAP E-13": (lambda: nasa("E-13"), ["MSL_G-6toE-13"]),     # SMAP channel; code prefix MSL_
    "SMAP E-1": (lambda: nasa("E-1"), ["MSL_G-6toE-1"]),        # SMAP channel; code prefix MSL_
}


def span_removed(t_pool_lo, t_pool_hi, t_ev_lo, t_ev_hi, g):
    """True where an evaluation span lies within g samples of some pool span (raw time indices)."""
    o = np.argsort(t_pool_lo)
    lo, hi = t_pool_lo[o], np.maximum.accumulate(t_pool_hi[o])
    k = np.searchsorted(lo, t_ev_hi + g, side="right") - 1
    return (k >= 0) & (hi[np.clip(k, 0, None)] >= t_ev_lo - g)


def main():
    stored = {}
    if Path("leakfix_masks.npz").exists():
        z = np.load("leakfix_masks.npz", allow_pickle=True)
        stored = {len(z[k]): ~z[k].astype(bool) for k in z.files if k != "__meta__"}   # True = removed (E1)
    out, meta, rows = {}, {}, []
    for name, (load, pairs) in TARGETS.items():
        xtr, xte, lb, t_tr, t_te = load()
        cs = np.arange(0, len(xtr) - L + 1, STRIDE_POOL)          # candidate pool windows C u A
        es = np.arange(len(xte) - L + 1)                          # evaluation windows, stride 1
        y = np.array([lb[j:j + L].max() for j in es], dtype=np.int8)
        key = labels_hash(y)
        pool_hash = {xtr[i:i + L].tobytes() for i in cs}
        exact = np.array([xte[j:j + L].tobytes() in pool_hash for j in es])
        out[f"{key}|exact"] = exact
        for g in GAPS:
            tm = span_removed(t_tr[cs], t_tr[cs + L - 1], t_te[es], t_te[es + L - 1], g)
            e2 = exact | tm
            out[f"{key}|g={g}"] = e2
            st = stored.get(len(es))
            dil = dilate(st, g + L - 1) if st is not None else None
            rows.append(dict(target=name, pairs=" ".join(pairs), g=g, n_eval=len(es),
                             exact_removed=int(exact.sum()),
                             exact_equals_stored=(None if st is None else bool(np.array_equal(exact, st))),
                             time_removed=int(tm.sum()), e2_removed=int(e2.sum()),
                             e2_frac=round(float(e2.mean()), 6),
                             dilation_removed=(None if dil is None else int(dil.sum())),
                             e2_equals_dilation=(None if dil is None else bool(np.array_equal(e2, dil))),
                             pos_kept=int(y[~e2].sum()), neg_kept=int((1 - y[~e2]).sum())))
        meta[key] = dict(target=name, pairs=pairs, n_eval=len(es), L=L)
        print(f"{name:10s} n_eval={len(es):6d}  E1={exact.sum():6d}  "
              + "  ".join(f"E2(g={g})={out[f'{key}|g={g}'].sum():6d}" for g in GAPS))
    np.savez_compressed("time_masks.npz", __meta__=json.dumps(meta), **out)
    df = pd.DataFrame(rows)
    df.to_csv("time_mask_check.csv", index=False)
    print(df.to_string(index=False))
    print("\nsaved: time_masks.npz, time_mask_check.csv")


if __name__ == "__main__":
    main()
