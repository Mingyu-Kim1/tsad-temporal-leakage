#!/usr/bin/env python3
"""verify_paper_numbers.py  (release v1.0, manuscript v16)

Recomputes the numbers of the paper's tables from the stored results in work/ and compares them
with the published values. No training, no GPU, no raw data.

    python tools/verify_paper_numbers.py            # from the repository root
    python tools/verify_paper_numbers.py --root DIR

Conventions (Section 4.3 of the paper)
  * E0 = auroc, E1 = auroc_nopool_exact, E2(g) = auroc_nopool_temporal of the rescoring with purge gap g.
    E1 and E2(g) come from final_36_rescore_timeidx.py, which builds the masks on the raw time index
    (make_time_masks.py -> time_masks.npz).
  * In pairs where the mask removes nothing, a missing E1/E2 cell equals E0 and is filled with auroc;
    in pairs with removed windows, missing cells are excluded.
  * Differences (method - no adaptation, rho1 - rho0) are formed within each (pair, seed) cell valid for
    both terms, averaged over seeds, then summarised over pairs. Ties: |delta| <= 1e-4.
  * Run folders: S1 = S1_main + MSL_S1 + BOILER6_S1; S2 = S2_main + MSL_S2 + BOILER6_S2, with the three
    Boiler pairs rerun with score dumps (S2_dump_main) replacing their S2_main rows; for purge gaps
    g = L, 4L the four SMD pairs come from their rerun with score dumps (S2_dump_smd, AUROC identical
    to S2_main in all 240 cells).
  * Pair names in the result files keep the original prefix: MSL_G-6toE-1 and MSL_G-6toE-13 are the
    SMAP pairs of the paper.
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

FIELD = ("PB", "XB", "Sim")
TIE = 1e-4
K = ["stage", "pair", "seed", "method", "contam"]
S1SRC = {"S1_main", "MSL_S1", "BOILER6_S1"}
S2SRC = {"S2_main", "MSL_S2", "BOILER6_S2", "S2_dump_main"}
RESULTS = []


def check(label, got, want, dec=3):
    """Passes when the recomputed value, rounded as printed in the paper (dec decimals), equals it."""
    if isinstance(want, str):
        ok = got == want
        RESULTS.append(ok)
        print(f"  [{'OK' if ok else 'XX'}] {label:58s} got {got}   paper {want}")
        return
    r = float(np.round(got, dec)) if np.isfinite(got) else np.nan
    ok = bool(np.isfinite(r)) and abs(r - want) < 10 ** -(dec + 3)
    RESULTS.append(ok)
    print(f"  [{'OK' if ok else 'XX'}] {label:58s} got {got:+.{dec + 2}f}  paper {want:+.{dec}f}")


def folder(d):
    return d["__src"].astype(str).str.replace("\\", "/", regex=False).str.split("/").str[-2]


def metric(d, col):
    if col == "auroc":
        return d["auroc"].to_numpy()
    frac = "frac_removed_temporal" if col.startswith("auroc_nopool_temporal") else "frac_removed_exact"
    zero = d.groupby("pair")[frac].transform("max").fillna(0) <= 1e-12
    return np.where(zero & d[col].isna(), d["auroc"], d[col])


def gains(d, col):
    d = d.copy()
    d["v"] = metric(d, col)
    c = d.pivot_table(index=["pair", "seed"], columns="method", values="v")
    g = c.sub(c["source_only"], axis=0).drop(columns="source_only")
    return g.groupby(level=0).mean()


def summ(g):
    g = g.dropna()
    return dict(n=len(g), mean=g.mean(), median=g.median(), win=int((g > TIE).sum()),
                tie=int((g.abs() <= TIE).sum()), loss=int((g < -TIE).sum()),
                worst=g.min(), p=wilcoxon(g).pvalue)


def slope(d, col, method, r0, r1):
    d = d[d.method == method].copy()
    d["v"] = metric(d, col)
    p = d.pivot_table(index=["pair", "seed"], columns="contam", values="v")
    return (p[r1] - p[r0]).dropna().groupby(level=0).mean().mean()


def ls_slope(d, col, method):
    """Least-squares slope of AUROC on rho over 0-40% per (pair, seed), averaged over seeds."""
    x = d[d.method == method].copy()
    x["v"] = metric(x, col)
    out = {}
    for (p, s), g in x.dropna(subset=["v"]).groupby(["pair", "seed"]):
        if g.contam.nunique() == 5:
            out.setdefault(p, []).append(np.polyfit(g.contam, g.v, 1)[0])
    return pd.Series({p: np.mean(b) for p, b in out.items()})


def stage(d, st, src, field=False):
    x = d[(d.stage == st) & folder(d).isin(src)]
    if not field:
        x = x[~x.pair.str.startswith(FIELD)]
    return x.drop_duplicates(K) if st != "S2" else x


def s2(d):
    x = d[(d.stage == "S2") & folder(d).isin(S2SRC) & ~d.pair.str.startswith(FIELD)].copy()
    x["_dump"] = folder(x) == "S2_dump_main"
    return x.sort_values("_dump", ascending=False).drop_duplicates(K).drop(columns="_dump")


def target(p):
    m = re.match(r"(\w+?)_(.+)to(.+)$", p)
    return f"{m.group(1)}_{m.group(3)}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    W = Path(ap.parse_args().root) / "work"
    rd = lambda f: pd.read_csv(W / f, low_memory=False)
    v0, vL, v4 = rd("results_rescored_v16.csv"), rd("results_rescored_g2L_v16.csv"), rd("results_rescored_g5L_v16.csv")
    S1 = stage(v0, "S1", S1SRC)

    print("== Table 3  overlap between pool and evaluation set (rescore_summary_v16.csv, time_mask_check.csv)")
    rs = rd("rescore_summary_v16.csv")
    au = rd("tables_final/A1_leakage_audit.csv")
    fld = rs[rs.pair.str.startswith(FIELD)]
    check("pairs with time-span overlap (E2 removes more than E1)",
          float((rs.frac_removed_temporal > rs.frac_removed_exact + 1e-9).sum()), 15, 0)
    check("non-evaluable pairs", float((~rs.evaluable.astype(bool)).sum()), 9, 0)
    check("pairs with any removed window (15 + SMAP_G-6toE-1)", float((rs.frac_removed_temporal > 0).sum()), 16, 0)
    check("field pairs E1 removal (min)", fld.frac_removed_exact.min(), 0.200)
    check("field pairs E2 removal", fld.frac_removed_temporal.min(), 1.0, 0)
    b4 = rs[rs.pair.isin(["Boiler_1to2", "Boiler_2to1", "Boiler_3to1", "Boiler_3to2"])]
    check("Boiler x4 E1 removal", b4.frac_removed_exact.mean(), 0.160)
    check("Boiler x4 E2 removal", b4.frac_removed_temporal.mean(), 0.801)
    a4 = au.set_index("pair").loc[b4.pair]
    check("Boiler x4 anomalies in leaked span (min)", a4.frac_pos_leaked.min(), 0.640)
    check("Boiler x4 anomalies in leaked span (max)", a4.frac_pos_leaked.max(), 0.912)
    b2 = rs[rs.pair.isin(["Boiler_1to3", "Boiler_2to3"])]
    check("Boiler x2 E1 removal", b2.frac_removed_exact.mean(), 0.040)
    check("Boiler x2 E2 removal", b2.frac_removed_temporal.mean(), 0.200)
    check("Boiler x2 anomalies in leaked span", au.set_index("pair").loc["Boiler_1to3"].frac_pos_leaked, 0.849)
    sm = rs.set_index("pair").loc["MSL_G-6toE-1"]
    check("SMAP_G-6toE-1 E1 removal", sm.frac_removed_exact, 0.014)
    check("SMAP_G-6toE-1 E2 removal", sm.frac_removed_temporal, 0.014)
    check("SMAP_G-6toE-1 removed windows", float(sm.n_eval - sm.n_keep_temporal), 122, 0)
    tm = rd("time_mask_check.csv")
    t1 = tm[(tm.pairs == "MSL_G-6toE-1") & (tm.g == 0)].iloc[0]
    pos_all = au.set_index("pair").loc["MSL_G-6toE-1"][["pos_in", "pos_out"]].sum()
    check("SMAP_G-6toE-1 anomalies in leaked span", 1 - t1.pos_kept / pos_all, 0.047)
    z7 = rs[rs.pair.str.startswith(("SMD", "MSL")) & (rs.pair != "MSL_G-6toE-1")]
    check("SMD x4, MSL x2, SMAP x1 E2 removal", z7.frac_removed_temporal.max(), 0.0, 0)
    check("E1 masks equal the stored masks (11 targets x 3 gaps)", float(tm.exact_equals_stored.all()), 1.0, 0)

    print("== Table 4  AUROC change rho 0 -> 40% by partition (mechanism_merged.csv, Boiler, 3 seeds)")
    mm = rd("mechanism_merged.csv")
    mb = mm[(mm.stage == "S2") & mm.pair.str.startswith("Boiler")]
    T4 = {"source_only": (0.599, 0.599, 0.500, 0.500), "adapter_latent": (0.716, 0.555, 0.540, 0.553),
          "adapter_isca": (0.698, 0.584, 0.545, 0.549), "full_ft": (0.808, 0.443, 0.558, 0.552)}
    for m, w in T4.items():
        x = mb[mb.method == m]
        for j, col in enumerate(["auroc_in", "auroc_out"]):
            p = x.pivot_table(index=["pair", "seed"], columns="contam", values=col)[[0.0, 0.4]].dropna()
            check(f"{m} {col} rho=0", p[0.0].mean(), w[2 * j])
            check(f"{m} {col} rho=0.4", p[0.4].mean(), w[2 * j + 1])
            if m == "full_ft":
                check(f"{m} {col} cells (5 pairs x 3 seeds)", len(p), 15, 0)

    print("== Table 5  slopes rho 0 -> 20% without control (E0)")
    S2 = s2(v0)
    T5 = {"adapter_latent": (-0.107, 0.005, 0.000), "adapter_isca": (-0.065, 0.003, 0.008), "full_ft": (-0.312, -0.028, -0.007)}
    for m, w in T5.items():
        for ds, val in zip(("Boiler", "SMD", "MSL"), w):
            check(f"{m} {ds}", slope(S2[S2.pair.str.startswith(ds)], "auroc", m, 0.0, 0.2), val)

    print("== Table 6  slopes rho 5 -> 40% (Boiler)")
    B = S2[S2.pair.str.startswith("Boiler")]
    T6 = {"adapter_latent": (-0.088, -0.084, 0.002), "adapter_isca": (-0.072, -0.069, 0.001), "full_ft": (-0.118, -0.112, -0.010)}
    for m, w in T6.items():
        for col, val in zip(("auroc", "auroc_nopool_exact", "auroc_nopool_temporal"), w):
            check(f"{m} {col}", slope(B, col, m, 0.05, 0.4), val)

    print("== Table 7  slope (Boiler, rho 0 -> 20%) and gain (14 pairs, 15 seeds) by definition")
    T7s = {"adapter_latent": (-0.107, -0.102, 0.012), "adapter_isca": (-0.065, -0.063, 0.007), "full_ft": (-0.312, -0.301, -0.002)}
    for m, w in T7s.items():
        for col, val in zip(("auroc", "auroc_nopool_exact", "auroc_nopool_temporal"), w):
            check(f"slope {m} {col}", slope(B, col, m, 0.0, 0.2), val)
    T7g = {"adapter_input": ((0.019, 0.002), (0.019, 0.002), (0.008, 0.002)),
           "adapter_latent": ((0.061, 0.004), (0.060, 0.004), (0.036, 0.007)),
           "adapter_isca": ((0.050, 0.002), (0.049, 0.002), (0.031, 0.013)),
           "full_ft": ((0.127, 0.030), (0.127, 0.030), (0.090, 0.035))}
    for col, k in zip(("auroc", "auroc_nopool_exact", "auroc_nopool_temporal"), range(3)):
        G = gains(S1, col)
        for m, w in T7g.items():
            s = summ(G[m])
            check(f"gain {m} {col} mean", s["mean"], w[k][0])
            check(f"gain {m} {col} p", s["p"], w[k][1])

    print("== Table 8  gains at rho = 0 under E2(0), 14 pairs, 15 seeds")
    G = gains(S1, "auroc_nopool_temporal")
    T8 = {"adapter_input": (0.008, 0.004, 0.013, 0.006, "11/2/1", -0.0003, 0.002),
          "adapter_latent": (0.036, 0.012, 0.066, 0.009, "11/2/1", -0.022, 0.007),
          "adapter_isca": (0.031, 0.012, 0.052, 0.007, "10/2/2", -0.008, 0.013),
          "adapter_output": (0.032, -0.053, 0.112, 0.042, "10/0/4", -0.352, 0.153),
          "full_ft": (0.090, 0.022, 0.162, 0.062, "10/1/3", -0.102, 0.035)}
    ci = bootstrap_ci(G, W.parent)
    for m, w in T8.items():
        s = summ(G[m])
        check(f"{m} mean", s["mean"], w[0])
        check(f"{m} 95% CI low", ci[m][0], w[1])
        check(f"{m} 95% CI high", ci[m][1], w[2])
        check(f"{m} median", s["median"], w[3])
        check(f"{m} win/tie/loss", f"{s['win']}/{s['tie']}/{s['loss']}", w[4])
        check(f"{m} worst pair", s["worst"], w[5], 4 if abs(w[5]) < 0.001 else 3)
        check(f"{m} p", s["p"], w[6])
    c = S1.assign(v=metric(S1, "auroc_nopool_temporal")).pivot_table(index=["pair", "seed"], columns="method", values="v")
    valid = c.drop(columns="source_only").notna().mul(c["source_only"].notna(), axis=0).groupby(level=0).sum()
    short = valid[valid.min(axis=1) < 15]
    check("pairs with fewer than 15 valid seeds", float(len(short)), 3, 0)
    check("valid seeds in those pairs (min over methods)", float(short.values.min()), 13, 0)
    check("valid seeds in those pairs (max over methods)", float(short.values.max()), 14, 0)

    print("== Table 9  gains by purge gap g (raw-time masks)")
    for tag, d, kept, wl, wf in [("0", v0, 339697, (0.036, "11/1", 0.007), (0.090, "10/3", 0.035)),
                                 ("L", vL, 338318, (0.037, "11/1", 0.007), (0.088, "10/3", 0.035)),
                                 ("4L", v4, 334118, (0.037, "11/1", 0.005), (0.088, "10/3", 0.035))]:
        sfx = {"0": "", "L": "_g2L", "4L": "_g5L"}[tag]
        r = rd(f"rescore_summary{sfx}_v16.csv")
        check(f"g={tag} evaluation windows kept", float(r[~r.pair.str.startswith(FIELD)].n_keep_temporal.sum()), kept, 0)
        Gg = gains(stage(d, "S1", S1SRC), "auroc_nopool_temporal")
        for m, w in (("adapter_latent", wl), ("full_ft", wf)):
            s = summ(Gg[m])
            check(f"g={tag} {m} mean", s["mean"], w[0])
            check(f"g={tag} {m} improved/degraded", f"{s['win']}/{s['loss']}", w[1])
            check(f"g={tag} {m} p", s["p"], w[2])
        if tag == "4L":
            ci4 = bootstrap_ci(Gg, W.parent)
            check("g=4L full_ft 95% CI low (text: +0.020)", ci4["full_ft"][0], 0.020)

    print("== Section 5.5  contamination slopes by purge gap (13 pairs, rho 0 -> 20%, E2(g))")
    want = {"adapter_latent": (0.0071, 0.0071, 0.0068), "full_ft": (-0.0118, -0.0106, -0.0100)}
    for k, (d, sfx) in enumerate([(v0, ""), (vL, "_g2L"), (v4, "_g5L")]):
        x = s2(d)
        smd = rd(f"results_rescored{sfx}_smd_v16.csv")
        x = pd.concat([x[~x.pair.str.startswith("SMD")], smd[[c for c in smd.columns if c in x.columns]]])
        x = x[x.pair != "Boiler_3to2"]
        for m, w in want.items():
            check(f"g={['0', 'L', '4L'][k]} {m} (13 pairs)", slope(x, "auroc_nopool_temporal", m, 0.0, 0.2), w[k], 4)
    sm0 = rd("results_rescored_smd_v16.csv").merge(s2(v0)[K + ["auroc"]], on=K, suffixes=("", "_main"))
    check("SMD rerun AUROC identical to S2_main (max |diff|, 240 cells)", float((sm0.auroc - sm0.auroc_main).abs().max()), 0.0, 0)
    check("SMD rerun cells", float(len(sm0)), 240, 0)

    print("== Table 10  robustness of the gain (E2(0))")
    T = G.groupby(G.index.map(target)).mean()
    S1v = S1.copy()
    S1v["v"] = metric(S1v, "auroc_nopool_temporal")
    base = S1v[S1v.method == "source_only"].groupby("pair").v.mean()
    G5 = gains(S1[S1.seed < 5], "auroc_nopool_temporal")
    rows = {"adapter_latent": [("targets", T, (11, 0.036, 0.007, "8/2/1", None, 0.024)),
                               ("AUROC>=0.5", G.loc[base[base >= 0.5].index], (10, 0.024, 0.007, "7/2/1", -0.022, 0.084)),
                               ("5 seeds", G5, (14, 0.037, 0.011, "10/2/2", -0.009, 0.004))],
            "full_ft": [("targets", T, (11, 0.092, 0.057, "7/1/3", None, 0.147)),
                        ("AUROC>=0.5", G.loc[base[base >= 0.5].index], (10, 0.056, 0.009, "6/1/3", -0.102, 0.432)),
                        ("5 seeds", G5, (14, 0.092, 0.061, "10/0/4", -0.104, 0.030))]}
    for m, lst in rows.items():
        for name, g, w in lst:
            s = summ(g[m])
            check(f"{m} {name} n", float(s["n"]), w[0], 0)
            check(f"{m} {name} mean", s["mean"], w[1])
            check(f"{m} {name} median", s["median"], w[2])
            check(f"{m} {name} win/tie/loss", f"{s['win']}/{s['tie']}/{s['loss']}", w[3])
            if w[4] is not None:
                check(f"{m} {name} worst", s["worst"], w[4])
            check(f"{m} {name} p", s["p"], w[5])

    print("== Table 11  ranking region (results_a4_v16/a4_summary.csv, from score dumps by a4_rank_v16.py)")
    a4s = rd("results_a4_v16/a4_summary.csv")
    print("     " + " | ".join(a4s.columns))
    T11 = {"AUROC": (0.040, 0.011, "10/2", 0.011), "pAUROC": (-0.000, 0.000, "7/6", 0.808),
           "R-precision": (0.002, 0.000, "6/5", 1.000), "Recall": (-0.001, 0.000, "6/2", 0.263),
           "AUPR": (0.007, 0.003, "10/3", 0.068)}
    for _, r in a4s.iterrows():
        key = next((k for k in T11 if str(r.iloc[0]).lower().startswith(k.lower()[:4])), None)
        if key is None:
            continue
        w = T11[key]
        vals = r.to_dict()
        mean = next(v for k, v in vals.items() if "mean" in str(k).lower())
        med = next(v for k, v in vals.items() if "median" in str(k).lower())
        p = next(v for k, v in vals.items() if str(k).lower().startswith("p") or "wilcoxon" in str(k).lower())
        check(f"{key} mean difference", float(mean), w[0])
        check(f"{key} median", float(med), w[1])
        check(f"{key} p", float(p), w[3])
        check(f"{key} improved/degraded", f"{int(vals['win'])}/{int(vals['loss'])}", w[2])

    print("== Table 12  gain by capacity (SWEEP_REPORT, E2, 12 pairs, 3 seeds)")
    sw = v0[(v0.stage == "SW") & (folder(v0) == "SWEEP_REPORT")]
    Gs = gains(sw, "auroc_nopool_temporal")
    T12 = {"shift_lr1e-3_e40_p8": (0.010, 0.004, "8/2", -0.013, 0.042), "diag_lr1e-3_e40_p8": (0.014, 0.008, "8/2", -0.013, 0.034),
           "bneck8_lr1e-3_e40_p8": (0.037, 0.010, "8/2", -0.024, 0.021), "bneck16_lr1e-3_e40_p8": (0.042, 0.009, "8/2", -0.026, 0.027),
           "bneck32_lr0.001_e40_p8": (0.042, 0.010, "8/2", -0.022, 0.027), "linear_lr1e-3_e40_p8": (0.041, 0.006, "7/3", -0.025, 0.064),
           "bneck64_lr1e-3_e40_p8": (0.043, 0.011, "8/2", -0.029, 0.027), "bneck128_lr1e-3_e40_p8": (0.045, 0.009, "8/2", -0.021, 0.021),
           "fullft_lr0.0003_e40": (0.080, 0.069, "7/5", -0.123, 0.092)}
    check("pairs", float(Gs.shape[0]), 12, 0)
    for m, w in T12.items():
        s = summ(Gs[m])
        check(f"{m} mean", s["mean"], w[0])
        check(f"{m} median", s["median"], w[1])
        check(f"{m} win/loss", f"{s['win']}/{s['loss']}", w[2])
        check(f"{m} worst", s["worst"], w[3])
        check(f"{m} p", s["p"], w[4])

    print("== Table 13  external reference methods (8 pairs, seeds 0-2; s5_rescored_v16.csv for SMAP_G-6toE-1)")
    P8 = [p for p in S1.pair.unique() if p.startswith(("SMD", "MSL"))]
    x1 = S1[S1.pair.isin(P8) & (S1.seed <= 2)].copy()
    x1["v"] = metric(x1, "auroc_nopool_temporal")
    s5 = v0[(v0.stage == "S5") & (folder(v0) == "S5_baseline") & v0.pair.isin(P8)].copy()
    rs5 = rd("s5_rescored_v16.csv").set_index(["pair", "seed", "method"])
    s5["v"] = [rs5.loc[(p, s, m), "auroc_nopool_temporal"] if (p, s, m) in rs5.index else a
               for p, s, m, a in zip(s5.pair, s5.seed, s5.method, s5.auroc)]
    check("SMAP_G-6toE-1 external dumps rescored", float(len(rs5)), 6, 0)
    T13 = {"source_only": (0.630, 0.271), "adapter_latent": (0.669, 0.380), "full_ft": (0.727, 0.531),
           "tranad": (0.711, 0.514), "usad": (0.708, 0.281)}
    pm = {}
    for m, w in T13.items():
        x = x1 if m in ("source_only", "adapter_latent", "full_ft") else s5
        pm[m] = x[x.method == m].groupby("pair").v.mean()
        check(f"{m} mean AUROC", pm[m].mean(), w[0])
        check(f"{m} worst AUROC", pm[m].min(), w[1])
    check("full FT > TranAD (pairs of 8)", float((pm["full_ft"] > pm["tranad"]).sum()), 5, 0)
    check("full FT > USAD (pairs of 8)", float((pm["full_ft"] > pm["usad"]).sum()), 4, 0)

    print("== Section 5.4  least-squares slopes rho 0-40% and matched subsample (Boiler: results_s2/s2_slopes.csv)")
    for m, w in {"adapter_latent": (-0.311, 0.022), "full_ft": (-0.670, -0.021)}.items():
        for col, val in zip(("auroc", "auroc_nopool_temporal"), w):
            check(f"{m} {col} Boiler", ls_slope(S2, col, m).filter(like="Boiler").mean(), val)
    ss = rd("results_s2/s2_slopes.csv")
    ss = ss[ss.pair.str.startswith("Boiler")]
    check("matched subsample adapter_latent Boiler", ss[ss.method == "adapter_latent"].slope_E0_matched.mean(), 0.022)
    check("matched subsample full_ft Boiler", ss[ss.method == "full_ft"].slope_E0_matched.mean(), -0.020)
    sm_sl = [ls_slope(S2, c, m)["MSL_G-6toE-1"] for m in ("adapter_latent", "full_ft") for c in ("auroc", "auroc_nopool_temporal")]
    check("SMAP_G-6toE-1 E0/E2 slopes, lowest", min(sm_sl), -0.009)
    check("SMAP_G-6toE-1 E0/E2 slopes, highest", max(sm_sl), -0.003)

    print("== Section 5.4  detection-reversed pairs (no adaptation, E2(0)) and USAD on the same pairs")
    rev = base.sort_values().head(4)
    for p, w in zip(rev.index, (0.258, 0.264, 0.343, 0.438)):
        check(f"no-adaptation E2 AUROC {p}", rev[p], w)
    check("pairs with no-adaptation E2 AUROC < 0.5", float((base < 0.5).sum()), 4, 0)
    s5all = v0[(v0.stage == "S5") & folder(v0).isin(["S5_baseline", "S5_BOILER"])]
    usad = s5all[s5all.method == "usad"].groupby("pair").auroc.mean()
    for p, w in zip(rev.index, (0.272, 0.436, 0.427, 0.503)):
        check(f"USAD E0 AUROC {p}", usad[p], w)
    print("== Section 5.5  secondary metrics (14 pairs, 15 seeds)")
    sec = S1.copy()
    zero = sec.groupby("pair").frac_removed_temporal.transform("max").fillna(0) <= 1e-12
    sec["aupr_e2"] = np.where(zero & sec.aupr_nopool_temporal.isna(), sec.aupr, sec.aupr_nopool_temporal)
    sec["lift_e2"] = np.where(zero & sec.aupr_nopool_temporal.isna(), sec.aupr_lift,
                              sec.aupr_nopool_temporal / (sec.pos_temporal / sec.n_keep_temporal))
    def g2(col):
        c = sec.pivot_table(index=["pair", "seed"], columns="method", values=col)
        return c.sub(c["source_only"], axis=0).groupby(level=0).mean()
    s = summ(g2("aupr_e2")["adapter_latent"])
    check("adapter AUPR (E2) mean", s["mean"], 0.006)
    check("adapter AUPR (E2) improved/degraded", f"{s['win']}/{s['loss']}", "10/3")
    check("adapter AUPR (E2) p", s["p"], 0.068)
    s = summ(g2("lift_e2")["adapter_latent"])
    check("adapter AUPR lift (E2) mean", s["mean"], 0.075)
    check("adapter AUPR lift (E2) p", s["p"], 0.058)
    s = summ(g2("aupr_e2")["full_ft"])
    check("full FT AUPR (E2) mean", s["mean"], 0.036)
    check("full FT AUPR (E2) improved/degraded", f"{s['win']}/{s['loss']}", "9/5")
    check("full FT AUPR (E2) p", s["p"], 0.217)
    s = summ(gains(S1, "f1_far0.01")["adapter_latent"])
    check("adapter F1 at 1% FAR (E0) mean", s["mean"], 0.011)
    check("adapter F1 at 1% FAR (E0) p", s["p"], 0.037)
    ev = rs[rs.evaluable.astype(bool)]
    check("median anomaly ratio of the controlled sets", (ev.pos_temporal / ev.n_keep_temporal).median(), 0.063)

    print("== Section 5.6  tuning search (SWEEP_TUNE, 2 tuning pairs, 3 seeds)")
    tu = v0[(v0.stage == "SW") & (folder(v0) == "SWEEP_TUNE")]
    six = [c for c in tu.method.unique() if c.startswith("bneck32_")]
    check("adapter settings searched", float(len(six)), 6, 0)
    for col, lo, hi in (("auroc_nopool_exact", 0.0538, 0.0580), ("auroc_nopool_temporal", 0.0251, 0.0283)):
        gm = gains(tu, col)[six].mean()
        check(f"adapter {col} lowest", gm.min(), lo, 4)
        check(f"adapter {col} highest", gm.max(), hi, 4)
    ft = [c for c in tu.method.unique() if c.startswith("fullft_")]
    e1, e2 = gains(tu, "auroc_nopool_exact")[ft].mean(), gains(tu, "auroc_nopool_temporal")[ft].mean()
    check("full FT best setting under E1", e1.idxmax(), "fullft_lr0.0003_e40")
    check("full FT best setting under E2", e2.idxmax(), "fullft_lr0.0001_e40")
    check("full FT E2 advantage of the E2-best setting", e2.max() - e2["fullft_lr0.0003_e40"], 0.003)

    print("== Section 5.4  SMAP_G-6toE-1 slopes incl. matched subsample, raw-time masks (results_s2_v16/)")
    sv = rd("results_s2_v16/s2_slopes.csv")
    sv = sv[sv.pair == "MSL_G-6toE-1"]
    vals = sv[["slope_E0", "slope_E2", "slope_E0_matched"]].to_numpy().ravel()
    check("E0 / E2 / matched slopes, both methods, lowest", vals.min(), -0.009)
    check("E0 / E2 / matched slopes, both methods, highest", vals.max(), -0.003)

    print("== Table 14  pair-level gain under four scaler settings (paper_suite/norm_tables/pair_level.csv, E2, seeds 0-2)")
    pl = rd("paper_suite/norm_tables/pair_level.csv")
    pl = pl[pl.metric == "auroc_E2f"].groupby(["pair", "method", "cond"]).gain_rho0.mean().unstack()
    T14 = {"Boiler_1to2": ((0.043, 0.043, 0.050), (0.058, 0.058, 0.081)),
           "Boiler_1to3": ((0.073, 0.072, 0.087), (0.143, 0.145, 0.163)),
           "Boiler_2to1": ((0.090, 0.080, 0.106), (0.160, 0.154, 0.167)),
           "Boiler_2to3": ((0.017, 0.013, 0.022), (0.013, -0.011, -0.002)),
           "Boiler_3to1": ((0.012, -0.019, 0.026), (0.123, 0.102, 0.117)),
           "Boiler_3to2": ((0.007, 0.000, 0.006), (0.012, 0.009, 0.017)),
           "SMD_1-1to1-2": ((0.011, 0.011, 0.011), (0.243, 0.245, 0.245)),
           "MSL_P-10toP-11": ((0.000, 0.000, 0.000), (0.081, 0.081, 0.081))}
    for p, ws in T14.items():
        for m, w in zip(("adapter_latent", "full_ft"), ws):
            r = pl.loc[(p, m)]
            check(f"{p} {m} AV", r["AV"], w[0])
            check(f"{p} {m} A/V/N0 low", r[["A", "V", "N0"]].min(), w[1])
            check(f"{p} {m} A/V/N0 high", r[["A", "V", "N0"]].max(), w[2])

    print("== Section 5.7  scaler text values")
    c1 = rd("cliptest_out/C1_normalization_variants.csv").pivot(index="pair", columns="variant", values="auroc_tail")
    dc = c1["clip"] - c1["raw"]
    check("clipping: mean change of controlled AUROC (6 Boiler pairs)", dc.mean(), 0.0011, 4)
    check("clipping: largest change", dc.max(), 0.0031, 4)
    pv = rd("paper_suite/norm_tables/paired_vs_AV.csv")
    pv = pv[(pv.metric == "auroc_E2f") & pv.method.isin(["adapter_latent", "full_ft"])]
    check("pre-specified rule: comparisons", float(len(pv)), 36, 0)
    check("pre-specified rule: comparisons above 0.02", float((pv.max_abs_diff > 0.02).sum()), 24, 0)
    pl2 = rd("paper_suite/norm_tables/pair_level.csv")
    pl2 = pl2[(pl2.metric == "auroc_E2f") & pl2.method.isin(["adapter_latent", "full_ft"])]
    ps = pl2.pivot_table(index=["pair", "method", "seed"], columns="cond", values=["gain_rho0", "slope_0_20"])
    big = max((ps[q][["A", "V", "N0"]].sub(ps[q]["AV"], axis=0)).abs().max().max() for q in ("gain_rho0", "slope_0_20"))
    check("largest change of a gain or slope in one seed", big, 0.097)

    print("== Section 4.4  rerun with the public code (paper_suite/repro/repro_summary.csv)")
    rp = rd("paper_suite/repro/repro_summary.csv").set_index(["mode", "metric"])
    check("stored backbones: AUROC values compared", float(rp.loc[("ckpt", "auroc"), "n_cells"]), 72, 0)
    check("stored backbones: bit-identical", float(rp.loc[("ckpt", "auroc"), "n_identical"]), 69, 0)
    check("stored backbones: max difference", rp.loc[("ckpt", "auroc"), "max_abs_diff"], 0.002)
    check("repeated pre-training: AUROC values compared", float(rp.loc[("fresh", "auroc"), "n_cells"]), 24, 0)
    check("repeated pre-training: bit-identical", float(rp.loc[("fresh", "auroc"), "n_identical"]), 17, 0)
    check("repeated pre-training: max difference", rp.loc[("fresh", "auroc"), "max_abs_diff"], 0.013)
    for mode in ("ckpt", "fresh"):
        r = rp.loc[(mode, "gain_sign_agreement")]
        check(f"{mode}: adaptation gains keeping their sign", float(r.n_identical), 20, 0)

    n, ok = len(RESULTS), sum(RESULTS)
    print(f"\n{ok}/{n} checks passed")
    print("Not covered here: Section 5.8 / Table 15 (robot fleet, data under NDA).")
    return 0 if ok == n else 1


def bootstrap_ci(G, root):
    """Pair-level 95% bootstrap interval from code/a1_target_sensitivity.py (fixed RNG)."""
    with tempfile.TemporaryDirectory() as t:
        g = G.stack().rename("gain").reset_index()
        g.columns = ["pair", "method", "gain"]
        g.to_csv(Path(t) / "g.csv", index=False)
        subprocess.run([sys.executable, str(root / "code" / "a1_target_sensitivity.py"), "--gains",
                        str(Path(t) / "g.csv"), "--out", t], check=True, capture_output=True)
        a = pd.read_csv(Path(t) / "a1_aggregate.csv")
    a = a[a.unit == "pair"].set_index("method")
    return {m: (a.loc[m, "ci_lo"], a.loc[m, "ci_hi"]) for m in a.index}


if __name__ == "__main__":
    sys.exit(main())
