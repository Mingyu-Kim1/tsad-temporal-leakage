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

import json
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
    a1g = au.set_index("pair").loc["MSL_G-6toE-1"]   # Table S1 row (patched by code/patch_a1_smap.py)
    check("Table S1 SMAP_G-6toE-1 removal rate", a1g.frac_win_leaked, 0.0145, 4)
    check("Table S1 SMAP_G-6toE-1 leaked-anomaly share", a1g.frac_pos_leaked, 0.0467, 4)
    check("Table S1 SMAP_G-6toE-1 positives kept", float(a1g.pos_kept), float(t1.pos_kept), 0)
    check("Table S1 SMAP_G-6toE-1 negatives kept", float(a1g.neg_kept), float(t1.neg_kept), 0)
    z7 = rs[rs.pair.str.startswith(("SMD", "MSL")) & (rs.pair != "MSL_G-6toE-1")]
    check("SMD x4, MSL x2, SMAP x1 E2 removal", z7.frac_removed_temporal.max(), 0.0, 0)
    check("E1 masks equal the stored masks (11 targets x 3 gaps)", float(tm.exact_equals_stored.all()), 1.0, 0)

    print("== Table 4  AUROC change rho 0 -> 40% by partition (mechanism_merged.csv, Boiler, 3 seeds)")
    mm = rd("mechanism_merged.csv")
    mb = mm[(mm.stage == "S2") & mm.pair.str.startswith("Boiler")]
    T4 = {"source_only": (0.599, 0.599, 0.500, 0.500), "adapter_latent": (0.716, 0.555, 0.540, 0.553),
          "adapter_isca": (0.698, 0.584, 0.545, 0.549), "full_ft": (0.808, 0.443, 0.558, 0.552)}
    T4D = {"source_only": (0.000, 0.000), "adapter_latent": (-0.160, 0.013), "adapter_isca": (-0.113, 0.004), "full_ft": (-0.365, -0.006)}
    for m, w in T4.items():
        x = mb[mb.method == m]
        for j, col in enumerate(["auroc_in", "auroc_out"]):
            p = x.pivot_table(index=["pair", "seed"], columns="contam", values=col)[[0.0, 0.4]].dropna()
            check(f"{m} {col} rho=0", p[0.0].mean(), w[2 * j])
            check(f"{m} {col} rho=0.4", p[0.4].mean(), w[2 * j + 1])
            if m == "full_ft":
                check(f"{m} {col} cells (5 pairs x 3 seeds)", len(p), 15, 0)
            check(f"{m} {col} change rho 0 -> 40% (within cells, before rounding)", (p[0.4] - p[0.0]).mean(), T4D[m][j])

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
    tl = rd("two_level_bootstrap.csv").set_index("method")      # code/two_level_bootstrap.py, fixed random state
    for m, w in {"adapter_latent": (0.012, 0.067), "full_ft": (0.022, 0.162)}.items():
        check(f"4.3 two-level bootstrap CI low, {m}", tl.loc[m, "ci_lo"], w[0])
        check(f"4.3 two-level bootstrap CI high, {m}", tl.loc[m, "ci_hi"], w[1])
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

    print("== Further text values (Sections 3.2, 4.2, 5.2-5.6, 6.3)")
    from scipy import stats as st
    Bc = S2[S2.pair.str.startswith("Boiler") & (S2.pair != "Boiler_3to2")]
    sl = {m: (slope(Bc, "auroc", m, 0.0, 0.2), slope(Bc, "auroc", m, 0.05, 0.4)) for m in ("adapter_latent", "full_ft")}
    check("5.2.3 five pairs: adapter / full FT, rho 0-20%", sl["adapter_latent"][0], -0.120)
    check("5.2.3 ratio rho 0-20%", sl["full_ft"][0] / sl["adapter_latent"][0], 2.6, 1)
    check("5.2.3 ratio rho 5-40%", sl["full_ft"][1] / sl["adapter_latent"][1], 1.3, 1)
    x2 = v0[(v0.stage == "S2") & folder(v0).isin(S2SRC)].copy()
    x2["_d"] = folder(x2) == "S2_dump_main"
    x2 = x2.sort_values("_d", ascending=False).drop_duplicates(K)
    rem = rd("rescore_summary_v16.csv").set_index("pair").frac_removed_temporal
    lk = au.set_index("pair").frac_pos_leaked.copy()
    lk["MSL_G-6toE-1"] = 1 - t1.pos_kept / pos_all
    for m, n_exp, w in (("adapter_latent", 23, (-0.10, 0.65, -0.13, 0.57)), ("full_ft", 22, (0.00, 1.00, 0.00, 1.00))):
        p = x2[x2.method == m].pivot_table(index=["pair", "seed"], columns="contam", values="auroc")
        s = (p[0.2] - p[0.0]).dropna().groupby(level=0).mean()
        for k, ext in enumerate((rem, lk)):
            z = pd.concat([s.rename("s"), ext.rename("e")], axis=1).dropna()
            r = st.spearmanr(z.s, z.e)
            check(f"5.2.4 Spearman {m} vs {'removal' if k == 0 else 'leaked share'} (n={len(z)})", r.correlation + 0.0, w[2 * k], 2)
            check(f"5.2.4 p {m} vs {'removal' if k == 0 else 'leaked share'}", r.pvalue, w[2 * k + 1], 2)
        check(f"5.2.4 pairs for {m}", float(len(s)), n_exp, 0)
    for m, w in (("adapter_latent", (-0.000, 0.025)), ("adapter_isca", (-0.002, 0.016)), ("full_ft", (-0.036, 0.032))):
        x = B[B.method == m].copy()
        x["v"] = metric(x, "auroc_nopool_temporal")
        p = x.pivot_table(index=["pair", "seed"], columns="contam", values="v")
        s = (p[0.2] - p[0.0]).dropna().groupby(level=0).mean()
        se = s.std(ddof=1) / np.sqrt(len(s))
        t = st.t.ppf(0.95, len(s) - 1)
        check(f"5.3 90% CI low {m}", s.mean() - t * se, w[0])
        check(f"5.3 90% CI high {m}", s.mean() + t * se, w[1])
        tost = max(st.t.sf((s.mean() + 0.05) / se, len(s) - 1), st.t.cdf((s.mean() - 0.05) / se, len(s) - 1))
        check(f"5.3 TOST p <= 0.02 {m}", float(tost <= 0.02), 1.0, 0)
    g0, g2 = gains(S1, "auroc").mean(), gains(S1, "auroc_nopool_temporal").mean()
    shr = 1 - g2 / g0
    check("5.3 gain shrinkage, full FT", shr["full_ft"], 0.30, 2)
    check("5.3 gain shrinkage, input adapter", shr["adapter_input"], 0.58, 2)
    d = G["adapter_latent"]
    d = d[d != 0]
    rk = st.rankdata(d.abs())
    check("5.5 rank-biserial correlation", (rk[d > 0].sum() - rk[d < 0].sum()) / rk.sum(), 0.79, 2)
    dd = G["full_ft"] - G["adapter_latent"]
    check("5.5 full FT - adapter mean", dd.mean(), 0.053)
    check("5.5 full FT - adapter median", dd.median(), 0.039)
    check("5.5 full FT - adapter larger on", float((dd > 0).sum()), 9, 0)
    check("5.5 full FT - adapter p", st.wilcoxon(dd).pvalue, 0.119)
    check("5.5 Spearman gain vs no-adaptation AUROC, adapter", st.spearmanr(base, G.loc[base.index, "adapter_latent"]).correlation, -0.74, 2)
    check("5.5 Spearman gain vs no-adaptation AUROC, full FT", st.spearmanr(base, G.loc[base.index, "full_ft"]).correlation, -0.67, 2)
    S1x = S1.assign(x=metric(S1, "auroc_nopool_temporal"))
    cc = S1x.pivot_table(index=["pair", "seed"], columns="method", values="x")
    gg = cc.sub(cc["source_only"], axis=0)
    SE_ = {}
    for m, w in (("adapter_latent", (0.0039, 0.0021)), ("full_ft", (0.0027, 0.0016))):
        for ns, val in zip((5, 15), w):
            x = gg[gg.index.get_level_values(1) < ns][m].dropna()
            var = x.groupby(level=0).var(ddof=1)
            se_ = np.sqrt(var.mean()) / np.sqrt(len(var)) / np.sqrt(ns); SE_[(m, ns)] = se_
            check(f"5.5 seed SE of mean gain, {m}, {ns} seeds", se_, val, 4)
        check(f"5.5 seed SE reduction 5 -> 15 seeds, {m} (%)", 100 * (1 - SE_[(m, 15)] / SE_[(m, 5)]), {"adapter_latent": 46, "full_ft": 38}[m], 0)
    pp = rd("results_a4_v16/a4_per_pair.csv").pivot(index="pair", columns="method")
    dA = pp["AUROC"]["adapter_latent"] - pp["AUROC"]["source_only"]
    dR = pp["R-precision"]["adapter_latent"] - pp["R-precision"]["source_only"]
    check("5.5 improved pairs losing top-k precision", float((dR[dA > TIE] < -TIE).sum()), 3, 0)
    s4 = v0[(v0.stage == "S4") & (folder(v0) == "S4_eval14")]
    s4 = s4.assign(e2=metric(s4, "auroc_nopool_temporal")).groupby("alpha")[["auroc", "e2"]].mean()
    for al, w0, w2 in ((0.0, 0.682, 0.576), (0.1, 0.644, 0.540), (1.0, 0.593, 0.534)):
        check(f"5.6 alpha={al} E0", s4.loc[al, "auroc"], w0)
        check(f"5.6 alpha={al} E2", s4.loc[al, "e2"], w2)
    check("5.6 alpha <= 1e-2 within 0.004 of alpha = 0", float((s4.loc[[1e-4, 1e-3, 1e-2], "auroc"] - s4.loc[0.0, "auroc"]).abs().max() <= 0.004), 1.0, 0)
    kb = s5.groupby("method").deploy_storage_kb.agg(["min", "max"])
    check("5.6 TranAD storage min (KB)", kb.loc["tranad", "min"], 224, 0)
    check("5.6 TranAD storage max (KB)", kb.loc["tranad", "max"], 1020, 0)
    check("5.6 USAD storage min (KB)", kb.loc["usad", "min"], 699, 0)
    check("5.6 USAD storage max (KB)", kb.loc["usad", "max"], 3279, 0)
    ad = x2[x2.method.isin(["adapter_latent", "adapter_isca"])]
    check("5.6 adapter contamination cells completed", float(ad.auroc.notna().sum()), 690, 0)
    pr = S1.groupby("method").trainable_params.agg(["min", "max"])
    check("3.2 backbone parameters, min (14 pairs)", float(pr.loc["full_ft", "min"]), 825188, 0)
    check("3.2 backbone parameters, max (14 pairs)", float(pr.loc["full_ft", "max"]), 852243, 0)
    check("6.3 full FT storage min (MB)", S1[S1.method == "full_ft"].deploy_storage_kb.min() / 1024, 3.15, 2)
    check("6.3 full FT storage max (MB)", S1[S1.method == "full_ft"].deploy_storage_kb.max() / 1024, 3.25, 2)
    check("6.3 adapter storage (KB)", S1[S1.method == "adapter_latent"].deploy_storage_kb.max(), 32.6, 1)
    ftkb = S1[S1.method == "full_ft"].deploy_storage_kb
    check("6.3 100 assets, full FT (MB), min", 100 * ftkb.min() / 1024, 315, 0)
    check("6.3 100 assets, full FT (MB), max", 100 * ftkb.max() / 1024, 325, 0)
    check("6.3 100 assets, backbone + 100 adapters (MB), min", (ftkb.min() + 100 * 32.625) / 1024, 6.3, 1)
    check("6.3 100 assets, backbone + 100 adapters (MB), max", (ftkb.max() + 100 * 32.625) / 1024, 6.4, 1)
    lat = S1.groupby("method").infer_ms_per_window.mean()
    check("6.3 latency no adaptation (ms)", lat["source_only"], 0.0447, 4)
    check("6.3 latency adapter (ms)", lat["adapter_latent"], 0.0470, 4)
    ca = x2[x2.contam == 0.2].groupby("pair").contam_actual.mean()
    check("4.2 realised rho at 20%, Boiler", ca.filter(like="Boiler").min(), 0.200)
    check("4.2 realised rho at 20%, two smallest pools", ca.min(), 0.154)
    rr = (au.pos_in + au.pos_out) / au.n_eval
    check("5.2.4 anomaly ratio range low", rr.min(), 0.020)
    check("5.2.4 anomaly ratio range high", rr.max(), 0.863)
    check("5.2.4 smallest pool", float(x2.n_pool_windows.min()), 13, 0)
    check("5.2.4 largest pool", float(x2.n_pool_windows.max()), 13738, 0)
    plv = rd("paper_suite/norm_tables/pair_level.csv")
    plv = plv[(plv.metric == "auroc_E2f") & plv.method.isin(["adapter_latent", "full_ft"])]
    pt = plv.pivot_table(index=["pair", "method", "seed"], columns="cond", values=["gain_rho0", "slope_0_20"])
    ret = []
    for q in ("gain_rho0", "slope_0_20"):
        dq = pt[q][["A", "V", "N0"]].sub(pt[q]["AV"], axis=0).abs()
        ret.append(dq.loc[["SMD_1-1to1-2", "MSL_P-10toP-11"]].max().max())
        ret.append(dq.loc[["Boiler_1to2", "Boiler_1to3"]]["V"].max())
    check("5.7 retraining alone, largest change in one seed", max(ret), 0.009)
    sm2 = plv.groupby(["pair", "method", "cond"])[["gain_rho0", "slope_0_20"]].mean()
    ret2 = []
    for q in ("gain_rho0", "slope_0_20"):
        u = sm2[q].unstack()
        dq = u[["A", "V", "N0"]].sub(u["AV"], axis=0).abs()
        ret2.append(dq.loc[["SMD_1-1to1-2", "MSL_P-10toP-11"]].max().max())
        ret2.append(dq.loc[["Boiler_1to2", "Boiler_1to3"]]["V"].max())
    check("5.7 retraining alone, largest change in seed means", max(ret2), 0.003)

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

    print("== Section 4.4  agreement between independent runs (reproducibility/S2_earlier_run_results.csv)")
    old = rd("reproducibility/S2_earlier_run_results.csv")
    K4 = ["pair", "seed", "method", "contam"]
    mm_ = v0[(v0.stage == "S2") & (folder(v0) == "S2_main")][K4 + ["auroc"]].merge(old[old.stage == "S2"][K4 + ["auroc"]], on=K4).dropna()
    dlt = (mm_.auroc_x - mm_.auroc_y).abs()
    check("4.4 cells compared", float(len(mm_)), 960, 0)
    check("4.4 share identical (%)", 100 * (dlt == 0).mean(), 91.9, 1)
    check("4.4 mean absolute deviation (x1e-4)", dlt.mean() * 1e4, 3.6, 1)
    check("4.4 maximum deviation (x1e-2)", dlt.max() * 1e2, 5.7, 1)
    lf = json.load(open(W / "jobs_out/final/S1_main/leakfix_summary.json"))["masks"]
    pools = sorted(x["n_clean"] for x in lf.values())
    check("4.4 smallest pool (XB1 target; hold-out overlaps the fit set when <= 20)", float(pools[0]), 13, 0)
    check("4.4 second smallest pool > 20", float(pools[1] > 20), 1.0, 0)

    print("== Supplementary S4  mask verification and sensitivity (supplementary_checks/)")
    pv = rd("supplementary_checks/pool_verify_summary.csv")
    check("S4 every per-run mask is a subset of the fixed mask (14 pairs x 5 levels)", float(pv.all_subset.all() and len(pv) == 70), 1.0, 0)
    sm = rd("supplementary_checks/slopes_masks.csv").set_index(["method", "mask", "rho"])
    bo = S2[S2.pair.str.startswith("Boiler")]
    for m in ("adapter_latent", "adapter_isca", "full_ft"):
        for col, mk in (("auroc", "E0"), ("auroc_nopool_temporal", "E2_cand")):
            check(f"S3 slope from stored window scores = v16 slope, {m}, {mk}, 0->0.2",
                  sm.loc[(m, mk, "0->0.2"), "mean"] - slope(bo, col, m, 0.0, 0.2), 0.0, 6)
    sa = rd("supplementary_checks/sensitivity_abc.csv")
    for tag, d in (("0", v0), ("L", vL), ("4L", v4)):
        Gg = gains(stage(d, "S1", S1SRC), "auroc_nopool_temporal")
        sb = sa[(sa.gap.astype(str) == tag) & (sa.variant == "B")].set_index("method")
        for m in ("adapter_latent", "full_ft"):
            check(f"S4 sensitivity variant B = Table 9, g={tag}, {m}", sb.loc[m, "mean"] - Gg[m].mean(), 0.0, 9)
    sc = sa[(sa.gap.astype(str) == "4L") & (sa.variant == "C")].set_index("method")
    check("S4 dilation at g=4L, full FT p", sc.loc["full_ft", "p"], 0.135)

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
