"""make_paper_figures.py - data figures of the paper (manuscript v16, Fig. 3-7) from the stored results in work/.

    python run.py make_paper_figures.py              # writes work/figures_paper/Fig3..Fig7.png
    python run.py make_paper_figures.py --out figs

No retraining. Aggregation follows Section 4.3 of the paper (same rules as tools/verify_paper_numbers.py):
    Fig. 3  Boiler six pairs (five for full fine-tuning), S2, 3 seeds; windows IN / OUT of the pool span
            (mechanism_merged.csv)
    Fig. 4  E2(0) contamination curves on 13 pairs (Boiler_3to2 excluded), S2 run folders, 3 seeds
            (results_rescored_v16.csv; SMD pairs from their rerun with score dumps, results_rescored_smd_v16.csv)
    Fig. 5  Boiler test streams by temporal decile (seed 0): anomaly ratio and no-adaptation AUROC
    Fig. 6  pair-level gain vs no adaptation, E2(0), 14 pairs x 15 seeds (S1 run folders)
    Fig. 7  capacity ladder, 12 report pairs, 3 seeds (SWEEP_REPORT): mean with 95% bootstrap interval
            (code/a1_target_sensitivity.py) and worst observed loss
Fig. 1 and Fig. 2 are schematic drawings made separately.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import matplotlib
import matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

FIELD = ("PB", "XB", "Sim")
K = ["stage", "pair", "seed", "method", "contam"]
S1SRC = {"S1_main", "MSL_S1", "BOILER6_S1"}
S2SRC = {"S2_main", "MSL_S2", "BOILER6_S2", "S2_dump_main"}
TIE = 1e-4
NICE = {"source_only": "No adaptation", "adapter_latent": "Adapter (latent, 1%)",
        "adapter_isca": "Adapter + self-refine", "adapter_input": "Adapter (input)",
        "adapter_output": "Adapter (output)", "full_ft": "Full fine-tuning"}
COL = {"source_only": "#7f7f7f", "adapter_latent": "#1f77b4", "adapter_isca": "#2ca02c",
       "adapter_input": "#9467bd", "adapter_output": "#ff7f0e", "full_ft": "#d62728"}
CURVE = ["source_only", "adapter_latent", "adapter_isca", "full_ft"]
plt.rcParams.update({"font.size": 8, "figure.dpi": 300, "savefig.bbox": "tight"})


def folder(d):
    return d["__src"].astype(str).str.replace("\\", "/", regex=False).str.split("/").str[-2]


def e2(d: pd.DataFrame) -> pd.Series:
    """E2 with the paper's fill rule: only pairs where the mask removes nothing fall back to E0."""
    zero = d.groupby("pair")["frac_removed_temporal"].transform("max").fillna(0) <= 1e-12
    return pd.Series(np.where(zero & d["auroc_nopool_temporal"].isna(), d["auroc"],
                              d["auroc_nopool_temporal"]), index=d.index)


def load_s1():
    d = pd.read_csv("results_rescored_v16.csv", low_memory=False)
    d = d[(d.stage == "S1") & folder(d).isin(S1SRC) & ~d.pair.str.startswith(FIELD)].drop_duplicates(K)
    return d.assign(m=e2(d))


def load_s2():
    d = pd.read_csv("results_rescored_v16.csv", low_memory=False)
    d = d[(d.stage == "S2") & folder(d).isin(S2SRC) & ~d.pair.str.startswith(FIELD)].copy()
    d["_dump"] = folder(d) == "S2_dump_main"            # Boiler reruns with score dumps replace their S2_main rows
    d = d.sort_values("_dump", ascending=False).drop_duplicates(K).drop(columns="_dump")
    smd = pd.read_csv("results_rescored_smd_v16.csv", low_memory=False)
    d = pd.concat([d[~d.pair.str.startswith("SMD")], smd[[c for c in smd.columns if c in d.columns]]])
    return d.assign(m=e2(d))


def pair_gains(d):
    """Gain vs no adaptation within each (pair, seed) cell valid for both, then mean over seeds."""
    c = d.pivot_table(index=["pair", "seed"], columns="method", values="m")
    return c.sub(c["source_only"], axis=0).drop(columns="source_only").groupby(level=0).mean()


def bootstrap_ci(g):
    """95% bootstrap interval over pairs, computed by code/a1_target_sensitivity.py (fixed RNG)."""
    here = Path(__file__).resolve().parent
    with tempfile.TemporaryDirectory() as t:
        x = g.stack().rename("gain").reset_index()
        x.columns = ["pair", "method", "gain"]
        x.to_csv(Path(t) / "g.csv", index=False)
        subprocess.run([sys.executable, str(here / "a1_target_sensitivity.py"), "--gains", str(Path(t) / "g.csv"),
                        "--out", t], check=True, capture_output=True)
        a = pd.read_csv(Path(t) / "a1_aggregate.csv")
    return a[a.unit == "pair"].set_index("method")[["ci_lo", "ci_hi"]]


def fig3(out):
    """Fig. 3: AUROC at rho = 0 and 40% in windows overlapping (a) / disjoint from (b) the pool.
    Cells (pair, seed) valid at both levels, as in Table 4; labels are changes computed before rounding."""
    m = pd.read_csv("mechanism_merged.csv", low_memory=False)
    m = m[m.pair.str.startswith("Boiler") & (m.stage == "S2")]
    rc = {"font.family": "DejaVu Sans", "font.size": 15, "savefig.bbox": "standard"}
    with plt.rc_context(rc):
        _fig3(m, out)


def _fig3(m, out):
    fig, ax = plt.subplots(1, 2, figsize=(9.6, 4.3), sharey=True)
    res = {}
    for meth in CURVE:
        for k, col in enumerate(["auroc_in", "auroc_out"]):
            p = m[m.method == meth].pivot_table(index=["pair", "seed"], columns="contam", values=col)[[0.0, 0.4]].dropna()
            res[(meth, k)] = (p[0.0].mean(), p[0.4].mean(), (p[0.4] - p[0.0]).mean())
            y0, y1, dl = res[(meth, k)]
            ax[k].plot([0, 40], [y0, y1], "o-", ms=8, lw=2.5, color=COL[meth], label=NICE[meth])
    for k in (0, 1):
        # labels stacked in the order of the end points, at least 0.03 apart
        order = sorted(CURVE, key=lambda mm: -res[(mm, k)][1])
        ys, last = [], None
        for mm in order:
            y = res[(mm, k)][1]
            if last is not None and last - y < 0.03:
                y = last - 0.03
            ys.append(y); last = y
        for mm, y in zip(order, ys):
            ax[k].text(46, y, f"{res[(mm, k)][2]:+.3f}", color=COL[mm], va="center", fontsize=15)
        ax[k].set_xticks([0, 40]); ax[k].set_xlim(-25, 65); ax[k].set_ylim(0.40, 0.85)
        ax[k].set_yticks(np.arange(0.40, 0.851, 0.05)); ax[k].yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.2f"))
        ax[k].grid(axis="y", color="0.85"); ax[k].spines[["top", "right"]].set_visible(False)
    ax[1].tick_params(labelleft=False)
    ax[0].set_ylabel("AUROC")
    ax[0].text(-20, 0.84, "Boiler, 6 pairs (full fine-tuning: 5)", color="0.4", va="top", fontsize=15)
    ax[0].legend(frameon=False, loc="lower left", bbox_to_anchor=(0.0, -0.03), fontsize=15, labelspacing=0.3)
    fig.subplots_adjust(left=0.105, right=0.975, top=0.97, bottom=0.27, wspace=0.08)
    fig.text(0.54, 0.13, "Injection level ρ (%)", ha="center", fontsize=16)
    for k, t in enumerate(("(a) IN: windows overlapping the pool", "(b) OUT: windows disjoint from the pool")):
        b_ = ax[k].get_position()
        fig.text((b_.x0 + b_.x1) / 2, 0.015, t, ha="center", fontsize=14)
    fig.savefig(out / "Fig3_in_out.png", dpi=300)
    plt.close(fig)


def fig4(out):
    d = load_s2()
    d = d[d.pair != "Boiler_3to2"]                    # full fine-tuning failed at rho > 0 (Section 5.6)
    per = d.groupby(["method", "contam", "pair"])["m"].mean()
    fig, ax = plt.subplots(figsize=(3.6, 2.6))
    for meth in CURVE:
        y = per[meth].groupby(level=0).mean()
        ax.plot(y.index * 100, y.values, "o-", ms=3, color=COL[meth], label=NICE[meth])
    ax.set_xlabel("Anomaly injection level ρ (% of clean windows)"); ax.set_ylabel("AUROC (leakage-controlled)")
    ax.text(0.98, 0.97, f"n = {d.pair.nunique()} pairs, 3 seeds", transform=ax.transAxes, ha="right", va="top", fontsize=6)
    ax.legend(frameon=False, fontsize=6, ncol=2, loc="lower center")
    fig.savefig(out / "Fig4_contamination_controlled.png"); plt.close(fig)


def fig5(out):
    d = pd.read_csv("diagnose_out/D2_auroc_by_time_decile.csv")
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.6))
    tg = {"1": ["Boiler_2to1", "Boiler_3to1"], "2": ["Boiler_1to2", "Boiler_3to2"], "3": ["Boiler_1to3", "Boiler_2to3"]}
    w = 0.27
    for k, (t, ps) in enumerate(tg.items()):
        r = d[d.pair == ps[0]].sort_values("decile")
        ax[0].bar(r.decile + (k - 1) * w, r.anom_ratio * 100, width=w, label=f"target {t} ({', '.join(p[7:] for p in ps)})")
    ax[0].set_xlabel("Decile of the target test stream (1 = earliest)"); ax[0].set_ylabel("Window-level anomaly ratio (%)")
    ax[0].legend(frameon=False, fontsize=6); ax[0].set_title("(a) anomaly ratio per decile", fontsize=8)
    for p, r in d.groupby("pair"):
        r = r.sort_values("decile").dropna(subset=["auroc"])
        ax[1].plot(r.decile, r.auroc, "o-" if p[-1] in "12" else "o--", ms=2.5, label=p[7:])
    ax[1].set_xlabel("Decile of the target test stream"); ax[1].set_ylabel("AUROC within the decile")
    ax[1].legend(frameon=False, fontsize=6, ncol=2); ax[1].set_title("(b) no-adaptation AUROC per decile (seed 0)", fontsize=8)
    fig.savefig(out / "Fig5_boiler_deciles.png"); plt.close(fig)


def fig6(out):
    g = pair_gains(load_s1())
    meths = ["adapter_input", "adapter_isca", "adapter_latent", "adapter_output", "full_ft"]
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    rng = np.random.default_rng(0)
    for i, meth in enumerate(meths):
        y = g[meth].dropna().values
        ax.scatter(i + rng.uniform(-0.12, 0.12, y.size), y, s=9, color=COL[meth], alpha=0.85)
        ax.hlines(np.median(y), i - 0.25, i + 0.25, color="k", lw=1.2)
        ax.hlines(y.mean(), i - 0.25, i + 0.25, color="k", lw=0.8, ls=":")
        ax.annotate(f"worst {y.min():+.3f}", (i, y.min()), xytext=(0, -9), textcoords="offset points",
                    ha="center", fontsize=6)
    ax.axhline(0, color="0.6", lw=0.6)
    ax.set_xticks(range(len(meths)), [NICE[m].replace(" (", "\n(") for m in meths], fontsize=6)
    ax.set_ylabel("ΔAUROC vs no adaptation (per pair)")
    ax.set_title("solid = median, dotted = mean, n = 14 pairs, 15 seeds", fontsize=7)
    fig.savefig(out / "Fig6_pair_gains.png"); plt.close(fig)


def fig7(out):
    d = pd.read_csv("results_rescored_v16.csv", low_memory=False)
    d = d[(d.stage == "SW") & (folder(d) == "SWEEP_REPORT")].drop_duplicates(K)
    d = d.assign(m=e2(d))
    g = pair_gains(d)
    ci = bootstrap_ci(g)
    params = d[d.method != "source_only"].groupby("method").trainable_params.max()
    order = params.sort_values().index
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    y = np.arange(len(order))
    mean = g[order].mean()
    ax.errorbar(mean, y, xerr=[mean - ci.loc[order, "ci_lo"], ci.loc[order, "ci_hi"] - mean], fmt="o",
                color="#1f77b4", ms=3, capsize=2, label="mean ΔAUROC [95% bootstrap interval]")
    ax.scatter(g[order].min(), y, marker="v", color="#d62728", s=14, label="worst observed loss (12 pairs)")
    for yy, m in zip(y, order):
        x = g[m].dropna()
        ax.text(1.0, yy, f"{int((x > TIE).sum())}/{int((x < -TIE).sum())}", transform=ax.get_yaxis_transform(),
                ha="right", va="center", fontsize=6)
    ax.set_yticks(y, [f"{m.split('_')[0]} ({int(params[m]):,})" for m in order], fontsize=6)
    ax.axvline(0, color="0.6", lw=0.6)
    ax.set_xlabel("ΔAUROC vs no adaptation (leakage-controlled, 12 pairs)")
    ax.legend(frameon=False, fontsize=6, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2)
    fig.savefig(out / "Fig7_capacity.png"); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="figures_paper")
    out = Path(ap.parse_args().out); out.mkdir(parents=True, exist_ok=True)
    for f in (fig3, fig4, fig5, fig6, fig7):
        f(out); print(f"[ok] {f.__name__}")
    print(f"[done] {out.resolve()}")


if __name__ == "__main__":
    main()
