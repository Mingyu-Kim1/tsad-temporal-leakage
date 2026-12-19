"""Scaler fitted under the four settings (AV, A, V, N0), replicating norm_worker._fit_rows. Which pairs actually change?"""
import os, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]
WORK = Path(os.environ.get("AD_WORK", ROOT / "work")); os.environ["AD_WORK"] = str(WORK); os.chdir(WORK)
OUT = WORK / "supplementary_checks"; OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / "code"))
import exp1_benchmark as B, exp9_unified as E9, final_20_run as F
F.register_boiler(str(WORK / "boiler_extra_derived.json"))
import exp4_final as E4
E4.register_msl_pairs([("P-10", "P-11")])
rows = []
for pair in ["Boiler_1to2", "Boiler_1to3", "Boiler_2to1", "Boiler_2to3", "Boiler_3to1", "Boiler_3to2", "SMD_1-1to1-2", "MSL_P-10toP-11"]:
    cfg = B.BENCH_PAIRS[pair]; S, T = B.load_pair(cfg)
    x, lab = S["train"], np.asarray(S["train_label"]).astype(int); n = len(x)
    keep = B.win_healthy(lab == 0, E9.W_BENCH, E9.STRIDE); kidx = np.flatnonzero(keep)
    ntr = int(len(kidx) * .8); end_fit = int(kidx[max(ntr - 1, 0)] * E9.STRIDE + E9.W_BENCH)
    t = np.arange(n); fits = {}
    for cond in ["AV", "A", "V", "N0"]:
        use = np.ones(n, bool)
        if cond in ("A", "N0"): use &= t < end_fit
        if cond in ("V", "N0"): use &= lab == 0
        lo, hi = x[use].min(0), x[use].max(0); fits[cond] = (lo, hi, use)
    lo0, hi0, _ = fits["AV"]
    for cond in ["AV", "A", "V", "N0"]:
        lo, hi, use = fits[cond]
        rng = np.where(hi - lo == 0, 1, hi - lo)
        tt = (T["train"] - lo) / np.where(hi - lo == 0, 1e-12, hi - lo) if False else None
        sc = B.MinMax().fit(x[use])
        ttr, tte = sc(T["train"]), sc(T["test"])
        rows.append(dict(pair=pair, cond=cond, rows_used=use.mean(), n_changed_channels=int(((lo != lo0) | (hi != hi0)).sum()),
                         max_rel_range_change=float(np.max(np.abs((hi - lo) - (hi0 - lo0)) / np.maximum(hi0 - lo0, 1e-12))),
                         tgt_train_max=float(np.abs(ttr).max()), eval_max=float(np.abs(tte).max())))
df = pd.DataFrame(rows); df.to_csv(OUT / "norm_scaler.csv", index=False)
pd.set_option("display.width", 200); print(df.round(4).to_string(index=False))
