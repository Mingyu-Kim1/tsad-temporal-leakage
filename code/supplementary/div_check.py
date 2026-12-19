"""Where are the extreme windows of the reference pool, and do they fall in the fit (80%) or hold-out (20%) part?
Pool reconstruction replicates exp3_final.make_pool with the same RNG (seed*991 + int(rho*100)).
Compares Boiler_3to2 (full FT failed at every rho>0 cell) with the other Boiler pairs (no failures)."""
import os, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]
WORK = Path(os.environ.get("AD_WORK", ROOT / "work")); os.environ["AD_WORK"] = str(WORK); os.chdir(WORK)
OUT = WORK / "supplementary_checks"; OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / "code"))
import exp1_benchmark as B, exp9_unified as E9, final_20_run as F
from exp3_final import make_pool
F.register_boiler(str(WORK / "boiler_extra_derived.json"))
rows = []
for pair in ["Boiler_1to2", "Boiler_1to3", "Boiler_2to1", "Boiler_2to3", "Boiler_3to1", "Boiler_3to2"]:
    D = E9.prepare(pair, None)
    for rho in [0.0, 0.05, 0.1, 0.2, 0.4]:
        for seed in [0, 1, 2]:
            rng = np.random.default_rng(seed * 991 + int(rho * 100))
            pool, gt = make_pool(D, rho, "real" if len(D["anom"]) else "synth", rng)
            cut = max(int(len(pool) * .8), 1)
            mx = np.abs(pool).reshape(len(pool), -1).max(1)
            fit, hold = mx[:cut], mx[cut:]
            rows.append(dict(pair=pair, rho=rho, seed=seed, n_pool=len(pool), pool_max=mx.max(),
                             fit_max=fit.max(), hold_max=hold.max() if len(hold) else np.nan,
                             fit_n_gt1e3=int((fit > 1e3).sum()), hold_n_gt1e3=int((hold > 1e3).sum()),
                             fit_n_gt1e5=int((fit > 1e5).sum()), hold_n_gt1e5=int((hold > 1e5).sum())))
    # position of extreme windows in the time-ordered clean pool
    mxc = np.abs(D["clean"]).reshape(len(D["clean"]), -1).max(1)
    pos = np.flatnonzero(mxc > 1e3)
    print(pair, "clean N", len(mxc), "windows >1e3 at relative position", np.round(pos / len(mxc), 3)[:20], "n", len(pos),
          "| >1e5:", np.round(np.flatnonzero(mxc > 1e5) / len(mxc), 3)[:20], flush=True)
df = pd.DataFrame(rows)
df.to_csv(OUT / "div_check.csv", index=False)
pd.set_option("display.width", 250)
print(df.groupby(["pair", "rho"])[["pool_max", "fit_max", "hold_max", "fit_n_gt1e3", "hold_n_gt1e3", "fit_n_gt1e5", "hold_n_gt1e5"]].agg(["min", "max"]).round(1).to_string())
