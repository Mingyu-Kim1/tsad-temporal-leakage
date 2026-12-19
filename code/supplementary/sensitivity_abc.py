"""sensitivity_abc.py - three treatments of SMAP_G-6toE-1 (MSL_G-6toE-1 in the result files) in E2 (Supplementary S4).

A: remove no window (E2 := no control) for this pair;
B: remove the 122 identical windows (E2(0) = E1, adopted in the paper; the v16 files);
C: dilate the identical windows as Algorithm 1 does for a shared time axis (radius g + L - 1); the rows for this
   pair are taken from the earlier rescoring files results_rescored{,_g2L,_g5L}.csv, which applied the dilation.
All other pairs use the v16 files (raw-time masks), so B reproduces Tables 8 and 9.
Same aggregation as tools/verify_paper_numbers.py (seed means per pair, gain vs no adaptation, Wilcoxon over 14 pairs).

    cd work && python ../code/supplementary/sensitivity_abc.py      # -> supplementary_checks/sensitivity_abc.csv
"""
import sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import verify_paper_numbers as v  # noqa: E402

P = "MSL_G-6toE-1"
rows = []
for tag, sfx in (("0", ""), ("L", "_g2L"), ("4L", "_g5L")):
    new = v.stage(pd.read_csv(f"results_rescored{sfx}_v16.csv", low_memory=False), "S1", v.S1SRC)
    old = v.stage(pd.read_csv(f"results_rescored{sfx}.csv", low_memory=False), "S1", v.S1SRC)
    for var in ("A", "B", "C"):
        d = new.copy()
        if var == "A":
            d.loc[d.pair == P, "auroc_nopool_temporal"] = d.loc[d.pair == P, "auroc"]
        if var == "C":
            o = old[old.pair == P].set_index(v.K)
            k = d.pair == P
            d.loc[k, "auroc_nopool_temporal"] = d.loc[k].set_index(v.K).index.map(o["auroc_nopool_temporal"]).to_numpy()
            d.loc[k, "frac_removed_temporal"] = float(o.frac_removed_temporal.iloc[0])
        G = v.gains(d, "auroc_nopool_temporal")
        for m in ("adapter_latent", "full_ft"):
            s = v.summ(G[m])
            rows.append(dict(gap=tag, variant=var, method=m, mean=s["mean"], median=s["median"], win=s["win"], loss=s["loss"],
                             worst=s["worst"], p=s["p"], G6_removed=0.0 if var == "A" else float(d[d.pair == P].frac_removed_temporal.iloc[0])))
R = pd.DataFrame(rows)
Path("supplementary_checks").mkdir(exist_ok=True)
R.to_csv("supplementary_checks/sensitivity_abc.csv", index=False)
pd.set_option("display.width", 200); print(R.round(4).to_string(index=False))
