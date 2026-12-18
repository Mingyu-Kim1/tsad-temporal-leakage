"""check_v16_rescore.py (manuscript v16) - sanity check after the raw-time rescoring.

Compares E2(0) of the new rescoring with core_results_seed15/results_rescored.csv (hash-based masks)
cell by cell on the S1 run folders. The two must agree everywhere except SMAP_G-6toE-1
(MSL_G-6toE-1 in the files): its 122 removed windows are identical arrays from a repeated pattern,
which the hash masks dilated as if they were a shared time span (797 windows) and the raw-time
masks do not (Section 3.3 of the paper).

    python run.py check_v16_rescore.py results_rescored_v16.csv core_results_seed15/results_rescored.csv
"""
import sys

import pandas as pd

K = ["stage", "pair", "seed", "method", "contam"]
S1SRC = {"S1_main", "MSL_S1", "BOILER6_S1"}
new0, old0 = sys.argv[1], sys.argv[2]
a = pd.read_csv(new0, low_memory=False)
b = pd.read_csv(old0, low_memory=False)
a = a[(a.stage == "S1") & a["__src"].astype(str).str.replace("\\", "/", regex=False).str.split("/").str[-2].isin(S1SRC)]
m = b.merge(a[K + ["auroc_nopool_temporal"]], on=K, suffixes=("", "_new"))
ev = ~m.pair.str.startswith(("PB", "XB", "Sim"))
both = m[ev & m.auroc_nopool_temporal.notna() & m.auroc_nopool_temporal_new.notna()]
d = (both.auroc_nopool_temporal - both.auroc_nopool_temporal_new).abs()
rest = d[both.pair != "MSL_G-6toE-1"]
print(f"S1 cells compared: {len(both)}; outside SMAP_G-6toE-1: {len(rest)}, max |diff| = {rest.max():.3g} (must be 0)")
print(f"SMAP_G-6toE-1: max |diff| = {d[both.pair == 'MSL_G-6toE-1'].max():.3g} (differs by design)")
sys.exit(0 if rest.max() == 0 else 1)
