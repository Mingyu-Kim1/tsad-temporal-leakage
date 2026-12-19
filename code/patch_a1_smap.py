"""Rebuild the SMAP_G-6toE-1 row of work/tables_final/A1_leakage_audit.csv from the raw-time masks.

The row written by final_95_final_analysis.py comes from mechanism_rows.csv, which predates the
raw-time masks: there E2(0) dilated the 122 identical windows of SMAP_G-6toE-1 (repeated content,
not a shared time segment) and removed 797 windows. The experiments and the paper use E2(0) = E1
for this pair (Section 3.5), i.e. only the 122 identical windows are removed. This script takes
the kept positives/negatives at g = 0 from time_mask_check.csv (written by make_time_masks.py) and
the total number of positive windows from the existing A1 row, and rewrites that one row.
(The pair is named MSL_G-6toE-1 in the result files; it uses SMAP channels.)

usage:  cd work && python ../code/patch_a1_smap.py
"""
import pandas as pd

PAIR = "MSL_G-6toE-1"
a1 = pd.read_csv("tables_final/A1_leakage_audit.csv", encoding="utf-8-sig")
tm = pd.read_csv("time_mask_check.csv")
t = tm[(tm.pairs == PAIR) & (tm.g == 0)].iloc[0]
i = a1.index[a1.pair == PAIR][0]
r = a1.loc[i]
n_pos = int(r.pos_in + r.pos_out)                    # positive windows in the evaluation set
assert int(t.n_eval) == int(r.n_eval)
n_in = int(t.e2_removed); n_out = int(r.n_eval) - n_in
pos_out = int(t.pos_kept); pos_in = n_pos - pos_out
assert n_out - pos_out == int(t.neg_kept)
vals = dict(r)
vals.update(n_in=n_in, n_out=n_out, pos_in=pos_in, pos_out=pos_out, frac_win_leaked=repr(float(n_in / r.n_eval)),
            frac_pos_leaked=repr(float(pos_in / n_pos)), pos_kept=pos_out, neg_kept=n_out - pos_out)
line = ",".join(str(vals[c]) for c in a1.columns)
# rewrite only this line; every other line is kept byte for byte
raw = open("tables_final/A1_leakage_audit.csv", "rb").read().decode("utf-8")
eol = "\r\n" if "\r\n" in raw else "\n"
out = [line if ln.split(",")[0] == PAIR else ln for ln in raw.split(eol)]
open("tables_final/A1_leakage_audit.csv", "wb").write(eol.join(out).encode("utf-8"))
print(line)
