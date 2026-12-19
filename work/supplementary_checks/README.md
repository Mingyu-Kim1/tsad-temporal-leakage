# Supplementary checks (Supplementary Material, Sections S4 and S5)

Stored outputs of the scripts in `code/supplementary/`. The scripts read the per-window score dumps
(`jobs_out/final/*/scores_dump/*.npz`) or the raw benchmark files, which are not in the repository
because of their size; the CSV files here are their outputs. `tools/verify_paper_numbers.py` checks
the parts that can be recomputed from the stored results (slopes from window scores = v16 slopes,
sensitivity variant B = Table 9, subset property of the per-run masks).

| File | Script | Supplementary |
|---|---|---|
| `pool_verify_summary.csv`, `pool_verify_cells.csv` | `pool_verify.py` | Table S2 |
| `auroc_S1_masks.csv`, `auroc_S2_masks.csv`, `slopes_masks.csv`, `gains_rho0_masks.csv` | `pool_auroc.py` (needs `masks_<pair>.npz` from `pool_verify.py`) | Tables S3, S4 |
| `raw_data_audit.csv` | `raw_data_audit.py` (own loaders, no project code) | S4, raw-time check (122 identical windows, 129 offsets) |
| `sensitivity_abc.csv` | `sensitivity_abc.py` (runs on the stored results) | S4, treatments of SMAP_G-6toE-1 |
| `norm_scaler.csv` | `norm_scaler.py` | Table S7 |
| `div_check.csv` | `div_check.py` | Table S10 |

`pool_verify.py` applies E2(0) = E1 to SMAP_G-6toE-1 (`NO_SHARED_TIME_AXIS`), whose target training and
test splits cover different periods (Section 3.5 of the paper); for all other pairs the rule has no effect.
Pair names keep the code prefix: `MSL_G-6toE-1` is SMAP_G-6toE-1 of the paper.
Tables S5 and S6 are in `cliptest_out/`, Tables S8 and S9 are computed from `paper_suite/norm_tables/`.
Supplementary S6 (robot fleet) is not included (data under NDA).
