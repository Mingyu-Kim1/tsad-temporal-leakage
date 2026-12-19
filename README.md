# Adaptation–evaluation temporal leakage in cross-domain time-series anomaly detection

Code and stored results for

> M. Kim, S. Song. *Adaptation–evaluation temporal leakage in cross-domain time-series anomaly detection: Reassessing contamination robustness and adaptation strategies for fleet condition monitoring.* Manuscript prepared for submission to *Reliability Engineering & System Safety*.

When a sliding-window anomaly detector is adapted to a target unit with a small reference pool, the pool and the evaluation windows can share time spans even though they differ as arrays (e.g. adaptation stride 5, evaluation stride 1). This repository provides

1. **`leakage_audit/`** — a standalone, NumPy-only implementation of the audit and control used in the paper (exact-match control E1, time-span control E2(g), evaluability check). It does not depend on the experiment code and can be applied to any windowed experiment.
2. **`code/`** — the full experiment and analysis pipeline.
3. **`work/`** — the stored results from which the tables and figures of the paper are computed, and **`tools/verify_paper_numbers.py`**, which recomputes Tables 3–14, the reproducible parts of Supplementary S1 and S4, and selected values reported in the text (472 checks).

**Release `v1.0` (tag `v1.0-ress`) corresponds to the manuscript prepared for submission to *Reliability Engineering & System Safety* (December 2026).** Files with the suffix `_v16` are the results used for that manuscript. Earlier commits on `main` give different values for some pairs (see *Changes from earlier versions* below).

## Main results

Leakage-controlled adaptation gain, E2(0), 14 scorable pairs x 15 seeds (Table 8 of the paper; recomputed by `tools/verify_paper_numbers.py`).

| Method | Trainable params | Mean ΔAUROC [95% CI] | Median | Win / tie / loss | Worst observed loss | Wilcoxon p |
|---|---|---|---|---|---|---|
| Adapter (input) | 1,332–3,607 | +0.008 [0.004, 0.013] | +0.006 | 11 / 2 / 1 | −0.0003 | 0.002 |
| **Adapter (latent, 1%)** | 8,352 | **+0.036** [0.012, 0.066] | +0.009 | 11 / 2 / 1 | **−0.022** | 0.007 |
| Adapter + self-refine | 8,352 | +0.031 [0.012, 0.052] | +0.007 | 10 / 2 / 2 | −0.008 | 0.013 |
| Adapter (output) | 1,332–3,607 | +0.032 [−0.053, 0.112] | +0.042 | 10 / 0 / 4 | −0.352 | 0.153 |
| Full fine-tuning | 825,188–852,243 | +0.090 [0.022, 0.162] | +0.062 | 10 / 1 / 3 | −0.102 | 0.035 |

Leakage audit (Table 3): adaptation and evaluation windows share time spans in 15 of 23 pairs, and 9 of these have no scorable windows left after control. Without control, the contamination slope of full fine-tuning on Boiler (ρ 0 → 20%) is −0.312; under time-span control it is −0.002 (Table 7).

## Quick start

```bash
pip install -r requirements.txt
python -m pytest tests -q                  # leakage_audit tests (reproduces the Boiler audit counts)
python tools/verify_paper_numbers.py       # recompute the paper's numbers from work/ (no GPU, seconds)
```

### Using the leakage audit on your own experiment

```python
import numpy as np
from leakage_audit import window_starts, audit, span_keep

L = 100
pool = window_starts(n_train, L, stride=5)     # adaptation windows (start indices)
ev   = window_starts(n_test,  L, stride=1)     # evaluation windows on the same time axis
r = audit(pool, ev, L, y_window=y_eval, gap=0) # E1 / E2(0) removal, leaked anomaly share, evaluability
keep = span_keep(pool, ev, L, gap=L)           # E2(g) mask with purge gap g = L
print(r.to_dict())
```

`span_keep` compares time spans directly and works for any strides and window lengths. `dilation_keep` is the fast path of Algorithm 1 (evaluation stride 1, pool windows on the same start grid); both give identical masks whenever both apply.

## Repository layout

```
run.py                  runs a script from code/ with work/ as the working directory
code/paths.py           all paths and the seed convention in one place
code/                   pipeline (kept flat because of module imports)
leakage_audit/          standalone audit (Algorithm 1)
tests/                  tests for leakage_audit
tools/verify_paper_numbers.py
work/                   working directory: stored results (data/ is not included)
```

## Reproducing the experiments

Download the public datasets into `work/data/` as described in `work/data/README.md` (XJTU-SY, PHM 2012 / PRONOSTIA, the preprocessed Boiler release of Cai et al. 2021, SMD, MSL/SMAP), then

```bash
python run.py preprocess_xjtu_sy.py
python run.py final_20_run.py --plan            # list the jobs
python run.py --kmp final_20_run.py --all       # experiments (--kmp: Windows OpenMP workaround)
bash tools/run_v16.sh                           # E1 / E2(g) on raw time indices, g = 0, L, 4L (no training)
python run.py make_paper_figures.py             # data of Fig. 3-7 from the stored results
```

`tools/run_v16.sh` needs the score dumps written by the runs (`jobs_out/final/*/scores_dump`), which are not in the repository because of their size; its outputs are stored in `work/` and checked by `tools/verify_paper_numbers.py`.

| Paper | Script (`code/`) | Stored result (`work/`) |
|---|---|---|
| Table 3 (leakage audit) | `make_time_masks.py`, `final_36_rescore_timeidx.py`, `leakage_audit/` | `rescore_summary_v16.csv`, `time_mask_check.csv`, `tables_final/A1_leakage_audit.csv` (also Table S1; its SMAP_G-6toE-1 row is rebuilt from the raw-time masks by `patch_a1_smap.py`) |
| Table 4, Fig. 3 (IN / OUT of the pool span) | `final_45_leakage_mechanism.py` | `mechanism_merged.csv` |
| Tables 5–7 (slopes, gains by definition) | `final_36_rescore_timeidx.py` | `results_rescored_v16.csv` (S2 and S1 run folders) |
| Table 8, Fig. 6 (gain at ρ = 0) | `final_36_rescore_timeidx.py`, `a1_target_sensitivity.py` (CI) | `results_rescored_v16.csv` (S1) |
| Table 9 (purge gap g = 0, L, 4L) | `final_36_rescore_timeidx.py --gap-mult 1/2/5` | `results_rescored{,_g2L,_g5L}_v16.csv`, `rescore_summary*_v16.csv` |
| Fig. 4, Section 5.5 slopes by g (13 pairs) | `final_36_rescore_timeidx.py` on the SMD rerun | `results_rescored*_v16.csv` + `results_rescored*_smd_v16.csv`, `jobs_out/final/S2_dump_smd/` |
| Table 10 (robustness) | `a1_target_sensitivity.py`, `a2_detector_valid_subset.py` | `results_rescored_v16.csv` (S1) |
| Table 11 (ranking region) | `a4_rank_v16.py` | `results_a4_v16/` |
| Table 12, Fig. 7 (capacity) | `final_70_sweep.py` | `results_rescored_v16.csv` (`SWEEP_REPORT`), tuning: `SWEEP_TUNE` |
| Table 13 (TranAD, USAD) | `run_all_xjtu_fixed.py` (stage S5), `tranad_model.py`, `usad_model.py`, `s5_rescore_v16.py` | `results_rescored_v16.csv` (`S5_baseline`), `s5_rescored_v16.csv` |
| Section 5.4 (matched subsample) | `s2_matched.py` (`--time-masks time_masks.npz`) | Boiler: `results_s2/`; SMAP_G-6toE-1: `results_s2_v16/` |
| Table 14, Section 5.7 (scaler 2 × 2: AV / A / V / N0) | `paper_suite/norm_worker.py`, `paper_suite/norm_analyze.py` | `paper_suite/norm_tables/`, `cliptest_out/` |
| Section 4.3 (two-level bootstrap) | `two_level_bootstrap.py` | `two_level_bootstrap.csv` |
| Section 4.4 (agreement between independent runs) | — | `reproducibility/S2_earlier_run_results.csv` (S2 rows of an earlier full run) compared with `S2_main` |
| Section 4.4 (rerun with the public code) | `paper_suite/repro.py` | `paper_suite/repro/repro_summary.csv` |
| Supplementary S4 (Tables S2–S4, raw-time check, sensitivity) | `supplementary/` | `supplementary_checks/` (see its README) |
| Supplementary S5 (Tables S5–S10) | `paper_suite/norm_*.py`, `supplementary/norm_scaler.py`, `supplementary/div_check.py` | `cliptest_out/`, `paper_suite/norm_tables/`, `supplementary_checks/` |
| Fig. 5 (deciles) | `final_65_diagnose.py` | `diagnose_out/` |
| Fig. 3–7 (drawing) | `make_paper_figures.py` | `figures_paper/` (generated) |

Not included: Section 5.8 / Table 15 and Supplementary S6 (robot fleet, data under NDA). The scripts in `code/paper_suite/` were run from a copy of this repository on the experiment machine (paths in `common.py`); their outputs are stored as listed.

### Conventions needed to reproduce the reported values

- Primary metric `auroc_nopool_temporal` = E2(0); E1 = `auroc_nopool_exact`; E0 = `auroc`. In pairs where the mask removes nothing, a missing E1/E2 cell equals E0 and is filled with `auroc`; missing cells of pairs with removed windows are excluded, not filled.
- Every difference (method − no adaptation, ρ1 − ρ0) is formed within each (pair, seed) cell valid for both terms, then averaged over seeds; statistics are computed over pairs. Ties: |ΔAUROC| ≤ 1e-4.
- Run folders (column `__src`): S1 = `S1_main`, `MSL_S1`, `BOILER6_S1`; S2 = `S2_main`, `MSL_S2`, `BOILER6_S2`, with the rows of `S2_dump_main` (Boiler_1to2, 2to3, 3to1 rerun with score dumps) replacing the corresponding `S2_main` rows. For g = L and 4L the four SMD pairs of S2 come from `S2_dump_smd`, whose AUROC equals `S2_main` in all 240 cells.
- Seeds: S1 0–14; S2, S5 and the capacity sweep 0–2 (`code/paths.py`).
- `_g2L` / `_g5L` files correspond to purge gaps g = L and g = 4L.
- Pair names keep the original code prefix: `MSL_G-6toE-1` and `MSL_G-6toE-13` are the SMAP pairs of the paper.
- `adapter_latent` is the proposed configuration; `adapter_isca` is "Adapter + self-refine" in the paper.

### Changes from earlier versions

E1 and E2(g) are now computed by `final_36_rescore_timeidx.py` from masks built on raw time indices (`make_time_masks.py`). Earlier versions of this repository used `final_35_rescore.py`, which dilated window-hash matches; that gives the same masks for Boiler but treated the 122 repeated windows of SMAP_G-6toE-1 as a shared time span (797 windows). The files `results_rescored.csv`, `core_results_seed15/` and `tables_final/` (except `A1_leakage_audit.csv`) are kept for traceability but are not the source of the reported numbers; `code/check_v16_rescore.py` shows that the two rescorings agree in every S1 cell outside SMAP_G-6toE-1.

## Data availability

The piping-system data of the sim-to-real pair and the robot-fleet data of Section 5.8 were provided under non-disclosure agreements and are not included, nor is the channel correspondence. The sim-to-real pair is non-evaluable under time-span control and does not enter the main results. All other datasets are public.

## Environment

Python 3.13, PyTorch 2.11 (CUDA 12.8) on Windows for the experiments; the verification and figure scripts need only NumPy, pandas, SciPy and Matplotlib. See `requirements.txt`.

## Pre-trained models

Model checkpoints are not included because of their size. All stored results in `work/` can be verified without them, and the checkpoints are regenerated by `final_20_run.py` (backbones are cached under each job's output folder).

## Citation

```bibtex
@article{kim2026temporalleakage,
  title   = {Adaptation--evaluation temporal leakage in cross-domain time-series anomaly detection: Reassessing contamination robustness and adaptation strategies for fleet condition monitoring},
  author  = {Kim, Mingyu and Song, Seunghwan},
  journal = {Reliability Engineering \& System Safety},
  note    = {Manuscript prepared for submission},
  year    = {2026}
}
```

## License

MIT (see `LICENSE`).
