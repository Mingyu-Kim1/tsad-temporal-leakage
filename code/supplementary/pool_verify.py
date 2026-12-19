"""Actual-pool overlap and removal-rate verification (professor feedback 2, 2026-11-24).

For every evaluable pair, injection level rho and seed used in the paper, rebuild the reference pool
exactly as exp3_final.make_pool does (same rng: default_rng(seed*991 + int(rho*100))), and compare
  (a) the candidate-based masks used in the paper (pool candidates C u A of the target training split), with
  (b) masks built from the windows actually placed in the pool.
E1 = exact array match; E2(g=0) = time-span overlap (dilation of exact-match positions by L-1).
For synthetic injection the injected window is a perturbed copy of clean[j]; its time span is that of clean[j],
so E2 uses the unperturbed source window, whereas E1 uses the perturbed array (it cannot match).
Outputs: removal rates, leaked-anomaly shares, coverage (actual subset of candidate) per cell.
"""
import os, sys, json, hashlib
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]
WORK = Path(os.environ.get("AD_WORK", ROOT / "work")); os.environ["AD_WORK"] = str(WORK); os.chdir(WORK)
CODE = ROOT / "code"; sys.path.insert(0, str(CODE))
OUT = WORK / "supplementary_checks"; OUT.mkdir(parents=True, exist_ok=True)

import exp1_benchmark as B  # noqa
import exp9_unified as E9   # noqa
import final_20_run as F    # noqa

F.register_boiler(str(WORK / "boiler_extra_derived.json"))
import exp4_final as E4  # noqa
E4.register_msl_pairs([("G-6", "E-1"), ("G-6", "E-13"), ("P-10", "P-11"), ("P-11", "P-10")])

PAIRS = ["Boiler_1to2", "Boiler_1to3", "Boiler_2to1", "Boiler_2to3", "Boiler_3to1", "Boiler_3to2",
         "MSL_G-6toE-1", "MSL_G-6toE-13", "MSL_P-10toP-11", "MSL_P-11toP-10",
         "SMD_1-1to1-2", "SMD_1-2to1-1", "SMD_2-1to2-2", "SMD_3-1to3-2"]
RHOS = [0.0, 0.05, 0.1, 0.2, 0.4]
NO_SHARED_TIME_AXIS = {"MSL_G-6toE-1"}   # target train/test splits cover different periods (Section 3.5)


def hashes(a):
    a = np.ascontiguousarray(np.asarray(a, dtype=np.float32))
    f = a.reshape(len(a), -1)
    return np.array([hashlib.blake2b(f[i].tobytes(), digest_size=16).digest() for i in range(len(f))], dtype=object)


def dilate(mask, r):
    n = mask.size; diff = np.zeros(n + 1, np.int32); idx = np.flatnonzero(mask)
    if idx.size == 0: return mask.copy()
    np.add.at(diff, np.maximum(idx - r, 0), 1); np.add.at(diff, np.minimum(idx + r + 1, n), -1)
    return np.cumsum(diff[:-1]) > 0


def pool_indices(D, rho, seed):
    """Replicates exp3_final.make_pool index draws. Returns (clean_idx, anom_idx or None, synth_src_idx or None)."""
    rng = np.random.default_rng(seed * 991 + int(rho * 100))
    N = len(D["clean"]); n_a = int(N * rho)
    if n_a == 0:
        return np.arange(N), None, None
    idx = rng.permutation(N); n_c = N - n_a
    if len(D["anom"]) > 0:          # real mode
        j = rng.choice(len(D["anom"]), n_a, replace=len(D["anom"]) < n_a)
        return idx[:n_c], j, None
    j = rng.choice(N, n_a, replace=False)   # synth mode (perturbation drawn afterwards; spans = clean[j])
    return idx[:n_c], None, j


rows = []
for pair in PAIRS:
    D = E9.prepare(pair, None)
    L = D["W"]; ex = D["eval_x"]; ey = np.asarray(D["eval_y"]).astype(int)
    hE = hashes(ex)
    hC = hashes(D["clean"]); hA = hashes(D["anom"]) if len(D["anom"]) else np.array([], dtype=object)
    # position of each eval hash (first occurrence) for exact-match lookup
    cand = set(hC.tolist()) | set(hA.tolist())
    m1_cand = np.fromiter((h in cand for h in hE), bool, len(hE))
    R = 0 if pair in NO_SHARED_TIME_AXIS else L - 1   # SMAP_G-6toE-1: no shared time axis -> E2 = E1
    m2_cand = dilate(m1_cand, R)
    npos = int(ey.sum())
    base = dict(pair=pair, L=L, n_eval=len(ey), n_clean=len(D["clean"]), n_anom=len(D["anom"]),
                cand_E1=m1_cand.mean(), cand_E2=m2_cand.mean(),
                cand_leak_anom=(ey[m2_cand].sum() / npos) if npos else np.nan,
                cand_pos_kept=int(ey[~m2_cand].sum()), cand_neg_kept=int((1 - ey[~m2_cand]).sum()))
    masks = {}
    union_m2 = np.zeros(len(ey), bool)
    for rho in RHOS:
        seeds = range(15) if rho == 0.0 else range(3)
        for seed in seeds:
            ci, ai, si = pool_indices(D, rho, seed)
            # E1: arrays actually in the pool (synthetic copies are perturbed -> cannot match)
            act_arr = set(hC[ci].tolist())
            if ai is not None: act_arr |= set(hA[ai].tolist())
            m1_act = np.fromiter((h in act_arr for h in hE), bool, len(hE))
            # E2: time spans of the windows actually used (synthetic copies share the span of clean[j])
            act_span = set(act_arr)
            if si is not None: act_span |= set(hC[si].tolist())
            m1_span = np.fromiter((h in act_span for h in hE), bool, len(hE))
            m2_act = m1_act.copy() if pair in NO_SHARED_TIME_AXIS else dilate(m1_span, L - 1)   # E2 = E1 (actual pool arrays)
            union_m2 |= m2_act
            masks[(rho, seed)] = m2_act
            rows.append(dict(base, rho=rho, seed=seed, act_E1=m1_act.mean(), act_E2=m2_act.mean(),
                             act_leak_anom=(ey[m2_act].sum() / npos) if npos else np.nan,
                             subset=bool((m2_act & ~m2_cand).sum() == 0),
                             cand_minus_act=(m2_cand & ~m2_act).mean(),
                             act_pos_kept=int(ey[~m2_act].sum()), act_neg_kept=int((1 - ey[~m2_act]).sum()),
                             pool_size=len(ci) + (len(ai) if ai is not None else 0) + (len(si) if si is not None else 0)))
    np.savez_compressed(OUT / f"masks_{pair}.npz", cand=m2_cand, union=union_m2,
                        **{f"r{int(r*100)}_s{s}": m for (r, s), m in masks.items()})
    print(pair, "cand E1 %.4f E2 %.4f" % (base["cand_E1"], base["cand_E2"]), flush=True)

df = pd.DataFrame(rows)
df.to_csv(OUT / "pool_verify_cells.csv", index=False)
summ = df.groupby(["pair", "rho"]).agg(cand_E1=("cand_E1", "first"), cand_E2=("cand_E2", "first"),
                                       act_E1_min=("act_E1", "min"), act_E1_max=("act_E1", "max"),
                                       act_E2_min=("act_E2", "min"), act_E2_max=("act_E2", "max"),
                                       cand_leak=("cand_leak_anom", "first"),
                                       act_leak_min=("act_leak_anom", "min"), act_leak_max=("act_leak_anom", "max"),
                                       all_subset=("subset", "all"),
                                       gap_max=("cand_minus_act", "max")).reset_index()
summ.to_csv(OUT / "pool_verify_summary.csv", index=False)
print(summ.round(4).to_string())
