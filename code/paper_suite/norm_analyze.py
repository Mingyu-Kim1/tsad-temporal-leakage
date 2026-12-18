"""norm_analyze.py — 정규화 2×2 조건 결과를 모아 성능·극단값·발산 빈도 표를 만든다.
입력: out/norm/<cond>_s<seed>/ (results.csv, scores_dump/, norm_stats.csv)
출력: out/norm_tables/ cells.csv, summary.csv, extremes.csv, paired_vs_AV.csv
"""
import glob, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import roc_auc_score
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C

W = 100
COND_ORDER = ["AV", "A", "V", "N0"]
COND_DESC = {"AV": "이상 포함·검증 포함 (현재 코드)", "A": "이상 포함·검증 제외", "V": "정상만·검증 포함", "N0": "정상만·검증 제외 (원고 원래 서술)"}


def auc(y, s):
    y = np.asarray(y).astype(int)
    if y.sum() == 0 or y.sum() == y.size or not np.isfinite(s).all(): return np.nan
    return float(roc_auc_score(y, s))


def main():
    out = C.OUT / "norm_tables"; out.mkdir(parents=True, exist_ok=True)
    masks = {}
    for mpath in [C.ROOT / "leakfix_masks.npz", C.SUITE / "work_norm" / "leakfix_masks.npz"]:
        if mpath.exists():
            z = np.load(mpath, allow_pickle=True); masks.update({k: z[k] for k in z.files if k != "__meta__"})
    cells = []
    stats = []
    for d in sorted((C.OUT / "norm").glob("*_s*")):
        cond, seed = d.name.rsplit("_s", 1)
        if (d / "norm_stats.csv").exists():
            stats.append(pd.read_csv(d / "norm_stats.csv"))
        if not (d / "results.csv").exists(): continue
        res = pd.read_csv(d / "results.csv", low_memory=False)
        res = res[res.stage == "S2"] if "stage" in res else res
        dumps = {}
        for f in sorted(glob.glob(str(d / "scores_dump" / "*.npz"))):
            z = np.load(f, allow_pickle=True); y = z["y"].astype(int); s = z["s"].astype(float)
            dumps.setdefault((str(z["pair"]), len(y)), []).append((y, s))
        for _, r in res.iterrows():
            rec = dict(cond=cond, seed=int(r.seed), pair=r.pair, method=r.method, contam=float(r.contam), auroc_E0=r.auroc,
                       auroc_E1=r.get("auroc_nopool", np.nan), auroc_E2=np.nan, nonfinite=np.nan, score_max=np.nan)
            for y, s in dumps.get((r.pair, int(r.n_eval_windows)), []):
                fin = np.isfinite(s)
                a0 = auc(y, s)
                if (np.isnan(a0) and np.isnan(r.auroc)) or (np.isfinite(a0) and abs(a0 - r.auroc) < 1e-9):
                    rec["nonfinite"] = int((~fin).sum()); rec["score_max"] = float(np.nanmax(np.where(fin, s, np.nan))) if fin.any() else np.nan
                    if C.lh(y) in masks:
                        keep = masks[C.lh(y)].astype(bool)
                        rm = C.dilate(~keep, W - 1) if (~keep).any() else np.zeros(len(y), bool)
                        rec["auroc_E2"] = auc(y[~rm], s[~rm])
                    break
            cells.append(rec)
    cells = pd.DataFrame(cells)
    if cells.empty:
        print("[norm_analyze] 결과 없음"); return
    # E2 가 비면 제거량 0 pair 이므로 E0 로 채운다 (논문 규칙)
    cells["auroc_E2f"] = cells.auroc_E2.where(cells.auroc_E2.notna() | cells.pair.str.startswith("Boiler"), cells.auroc_E0)
    # 발산: 점수에 비유한값이 있거나, 같은 pair·seed 의 무적응 AUROC 는 계산되는데 이 셀만 계산되지 않는 경우
    src_ok = cells[cells.method == "source_only"].groupby(["cond", "seed", "pair"]).auroc_E0.apply(lambda v: v.notna().any())
    ok = cells.set_index(["cond", "seed", "pair"]).index.map(lambda k: bool(src_ok.get(k, False)))
    cells["diverged"] = (cells.nonfinite.fillna(0) > 0) | (cells.auroc_E0.isna() & np.asarray(ok))
    cells.to_csv(out / "cells.csv", index=False, encoding="utf-8-sig")
    rows, pairrows = [], []
    for (cond, seed), g in cells.groupby(["cond", "seed"]):
        for metric in ["auroc_E0", "auroc_E2f"]:
            p = g.pivot_table(index=["pair", "contam"], columns="method", values=metric, aggfunc="mean")
            for m in ["adapter_latent", "adapter_isca", "full_ft"]:
                if m not in p: continue
                gain0 = (p[m] - p["source_only"]).xs(0.0, level="contam").dropna()
                q = p[m].unstack("contam")
                slope = (q.get(0.2) - q.get(0.0)).dropna() if 0.2 in q and 0.0 in q else pd.Series(dtype=float)
                rows.append(dict(cond=cond, seed=seed, metric=metric.replace("auroc_", "").replace("E2f", "E2"), method=m,
                                 n_pairs=len(gain0), gain_rho0=gain0.mean(), n_slope=len(slope), slope_0_20=slope.mean()))
                for pr in gain0.index:
                    pairrows.append(dict(cond=cond, seed=seed, metric=metric, method=m, pair=pr, gain_rho0=gain0[pr],
                                         slope_0_20=slope.get(pr, np.nan)))
        dv = g[g.method != "source_only"]
        rows.append(dict(cond=cond, seed=seed, metric="발산", method="all", n_pairs=g.pair.nunique(),
                         gain_rho0=int(dv.diverged.sum()), n_slope=len(dv), slope_0_20=float(dv.score_max.max())))
    summ = pd.DataFrame(rows); summ.to_csv(out / "summary.csv", index=False, encoding="utf-8-sig")
    pr = pd.DataFrame(pairrows); pr.to_csv(out / "pair_level.csv", index=False, encoding="utf-8-sig")
    # AV 대비 짝지은 비교 (pair 단위)
    comp = []
    if len(pr):
        for (seed, metric, m), g in pr.groupby(["seed", "metric", "method"]):
            base = g[g.cond == "AV"].set_index("pair")
            for cond in [c for c in COND_ORDER if c != "AV"]:
                x = g[g.cond == cond].set_index("pair")
                for q in ["gain_rho0", "slope_0_20"]:
                    dd = (x[q] - base[q]).dropna()
                    if len(dd) == 0: continue
                    try: p = wilcoxon(dd).pvalue if len(dd) >= 5 and (dd != 0).any() else np.nan
                    except ValueError: p = np.nan
                    comp.append(dict(seed=seed, metric=metric, method=m, cond=cond, quantity=q, n=len(dd), mean_diff=dd.mean(),
                                     max_abs_diff=dd.abs().max(), n_pos=int((dd > 1e-4).sum()), n_neg=int((dd < -1e-4).sum()), p=p))
    pd.DataFrame(comp).to_csv(out / "paired_vs_AV.csv", index=False, encoding="utf-8-sig")
    if stats:
        st = pd.concat(stats).drop_duplicates(["cond", "seed", "pair"])
        st.to_csv(out / "extremes.csv", index=False, encoding="utf-8-sig")
    print(summ.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
