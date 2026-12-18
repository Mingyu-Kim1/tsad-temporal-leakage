"""repro.py — GitHub 공개 코드로 논문 S1 일부를 다시 돌려 저장 결과(S1_main)와 비교.
  --mode ckpt  : 저장된 사전학습 ckpt 재사용 (seed 0–2)  -> 적응·평가 코드 동일성
  --mode fresh : 사전학습부터 새로 (seed 0)              -> GPU 비결정성 포함 재현 폭
  --mode compare
"""
import argparse, os, shutil, subprocess, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C

PAIRS = ["Boiler_1to2", "Boiler_3to1", "SMD_1-1to1-2", "SMD_2-1to2-2"]
WORK = C.SUITE / "work_repro"


def run(mode, extra):
    C.prepare_work(WORK)
    od = WORK / f"repro_{mode}"
    seeds = ["0", "1", "2"] if mode == "ckpt" else ["0"]
    if mode == "ckpt":
        (od / "ckpt").mkdir(parents=True, exist_ok=True)
        for p in PAIRS:
            for s in seeds:
                for f in (C.FINAL / "S1_main" / "ckpt").glob(f"{p}__s{s}__*.pt"):
                    if not (od / "ckpt" / f.name).exists(): shutil.copy2(f, od / "ckpt" / f.name)
    env = dict(os.environ, AD_WORK=str(WORK), PYTHONUTF8="1", KMP_DUPLICATE_LIB_OK="TRUE")
    cmd = [sys.executable, str(C.GH / "final_20_run.py"), "--stage", "S1", "--pairs", *PAIRS,
           "--seeds-main", *seeds, "--outdir", str(od), *extra]
    print(" ".join(cmd), flush=True)
    return subprocess.call(cmd, cwd=WORK, env=env)


def compare():
    out = C.OUT / "repro"; out.mkdir(parents=True, exist_ok=True)
    rp = C.FINAL / "S1_main" / "results.csv"
    if not rp.exists():
        print("[repro] 기준 결과 없음"); return 0
    ref = pd.read_csv(rp, low_memory=False)
    key = ["pair", "seed", "method", "contam"]; lines = []; rows = []
    for mode in ["ckpt", "fresh"]:
        p = WORK / f"repro_{mode}" / "results.csv"
        if not p.exists(): lines.append(f"[{mode}] 결과 없음"); continue
        new = pd.read_csv(p, low_memory=False)
        m = new.merge(ref, on=key, suffixes=("_new", "_ref"))
        for c in ["auroc", "aupr", "auroc_nopool"]:
            if f"{c}_new" not in m: continue
            d = (m[f"{c}_new"] - m[f"{c}_ref"]).abs()
            rows.append(dict(mode=mode, metric=c, n_cells=int(d.notna().sum()), max_abs_diff=d.max(), mean_abs_diff=d.mean(),
                             n_identical=int((d < 1e-6).sum()), n_over_0_01=int((d > 0.01).sum())))
        def gain(df, col):
            pv = df.pivot_table(index=["pair", "seed"], columns="method", values=col)
            return pv.sub(pv["source_only"], axis=0).drop(columns="source_only").groupby(level=0).mean()
        gn, gr = gain(m.rename(columns={"auroc_new": "x"}), "x"), gain(m.rename(columns={"auroc_ref": "x"}), "x")
        rows.append(dict(mode=mode, metric="gain_sign_agreement", n_cells=gn.size,
                         max_abs_diff=float((gn - gr).abs().max().max()), mean_abs_diff=float((gn - gr).abs().mean().mean()),
                         n_identical=int((np.sign(gn.round(4)) == np.sign(gr.round(4))).sum().sum()), n_over_0_01=np.nan))
    pd.DataFrame(rows).to_csv(out / "repro_summary.csv", index=False, encoding="utf-8-sig")
    print(pd.DataFrame(rows).to_string(index=False)); return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--mode", required=True, choices=["ckpt", "fresh", "compare"])
    a, extra = ap.parse_known_args()
    sys.exit(compare() if a.mode == "compare" else run(a.mode, extra))
