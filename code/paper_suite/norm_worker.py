"""norm_worker.py — 정규화 기준 데이터만 바꿔 오염 실험(S2)을 GitHub 공개 코드로 실행한다.

조건 (교수님 요청: 이상 구간 포함 여부 × source 검증 구간 포함 여부)
  AV : source 학습 구간 전체 (이상 포함, 검증 포함)  = 현재 코드
  A  : 이상 포함, 검증 제외
  V  : 정상 시점만, 검증 포함
  N0 : 정상 시점만, 검증 제외                         = 원고에 원래 적었던 방식
'검증 구간' = 사전학습 조기 종료에 쓰는 정상 source 창의 뒤 20% (exp9_unified.pretrain 과 같은 분할).
그 외(모델·학습·평가·오염 주입)는 공개 코드 그대로. 결과는 outdir 에만 쓴다.
"""
import argparse, os, sys, json, shutil
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--cond", required=True, choices=["AV", "A", "V", "N0"])
ap.add_argument("--seed", type=int, required=True)
ap.add_argument("--pairs", nargs="+", required=True)
ap.add_argument("--work", required=True)
ap.add_argument("--outdir", required=True)
ap.add_argument("--reuse-ckpt", nargs="*", default=[], help="AV 에서만: 기존 S2 ckpt 폴더들")
ap.add_argument("--extra", nargs="*", default=[])
a, _unknown = ap.parse_known_args()
a.extra = list(a.extra) + _unknown

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

work = C.prepare_work(Path(a.work))
os.environ["AD_WORK"] = str(work)
os.chdir(work)
sys.path.insert(0, str(C.GH))
out = Path(a.outdir); (out / "ckpt").mkdir(parents=True, exist_ok=True)

if a.cond == "AV":   # 같은 정규화이므로 논문 실행의 사전학습 체크포인트를 그대로 쓴다 -> 저장 결과와 같은 조건
    for d in a.reuse_ckpt:
        for p in a.pairs:
            for f in Path(d).glob(f"{p}__s{a.seed}__*.pt"):
                if not (out / "ckpt" / f.name).exists():
                    shutil.copy2(f, out / "ckpt" / f.name)

import numpy as np                 # noqa: E402
import exp9_unified as E9          # noqa: E402
import exp1_benchmark as B         # noqa: E402

STATS = out / "norm_stats.csv"
_orig_prepare = E9.prepare


def _fit_rows(S):
    """조건에 따라 scaler 를 맞출 source 시점(행) 선택."""
    x, lab = S["train"], np.asarray(S["train_label"]).astype(int)
    n = len(x)
    keep = B.win_healthy(lab == 0, E9.W_BENCH, E9.STRIDE)
    kidx = np.flatnonzero(keep)
    if len(kidx) >= 2:
        ntr = int(len(kidx) * .8)
        end_fit = int(kidx[max(ntr - 1, 0)] * E9.STRIDE + E9.W_BENCH)   # 학습 창이 덮는 마지막 시점(+1)
    else:
        end_fit = n
    t = np.arange(n)
    use = np.ones(n, bool)
    if a.cond in ("A", "N0"):
        use &= t < end_fit
    if a.cond in ("V", "N0"):
        use &= lab == 0
    return use, end_fit


def _stat(arr):
    arr = np.asarray(arr)
    if arr.size == 0:
        return np.nan, np.nan
    return float(np.nanmax(np.abs(arr))), float(((arr < 0) | (arr > 1)).mean())


def prepare_patched(pair, args):
    if pair in E9.FIELD_PAIRS:
        return _orig_prepare(pair, args)
    W = E9.W_BENCH
    cfg = B.BENCH_PAIRS[pair]
    S, T = B.load_pair(cfg)
    use, end_fit = _fit_rows(S)
    sc = B.MinMax().fit(S["train"][use])
    s_tr, t_tr, t_te = sc(S["train"]), sc(T["train"]), sc(T["test"])
    src = E9._win(s_tr, W, E9.STRIDE)
    keep = B.win_healthy(S["train_label"] == 0, W, E9.STRIDE)
    if keep.any():
        src = src[keep]
    t_all = E9._win(t_tr, W, E9.STRIDE)
    t_lab = B.win_labels(T["train_label"], W, E9.STRIDE)
    D = dict(pair=pair, family="bench", W=W, n_feat=s_tr.shape[1], src=src,
             clean=t_all[t_lab == 0], anom=t_all[t_lab == 1],
             eval_x=E9._win(t_te, W, 1), eval_y=B.win_labels(T["test_label"], W, 1))
    lab = np.asarray(S["train_label"]).astype(int)
    row = dict(cond=a.cond, seed=a.seed, pair=pair, n_src_rows=len(lab), n_fit_rows=int(use.sum()),
               anom_frac_fit=float(lab[use].mean()) if use.any() else np.nan,
               anom_frac_all=float(lab.mean()), end_fit=end_fit)
    for k, v in [("src", D["src"]), ("pool_clean", D["clean"]), ("pool_anom", D["anom"]), ("eval", t_te), ("tgt_train", t_tr)]:
        row[f"maxabs_{k}"], row[f"out01_{k}"] = _stat(v)
    import pandas as pd
    pd.DataFrame([row]).to_csv(STATS, mode="a", header=not STATS.exists(), index=False)
    return D


E9.prepare = prepare_patched
import final_20_run as F            # noqa: E402

sys.argv = ["final_20_run.py", "--stage", "S2", "--pairs", *a.pairs, "--seeds", str(a.seed),
            "--outdir", str(out), "--register-boiler", *a.extra]
rc = F.main()
sys.exit(rc or 0)
