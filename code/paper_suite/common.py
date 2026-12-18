"""paper_suite 공통 경로와 도구."""
import os, sys, json, shutil, subprocess, time, hashlib
from pathlib import Path

SUITE = Path(__file__).resolve().parents[1]          # .../paper_suite
ROOT = SUITE.parent                                   # anomaly_detection - 복사본
GH = ROOT / "github_repro" / "code"                   # GitHub 공개 코드 사본
OUT = Path(os.environ.get("PAPER_SUITE_OUT", str(SUITE / "out")))
FINAL = ROOT / "jobs_out" / "final"
IS_WIN = os.name == "nt"


def link_dir(link: Path, target: Path):
    """link -> target 디렉터리 연결 (Windows: junction, 그 외: symlink). 이미 있으면 그대로."""
    if link.exists() or link.is_symlink():
        return
    link.parent.mkdir(parents=True, exist_ok=True)
    if IS_WIN:
        subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(target)], check=True,
                       stdout=subprocess.DEVNULL)
    else:
        os.symlink(target, link, target_is_directory=True)


def prepare_work(work: Path):
    """GitHub 코드용 작업 폴더: data 연결, 누수 마스크 복사. 원본 폴더는 건드리지 않는다."""
    work.mkdir(parents=True, exist_ok=True)
    link_dir(work / "data", ROOT / "data")
    m = work / "leakfix_masks.npz"
    if not m.exists() and (ROOT / "leakfix_masks.npz").exists():
        shutil.copy2(ROOT / "leakfix_masks.npz", m)
    return work


def lh(y):
    import numpy as np
    y = np.ascontiguousarray(np.asarray(y).astype(np.int8))
    return f"{len(y)}_{hashlib.blake2b(y.tobytes(), digest_size=12).hexdigest()}"


def dilate(mask, r):
    import numpy as np
    n = mask.size; diff = np.zeros(n + 1, np.int32); idx = np.flatnonzero(mask)
    np.add.at(diff, np.maximum(idx - r, 0), 1); np.add.at(diff, np.minimum(idx + r + 1, n), -1)
    return np.cumsum(diff[:-1]) > 0


def holm(p):
    import numpy as np
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); cur = 0
    for i, j in enumerate(o):
        cur = max(cur, min(1, (m - i) * p[j])); adj[j] = cur
    return adj
